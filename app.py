"""Web UI for the Talent Market Scout Agent.

    uv run streamlit run app.py

The page is a thin shell over ``scout.runner.Runner``: it starts a run, shows
whichever pause the graph stopped on (questions, or the search plan), sends the
answer back and renders the brief. All agent logic stays in the graph.
"""

from __future__ import annotations

import hmac
import json
import os
import threading

import streamlit as st

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎", layout="centered")

# On a hosted deployment the keys come from the host's secret store, not .env.
# They must be in the environment before scout.config is imported.
try:
    for _name, _value in st.secrets.items():
        if isinstance(_value, (str, int, float)):
            os.environ.setdefault(_name, str(_value))
except Exception:  # no secrets file: running locally with .env
    pass

from scout import intake, pdf, voice  # noqa: E402
from scout.config import settings  # noqa: E402
from scout.render import brief_to_markdown  # noqa: E402
from scout.runner import Runner, RunResult  # noqa: E402
from scout.schemas import MarketBrief  # noqa: E402

EXAMPLES = ["Data Analyst, Bangalore", "Engineer, Texas", "Senior Backend Engineer, London, Python, in GBP"]

STEP_LABELS = {
    "parse_request": "Reading the request",
    "recall_preferences": "Checking remembered preferences",
    "probe": "Sizing the market",
    "detect_gaps": "Checking what is unclear",
    "write_questions": "Writing questions",
    "build_criteria": "Fixing the search criteria",
    "plan": "Drafting the search plan",
    "approve_plan": "Plan confirmed",
    "fetch": "Searching job sources",
    "screen": "Screening postings for relevance",
    "relax": "Too few relevant postings: widening the search",
    "extract_batch": "Reading skills from postings",
    "merge_skills": "Merging skill name variants",
    "aggregate": "Computing the statistics",
    "write_brief": "Writing the brief",
    "run_checks": "Checking every number against the data",
    "finalise": "Done",
}


# --- Access and setup ----------------------------------------------------------

def require_password() -> None:
    """Optional gate for a public deployment, so strangers cannot spend the API keys."""
    expected = os.getenv("SCOUT_APP_PASSWORD", "")
    if not expected or st.session_state.get("unlocked"):
        return
    st.title("Talent Market Scout")
    entered = st.text_input("Access code", type="password")
    if entered and hmac.compare_digest(entered, expected):
        st.session_state["unlocked"] = True
        st.rerun()
    if entered:
        st.error("That access code is not right.")
    st.stop()


@st.cache_resource
def get_runner(user_id: str) -> Runner:
    return Runner(user_id=user_id)


@st.cache_resource
def warm_up_voice() -> bool:
    """Load the speech model once, in the background, when the page first opens."""
    threading.Thread(target=voice.warm_up, daemon=True).start()
    return True


def missing_keys() -> list[str]:
    missing = []
    if not os.getenv("ANTHROPIC_API_KEY"):
        missing.append("ANTHROPIC_API_KEY")
    if not (settings.adzuna_app_id and settings.adzuna_app_key) and not settings.jobdatalake_api_key:
        missing.append("a job source key (ADZUNA_APP_ID + ADZUNA_APP_KEY, or JOBDATALAKE_API_KEY)")
    return missing


# --- Running the graph with visible progress -------------------------------------

def run_with_progress(action) -> None:
    """Run one leg of the graph (``action(on_step)``) and show each step as it finishes."""
    with st.status("Working…", expanded=True) as status:
        shown: set[str] = set()
        fetched = {"count": 0, "line": None}

        def on_step(node: str, returned: dict) -> None:
            if node in ("fetch", "run_tools"):
                fetched["count"] += len(returned.get("postings") or {})
                if fetched["line"] is None or "relax" in shown:  # a new line for each search attempt
                    fetched["line"] = st.empty()
                    shown.discard("relax")
                fetched["line"].write(f"• {STEP_LABELS['fetch']} ({fetched['count']} postings so far)")
                return
            if node in shown and node != "relax":
                return
            shown.add(node)
            st.write(f"• {STEP_LABELS.get(node, node)}")

        try:
            result: RunResult = action(on_step)
        except Exception as error:  # keep the thread id so the run can be continued
            status.update(label="The run stopped on an error", state="error")
            st.session_state["error"] = f"{type(error).__name__}: {error}"
            return
        status.update(label="Waiting for you" if result.status == "paused" else "Finished", state="complete")
    st.session_state["error"] = None
    st.session_state["result"] = result


def queue(kind: str, *args) -> None:
    """Remember what to run and redraw, so the submitted form is gone while it runs."""
    st.session_state["pending"] = (kind, *args)
    st.rerun()


def run_pending(runner: Runner, thread_id: str, pending: tuple) -> None:
    kind, *args = pending
    if kind == "start":
        run_with_progress(lambda on_step: runner.start(args[0], thread_id, on_step=on_step))
    elif kind == "resume":
        run_with_progress(lambda on_step: runner.resume(thread_id, args[0], on_step))
    elif kind == "plan":
        run_with_progress(lambda on_step: runner.approve_plan(thread_id, args[0], on_step))
    elif kind == "recover":
        run_with_progress(lambda on_step: runner.recover(thread_id, on_step))


# --- Screens ---------------------------------------------------------------------

def discard_recording() -> None:
    """Drop the current recording and what was heard, leaving an empty recorder."""
    st.session_state["voice_take"] = st.session_state.get("voice_take", 0) + 1
    st.session_state.pop("last_clip", None)
    st.session_state["request_text"] = ""


def screen_request(runner: Runner) -> None:
    st.write("Describe the role you are hiring for. A role and a location are enough.")

    if voice.available():
        warm_up_voice()
        # A new key gives an empty recorder: the only way to clear this widget.
        take = st.session_state.setdefault("voice_take", 0)
        audio = st.audio_input("Or say it (transcribed on this machine)", key=f"voice_{take}")
        if audio is not None:
            clip = audio.getvalue()
            is_new = st.session_state.get("last_clip") != hash(clip)
            st.button(
                "Record again",
                on_click=discard_recording,
                help="Discards this recording and its transcript, so you can say the request again.",
            )
            if is_new:
                st.session_state["last_clip"] = hash(clip)
                with st.spinner("Transcribing…"):
                    try:
                        heard = voice.transcribe(clip)
                    except Exception:  # unreadable audio: fall back to typing
                        heard = ""
                if heard:
                    st.session_state["request_text"] = heard[: settings.max_request_chars]
                else:
                    st.warning("Nothing intelligible was heard. Please type the request.")

    columns = st.columns(len(EXAMPLES))
    for column, example in zip(columns, EXAMPLES):
        if column.button(example, use_container_width=True):
            st.session_state["request_text"] = example

    with st.form("request"):
        text = st.text_area(
            "Hiring request",
            key="request_text",
            placeholder="e.g. Data Analyst, Bangalore. Add anything that matters: level, key skills, currency.",
            height=90,
            max_chars=settings.max_request_chars,
        )
        st.caption("Optional details. Leave them on Any, or type them in the request instead.")
        level_col, mode_col, currency_col = st.columns(3)
        level = level_col.selectbox("Level", [intake.ANY, *intake.LEVELS])
        work_mode = mode_col.selectbox(
            "Work mode", [intake.ANY, *intake.WORK_MODES],
            help="Postings that clearly state a different arrangement are left out. "
            "Most postings do not say, and those are kept.",
        )
        currency = currency_col.selectbox(
            "Salary currency", [intake.ANY, *intake.CURRENCIES],
            help="Any shows salaries in the local currency of the location.",
        )
        submitted = st.form_submit_button("Scout the market", type="primary")

    if submitted:
        if not text.strip():
            st.warning("Please enter a role and a location.")
            return
        st.session_state["thread_id"] = os.urandom(8).hex()
        queue("start", intake.compose_request(text, level, work_mode, currency))


def screen_questions(runner: Runner, result: RunResult) -> None:
    questions = result.questions
    st.subheader(f"{len(questions)} quick question{'s' if len(questions) != 1 else ''} before the search")
    st.caption("This is the only time questions are asked. Skip any you are unsure about.")

    with st.form("questions"):
        answers: dict[str, dict] = {}
        for number, question in enumerate(questions, 1):
            slot = question["slot"]
            options = question.get("options") or []
            labels = {
                option["value"]: option["label"]
                + (" (suggested)" if option["value"] == question.get("recommended") else "")
                for option in options
            }
            st.markdown(f"**{number}. {question['text']}**")
            if question.get("reason"):
                st.caption(question["reason"])
            selected: list[str] = []
            if options and question["answer_type"] == "multi":
                selected = st.multiselect(
                    "Choose", list(labels), format_func=labels.get, key=f"pick_{slot}",
                    max_selections=question.get("max_select") or 2, label_visibility="collapsed",
                )
            elif options:
                choice = st.radio(
                    "Choose", list(labels), format_func=labels.get, key=f"pick_{slot}",
                    index=None, label_visibility="collapsed",
                )
                selected = [choice] if choice else []
            typed = st.text_input(
                "Or type your own answer" if options else "Your answer", key=f"text_{slot}"
            )
            # A typed answer replaces a single choice, and adds to a multiple choice.
            if typed.strip() and question["answer_type"] != "multi":
                selected = []
            answers[slot] = {"selected": selected, "text": typed.strip()}
        submitted = st.form_submit_button("Continue", type="primary")

    if submitted:
        queue("resume", answers)


def screen_plan(runner: Runner, result: RunResult) -> None:
    plan = result.plan
    st.subheader("Check the search plan")
    if result.plan_reasons:
        st.warning(
            "Some of this search rests on an assumption, so please check it before it runs: "
            + "; ".join(result.plan_reasons) + "."
        )
    if result.state.get("interpretation"):
        st.info(result.state["interpretation"])
    st.caption(
        f"Location: {plan['location']} ({plan['country_code'].upper()}) · "
        f"Sources: {', '.join(plan['sources'])} · Target: about {plan['target_postings']} postings"
    )

    with st.form("plan"):
        titles = st.text_area(
            "Job titles to search (one per line, most common first, up to 6)",
            value="\n".join(plan["title_variants"]), height=150,
        )
        keywords = st.text_input(
            "Keywords (comma separated, up to 3; leave empty for none)",
            value=", ".join(plan.get("keywords") or []),
        )
        days = st.slider(
            "How far back to look (days)", 7, settings.relaxed_max_days_old, int(plan["max_days_old"])
        )
        submitted = st.form_submit_button("Approve and search", type="primary")

    if submitted:
        edits = {
            "title_variants": [line.strip() for line in titles.splitlines() if line.strip()],
            "keywords": [word.strip() for word in keywords.split(",") if word.strip()],
            "max_days_old": days,
        }
        queue("plan", edits)


def screen_brief(result: RunResult) -> None:
    state = result.state
    if state.get("fatal"):
        st.error(state["fatal"])
        if state.get("interpretation"):
            st.write(state["interpretation"])
        return
    if not state.get("brief"):
        st.error("The run ended without a brief. Use 'Continue this run' in the sidebar.")
        return

    brief = state["brief"]
    outlook = brief["hiring_outlook"]["label"]
    notes = brief["run_notes"]
    first, second, third = st.columns(3)
    first.metric("Hiring outlook", outlook)
    second.metric("Relevant postings", notes["postings_relevant"])
    third.metric("Postings fetched", notes["postings_fetched"])

    brief_tab, json_tab, run_tab = st.tabs(["Brief", "JSON", "Run details"])
    model = MarketBrief.model_validate(brief)
    with brief_tab:
        # Same brief as the saved Markdown, with colour badges for the outlook and confidence.
        st.markdown(brief_to_markdown(model, state["request"], state["plan"], rich=True))
    with json_tab:
        st.json(brief)
    with run_tab:
        st.markdown("**Sources**")
        st.table(
            [
                {"source": name, **{k: v for k, v in report.items() if not isinstance(v, (list, dict))}}
                for name, report in (notes.get("sources") or {}).items()
            ]
        )
        if state.get("plan"):
            st.markdown("**Search plan used**")
            st.json(state["plan"], expanded=False)
        if notes.get("issues"):
            st.markdown("**Issues during the run**")
            for issue in notes["issues"]:
                st.write(f"- {issue}")
        st.caption(f"Run id: {result.thread_id}")

    columns = st.columns(3 if pdf.available() else 2)
    columns[0].download_button(
        "Download Markdown", state["brief_markdown"], "brief.md", "text/markdown", use_container_width=True
    )
    columns[1].download_button(
        "Download JSON", json.dumps(brief, indent=2, ensure_ascii=False), "brief.json",
        "application/json", use_container_width=True,
    )
    if pdf.available():
        columns[2].download_button(
            "Download PDF", pdf.brief_to_pdf(model, state["request"], state["plan"]), "brief.pdf",
            "application/pdf", use_container_width=True,
        )


# --- Page ------------------------------------------------------------------------

def main() -> None:
    require_password()
    st.title("Talent Market Scout")
    st.caption("Turns a hiring request into a market brief built from live job postings.")

    missing = missing_keys()
    if missing:
        st.error("Missing configuration: " + "; ".join(missing) + ". See .env.example.")
        st.stop()

    with st.sidebar:
        st.header("Session")
        user_id = st.text_input(
            "Profile", value="default",
            help="Preferences such as your salary currency are remembered per profile.",
        ).strip() or "default"
        runner = get_runner(user_id)
        if st.button("New request", use_container_width=True):
            for key in ("result", "thread_id", "error", "last_clip", "pending", "request_text"):
                st.session_state.pop(key, None)
            st.rerun()
        currency = runner.remembered_currency()
        if currency:
            st.caption(f"Remembered salary currency: {currency}")
            if st.button("Forget it", use_container_width=True):
                runner.forget_currency()
                st.rerun()
        thread_id = st.session_state.get("thread_id")
        if thread_id:
            st.caption(f"Run id: {thread_id}")
            if st.session_state.get("error") and st.button("Continue this run", use_container_width=True):
                queue("recover")
        st.divider()
        st.caption(f"Models: {settings.reasoning_model} (reasoning), {settings.fast_model} (bulk)")

    pending = st.session_state.pop("pending", None)
    if pending:  # a form was just submitted: show only the progress, then the next screen
        run_pending(runner, thread_id, pending)
        st.rerun()

    if st.session_state.get("error"):
        st.error(
            "The run stopped: " + st.session_state["error"]
            + " Its progress is saved; use 'Continue this run' in the sidebar."
        )

    result: RunResult | None = st.session_state.get("result")
    if result is None:
        screen_request(runner)
    elif result.status == "paused" and result.pause == "plan":
        screen_plan(runner, result)
    elif result.status == "paused":
        screen_questions(runner, result)
    else:
        screen_brief(result)


main()
