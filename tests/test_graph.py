"""End-to-end paths through the graph with a fake model and a fake jobs API."""

import sqlite3

from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from conftest import AMBIGUOUS, CLEAR, FakeToolModel, page_of, raw_posting
from scout.config import settings
from scout.nodes.brief import numbers_in
from scout.runner import Runner
from scout.schemas import BriefProse, MarketBrief
from scout.tools.http import SourceError


def run_clear(fakes):
    return Runner(MemorySaver()).start("Data Analyst, Bangalore")


def test_clear_request_goes_straight_through_to_a_valid_brief(fakes):
    result = run_clear(fakes)
    state = result.state
    assert result.status == "done" and state["gaps"] == []
    assert ("reasoning", "QuestionSet") not in fakes["calls"]
    # code pins the plan facts, whatever the model drafted
    assert state["plan"]["country_code"] == "in" and state["plan"]["sources"] == ["adzuna"]
    # 2 pages of 4 with one overlap -> 7 unique postings, all relevant, no retry
    assert len(state["postings"]) == 7 and len(state["relevant_keys"]) == 7
    assert state.get("fetch_attempts", 0) == 0

    brief = MarketBrief.model_validate(state["brief"])
    assert brief.hiring_outlook.label in ("Favourable", "Competitive", "Hard to fill")
    assert [i.dimension for i in brief.insights].count("Compensation") == 2
    assert all(i.confidence == "Low" and i.postings_count <= 7 for i in brief.insights)  # 7 postings = thin
    assert brief.recommendations.salary_band.currency == "INR"
    assert brief.recommendations.top_skills == ["Excel", "PostgreSQL", "SQL"]  # variants merged, counted once
    assert brief.run_notes.postings_fetched == 7 and brief.run_notes.questions_asked == []
    assert brief.hiring_outlook.reason.startswith("Based on only 7 relevant postings")
    assert "# Talent market brief: Data Analyst, Bangalore" in state["brief_markdown"]


def test_every_number_in_the_brief_comes_from_the_statistics(fakes):
    state = run_clear(fakes).state
    stats, brief = state["stats"], state["brief"]
    assert brief["recommendations"]["salary_band"]["low"] == stats["compensation"]["middle_50_low"]
    assert brief["recommendations"]["salary_band"]["high"] == stats["compensation"]["middle_50_high"]
    assert brief["run_notes"]["postings_relevant"] == stats["counts"]["relevant"]
    assert state["check_results"] == {"passed": True, "problems": []}


def test_ambiguous_request_pauses_once_and_resumes_on_sqlite(fakes, tmp_path):
    fakes["request"] = AMBIGUOUS
    db = str(tmp_path / "checkpoints.sqlite")
    paused = Runner(SqliteSaver(sqlite3.connect(db, check_same_thread=False))).start("Engineer, Texas", "t1")
    assert paused.status == "paused"
    assert [q["slot"] for q in paused.questions] == ["role_family", "location_scope", "specialisation"]
    assert not paused.state.get("postings") and "plan" not in paused.state  # nothing fetched before the answers

    # a brand-new process: new runner, new connection, same thread id
    answers = {
        "role_family": {"selected": ["software engineering"], "text": ""},
        "location_scope": {"selected": ["Austin, Texas"], "text": ""},
        "specialisation": {"selected": [], "text": "backend"},
    }
    done = Runner(SqliteSaver(sqlite3.connect(db, check_same_thread=False))).resume("t1", answers)
    state = done.state
    assert done.status == "done"
    assert state["criteria"]["role_family"] == {"slot": "role_family", "values": ["software engineering"], "strength": "hard", "origin": "answered"}
    assert state["criteria"]["specialisation"]["values"] == ["backend"]
    assert state["request"]["location"] == "Austin, Texas" and state["plan"]["location"] == "Austin, Texas"
    asked = state["brief"]["run_notes"]["questions_asked"]
    assert [qa["answer"] for qa in asked] == ["Software", "Austin", "backend"]


def test_vague_answers_become_assumptions_and_the_plan_is_shown_not_more_questions(fakes):
    fakes["request"] = AMBIGUOUS
    runner = Runner(MemorySaver())
    paused = runner.start("Engineer, Texas", "t2")
    plan = runner.resume("t2", {
        "role_family": {"selected": ["any"], "text": ""},
        "location_scope": {"selected": [], "text": "not sure"},
        # specialisation left unanswered
    })
    # The search would run on two guesses, so the agent shows the plan instead of asking again.
    assert paused.pause == "clarify" and plan.pause == "plan" and not plan.questions
    assert plan.plan_reasons == ["the discipline was assumed to be Engineer", "the location was assumed to be Texas"]
    done = runner.approve_plan("t2")
    assert done.status == "done"
    state = done.state
    assumptions = state["brief"]["run_notes"]["assumptions"]
    assert sum(a.startswith("No ") for a in assumptions) == 3  # one per unanswered question
    assert state["criteria"]["role_family"]["origin"] == "assumed"
    assert state["criteria"]["location_scope"]["values"] == ["Texas"]
    assert "specialisation" not in state["criteria"]


def test_unresolvable_location_stops_cleanly(fakes, monkeypatch):
    from scout import llm
    from scout.schemas import ResolvedLocation
    fakes["request"] = AMBIGUOUS.model_copy(update={"location": None, "country_code": None})
    original = llm.structured
    monkeypatch.setattr(llm, "structured", lambda tier, schema, s, u: (
        ResolvedLocation(location="?", country_code=None) if schema is ResolvedLocation else original(tier, schema, s, u)))
    runner = Runner(MemorySaver())
    runner.start("Engineer", "t3")
    done = runner.resume("t3", {})
    assert done.status == "done" and done.state["fatal"] and "plan" not in done.state


def test_too_few_relevant_postings_broadens_exactly_twice_then_continues(fakes):
    fakes["is_relevant"] = lambda title: False  # nothing is ever relevant
    state = run_clear(fakes).state
    assert state["fetch_attempts"] == settings.max_fetch_retries == 2
    assert fakes["tool_model"].attempts == 3  # the first fetch plus two retries
    assert state["plan"]["max_days_old"] == 90 and state["plan"]["location"] == "Karnataka"  # widened one level, to the region
    notes = state["brief"]["run_notes"]
    assert notes["search_retries_used"] == 2 and notes["postings_relevant"] == 0
    assert sum("broadened" in a for a in notes["assumptions"]) == 2
    # still a valid brief, and it says the evidence is thin
    assert [i["confidence"] for i in state["brief"]["insights"]] == ["Low"]
    assert state["brief"]["recommendations"]["salary_band"] is None


def test_a_relaxed_preference_brings_postings_back_without_rescreening(fakes):
    fakes["request"] = fakes["request"].model_copy(update={"seniority": "senior"})
    from scout.schemas import ScreenBatch
    from scout import llm
    inner = llm.structured
    def with_mismatch(tier, schema, system, user):
        result = inner(tier, schema, system, user)
        if schema is ScreenBatch:
            for verdict in result.verdicts:
                verdict.seniority = "mismatch"
        return result
    llm.structured = with_mismatch
    try:
        state = run_clear(fakes).state
    finally:
        llm.structured = inner
    assert state["fetch_attempts"] == 1 and state["relaxed"] == ["seniority"]
    assert len(state["relevant_keys"]) >= settings.min_relevant
    assert any("experience level" in a for a in state["brief"]["run_notes"]["assumptions"])


def test_more_than_200_postings_are_analysed_in_parallel_batches(fakes, monkeypatch):
    monkeypatch.setattr(settings, "target_postings", 1000)
    fakes["http"] = lambda source, url, params: {
        "count": 5000, "results": [raw_posting(page_of(url) * 50 + i) for i in range(50)]}
    fakes["tool_model"] = FakeToolModel(calls=5)
    state = run_clear(fakes).state
    assert len(state["postings"]) == 250 and len(state["relevant_keys"]) == 250
    extract_calls = [c for c in fakes["calls"] if c[1] == "ExtractionBatch"]
    assert len(extract_calls) == 13  # 250 postings / 20 per batch, fanned out with Send
    assert state["stats"]["counts"]["analysed"] == 250
    assert {i["confidence"] for i in state["brief"]["insights"]} == {"High"}
    assert state["stats"]["demand"]["market_total_postings"] == 5000  # as reported by the source


def test_a_made_up_number_triggers_one_redraft(fakes):
    drafts = []
    def prose(facts):
        drafts.append(1)
        bad = len(drafts) == 1
        return BriefProse(summary="Median pay is 987654 a year." if bad else "Hiring is active.",
                          insights=[], recommended_job_title="Data Analyst", outlook_reason="Busy market.")
    fakes["prose"] = prose
    state = run_clear(fakes).state
    assert len(drafts) == 2 and state["check_results"]["passed"] is True
    assert state["brief"]["summary"] == "Hiring is active."
    # statements the model left out are filled in by code from the same statistics
    assert len(state["brief"]["insights"]) == 6 and all(i["statement"] for i in state["brief"]["insights"])


def test_a_number_that_stays_wrong_is_reported_not_hidden(fakes):
    fakes["prose"] = lambda facts: BriefProse(
        summary="Median pay is 987654 a year.", insights=[], recommended_job_title="Chief Wizard", outlook_reason="x")
    state = run_clear(fakes).state
    assert state["brief_attempts"] == 2
    assert any("987654" in issue for issue in state["brief"]["run_notes"]["issues"])
    assert state["brief"]["recommendations"]["job_title"] == "Data Analyst"  # an invented title is not accepted


def test_model_failures_degrade_instead_of_crashing(fakes):
    fakes["fail"] = {"ScreenBatch", "ExtractionBatch", "BriefProse"}
    state = run_clear(fakes).state
    brief = MarketBrief.model_validate(state["brief"])
    assert len(state["relevant_keys"]) == 7  # keyword fallback kept the matching titles
    assert state["stats"]["counts"]["analysed"] == 0 and brief.recommendations.top_skills == []
    assert len(brief.run_notes.issues) == 3
    assert brief.recommendations.salary_band is not None  # pay does not depend on the model


def test_rate_limited_source_opens_the_breaker_and_still_returns_a_brief(fakes):
    def limited(source, url, params):
        raise SourceError(source, "rate_limited", "adzuna rate limit reached")
    fakes["http"] = limited
    fakes["tool_model"] = FakeToolModel(calls=5)
    state = run_clear(fakes).state
    assert state["source_status"]["adzuna"]["open"] is True
    assert state["source_report"]["adzuna"]["calls"] == 1  # later calls were refused, not sent
    assert state["brief"]["run_notes"]["postings_fetched"] == 0
    assert any("unavailable" in issue for issue in state["brief"]["run_notes"]["issues"])


def test_tool_loop_stops_at_the_budget(fakes):
    fakes["tool_model"] = FakeToolModel(calls=50)
    fakes["http"] = lambda source, url, params: {"count": 9, "results": [raw_posting(page_of(url))]}
    state = run_clear(fakes).state
    assert state["tool_calls_used"] == settings.fetch_tool_budget
    assert state["source_report"]["adzuna"]["calls"] == settings.fetch_tool_budget


def test_number_extraction_ignores_digits_inside_names():
    assert numbers_in("12,00,000 INR, 45% of 103 postings, S3 and EC2, Web3") == {1200000.0, 45.0, 103.0}


# --- hardening --------------------------------------------------------------

from scout.nodes import screen as screen_node
from scout.tools.http import SourceError


def test_an_empty_market_still_returns_a_brief_that_says_so(fakes):
    fakes["http"] = lambda source, url, params: {"count": 0, "results": []}
    state = Runner(MemorySaver()).start("Data Analyst, Bangalore").state
    brief = state["brief"]
    assert state["fetch_attempts"] == 2 and brief["run_notes"]["postings_relevant"] == 0
    assert brief["hiring_outlook"]["label"] in ("Favourable", "Competitive", "Hard to fill")
    assert brief["recommendations"]["salary_band"] is None
    assert brief["summary"].startswith("No relevant postings were found")
    assert "absence of data" in brief["hiring_outlook"]["reason"]
    assert all(i["confidence"] == "Low" for i in brief["insights"])
    assert "0" in state["brief_markdown"]


def test_repeated_timeouts_open_the_breaker_and_the_run_still_finishes(fakes):
    def timing_out(source, url, params):
        raise SourceError(source, "timeout", "adzuna timed out")
    fakes["http"] = timing_out
    state = Runner(MemorySaver()).start("Data Analyst, Bangalore").state
    assert state["source_status"]["adzuna"]["open"] is True
    assert state["brief"]["run_notes"]["postings_fetched"] == 0
    assert any("adzuna became unavailable" in issue for issue in state["brief"]["run_notes"]["issues"])
    assert "more likely a data problem" in state["brief"]["summary"]


def test_screening_verdicts_are_remembered_between_runs(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(settings, "verdict_cache", True)
    monkeypatch.setattr(screen_node, "VERDICT_DIR", tmp_path)
    first = Runner(MemorySaver()).start("Data Analyst, Bangalore").state
    assert len(list(tmp_path.glob("*.json"))) == 1

    fakes["tool_model"].page = 0  # the second run fetches the same postings
    calls = []
    original = screen_node._screen_batch
    monkeypatch.setattr(screen_node, "_screen_batch", lambda batch, state: calls.append(len(batch)) or original(batch, state))
    second = Runner(MemorySaver()).start("Data Analyst, Bangalore").state
    assert calls == []  # every posting was already judged
    assert second["relevant_keys"] == first["relevant_keys"]


# --- Second pause: plan approval ----------------------------------------------

def test_plan_pause_is_skipped_when_nothing_was_assumed_and_edits_apply_when_shown(fakes):
    assert run_clear(fakes).status == "done"  # clear request: no pause of any kind

    runner = Runner(MemorySaver())
    paused = runner.start("Data Analyst, Bangalore", "p1", review_plan=True)
    assert paused.status == "paused" and paused.pause == "plan"
    assert paused.plan["title_variants"] == ["Data Analyst", "Business Analyst"]
    assert not paused.state.get("postings")  # nothing fetched before approval

    done = runner.approve_plan("p1", {
        "title_variants": ["Data Analyst", " BI Analyst ", "data analyst"],  # trimmed, de-duplicated
        "max_days_old": 999,                                                 # clamped
        "country_code": "zz",                                                # not editable: ignored
    })
    plan = done.state["plan"]
    assert done.status == "done" and done.state["brief"]
    assert plan["title_variants"] == ["Data Analyst", "BI Analyst"]
    assert plan["max_days_old"] == settings.relaxed_max_days_old and plan["country_code"] == "in"
    asked = done.state["brief"]["run_notes"]["questions_asked"]
    assert asked[-1]["answer"].startswith("Edited: job titles searched set to Data Analyst, BI Analyst")


def test_clear_answers_skip_the_plan_pause(fakes):
    fakes["request"] = AMBIGUOUS
    runner = Runner(MemorySaver())
    runner.start("Engineer, Texas", "p3")
    done = runner.resume("p3", {"role_family": {"selected": ["software engineering"], "text": ""},
                                "location_scope": {"selected": ["Austin, Texas"], "text": ""}})
    assert done.status == "done" and not done.state.get("plan_review")


def test_ambiguous_request_with_plan_review_pauses_twice_in_order(fakes):
    fakes["request"] = AMBIGUOUS
    runner = Runner(MemorySaver())
    first = runner.start("Engineer, Texas", "p2", review_plan=True)
    assert first.pause == "clarify"
    second = runner.resume("p2", {"role_family": {"selected": ["software engineering"], "text": ""},
                                  "location_scope": {"selected": ["Austin, Texas"], "text": ""}})
    assert second.status == "paused" and second.pause == "plan"
    done = runner.approve_plan("p2")
    assert done.status == "done" and done.state["plan_review"] == "approved as drafted"
    assert done.state["brief"]["run_notes"]["questions_asked"][-1]["answer"] == "Approved as drafted."


# --- Long-term memory: preferred currency --------------------------------------

def test_currency_named_once_is_remembered_for_the_next_run_of_the_same_user(fakes):
    runner = Runner(MemorySaver())
    fakes["request"] = CLEAR.model_copy(update={"currency": "usd"})
    first = runner.start("Data Analyst, Bangalore, in USD", "m1").state
    assert first["brief"]["recommendations"]["salary_band"]["currency"] == "USD"

    fakes["request"] = CLEAR  # no currency named this time
    second = runner.start("Data Analyst, Bangalore", "m2").state
    assert second["brief"]["recommendations"]["salary_band"]["currency"] == "USD"
    assert any("earlier run" in a for a in second["brief"]["run_notes"]["assumptions"])

    assert runner.remembered_currency() == "USD"
    other_user = Runner(MemorySaver(), store=runner.store, user_id="someone-else")
    third = other_user.start("Data Analyst, Bangalore", "m3").state
    assert third["brief"]["recommendations"]["salary_band"]["currency"] == "INR"  # memory is per user

    runner.forget_currency()
    fourth = runner.start("Data Analyst, Bangalore", "m4").state
    assert fourth["brief"]["recommendations"]["salary_band"]["currency"] == "INR"


def test_progress_callback_reports_each_node_in_order(fakes):
    seen = []
    Runner(MemorySaver()).start("Data Analyst, Bangalore", on_step=lambda node, _: seen.append(node))
    assert seen[:3] == ["parse_request", "recall_preferences", "probe"] and seen[-1] == "finalise"
