"""Node + router: the second pause, to approve or edit the search plan.

The agent decides whether to stop here. Every pause costs the user time, so
the plan is shown only when the search is about to run on a guess the user
never confirmed: a criterion whose origin is "assumed" (a discipline or
location the user answered with "any" / "not sure", or a location the agent
had to place by its best reading). A clear request, or one whose questions
were answered clearly, goes straight to the search. ``review_plan`` forces the
pause (CLI ``--approve-plan``), for demos and for users who always want it.

The user can approve the plan as it is, or change the three things that
are a matter of judgement: the job titles searched, the keywords and how far
back to look. Location, country and sources are not editable here: they were
confirmed earlier or are set by which sources are configured.

Resume value shape (built by the runner):
    {"approved": True, "edits": {"title_variants": [...], "keywords": [...], "max_days_old": 45}}
Edits are optional; a missing or malformed field leaves the plan as drafted.
"""

from __future__ import annotations

from langgraph.types import interrupt

from scout.config import settings
from scout.state import ScoutState

MAX_TITLES = 6
MAX_KEYWORDS = 3


WHAT_WAS_ASSUMED = {"role_family": "the discipline", "location_scope": "the location"}


def review_reasons(state: ScoutState) -> list[str]:
    """Why the plan needs the user's eye: one line per criterion the agent guessed."""
    reasons = []
    for slot, criterion in (state.get("criteria") or {}).items():
        if criterion.get("origin") == "assumed":
            what = WHAT_WAS_ASSUMED.get(slot, slot.replace("_", " "))
            reasons.append(f"{what} was assumed to be {', '.join(criterion.get('values') or [])}")
    return reasons


def route_after_plan(state: ScoutState) -> str:
    """Conditional edge: pause on the plan when something was assumed, or when asked to."""
    return "approve_plan" if state.get("review_plan") or review_reasons(state) else "fetch"


def _clean_list(value, limit: int) -> list[str]:
    if not isinstance(value, list):
        return []
    seen: list[str] = []
    for item in value:
        text = " ".join(str(item).split())[:80]
        if text and text.lower() not in [s.lower() for s in seen]:
            seen.append(text)
    return seen[:limit]


def apply_plan_edits(plan: dict, edits: dict | None) -> tuple[dict, list[str]]:
    """Return the edited plan and a plain-language list of what changed."""
    edits = edits if isinstance(edits, dict) else {}
    updated = dict(plan)
    changes: list[str] = []

    titles = _clean_list(edits.get("title_variants"), MAX_TITLES)
    if titles and titles != plan["title_variants"]:
        updated["title_variants"] = titles
        changes.append(f"job titles searched set to {', '.join(titles)}")

    if "keywords" in edits and isinstance(edits["keywords"], list):
        keywords = _clean_list(edits["keywords"], MAX_KEYWORDS)
        if keywords != plan.get("keywords", []):
            updated["keywords"] = keywords
            changes.append(f"keywords set to {', '.join(keywords) or 'none'}")

    days = edits.get("max_days_old")
    if isinstance(days, (int, float)) and not isinstance(days, bool):
        days = max(1, min(int(days), settings.relaxed_max_days_old))
        if days != plan["max_days_old"]:
            updated["max_days_old"] = days
            changes.append(f"date range set to the last {days} days")

    return updated, changes


def approve_plan(state: ScoutState) -> dict:
    # interrupt() first: this node re-runs from the top on resume (see clarify.py).
    resumed = interrupt(
        {"type": "plan", "plan": state["plan"], "interpretation": state.get("interpretation", ""),
         "reasons": review_reasons(state)}
    )
    edits = resumed.get("edits") if isinstance(resumed, dict) else None
    updated, changes = apply_plan_edits(state["plan"], edits)
    question = "Approve the search plan, or edit it?"
    if not changes:
        return {
            "plan_review": "approved as drafted",
            "qa_log": [{"slot": "plan", "question": question, "answer": "Approved as drafted."}],
        }
    return {
        "plan": updated,
        "plan_review": "edited",
        "qa_log": [{"slot": "plan", "question": question, "answer": "Edited: " + "; ".join(changes) + "."}],
    }
