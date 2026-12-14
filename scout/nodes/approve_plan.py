"""Node + router: the optional second pause, to approve or edit the search plan.

Off by default, because every pause costs the user time. When the run was
started with ``review_plan`` set, the graph stops after the plan is drafted and
shows it. The user can approve it as it is, or change the three things that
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


def route_after_plan(state: ScoutState) -> str:
    """Pause for plan approval only when the run asked for it."""
    return "approve_plan" if state.get("review_plan") else "fetch"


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
        {"type": "plan", "plan": state["plan"], "interpretation": state.get("interpretation", "")}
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
