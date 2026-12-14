"""Node: broaden the search when too few relevant postings were found.

Runs at most twice. Preferences are loosened before the location is widened,
because a wider location changes which market the brief describes.

  attempt 1  stop filtering on domain, skills, seniority and work mode; drop the search
             keywords; look back 90 days
  attempt 2  stop filtering on specialisation; widen the location one level

Every change is recorded in ``assumptions`` so the brief can say so.
"""

from __future__ import annotations

from collections import Counter

from langchain_core.messages import RemoveMessage
from langgraph.graph.message import REMOVE_ALL_MESSAGES

from scout.config import settings
from scout.state import ScoutState

RELAX_ORDER = (("domain", "must_have_skills", "seniority", "work_mode"), ("specialisation",))
NAMES = {
    "domain": "industry", "must_have_skills": "must-have skills",
    "seniority": "experience level", "specialisation": "specialisation", "work_mode": "work mode",
}


def wider_location(location: str, postings: dict[str, dict]) -> str:
    """One level wider: 'Austin, Texas' -> 'Texas' -> '' (the whole country).

    For a bare city such as 'Bangalore' the region is taken from the postings
    already fetched (their most common region), e.g. 'Karnataka'.
    """
    parts = [p.strip() for p in location.split(",") if p.strip()]
    if len(parts) > 1:
        return ", ".join(parts[1:])
    regions = Counter(p["region"] for p in postings.values() if p.get("region"))
    if regions:
        region = regions.most_common(1)[0][0]
        if region.lower() != location.strip().lower():
            return region
    return ""


def relax(state: ScoutState) -> dict:
    attempt = state.get("fetch_attempts", 0) + 1
    plan = dict(state["plan"])
    criteria = state.get("criteria") or {}
    relaxed = list(state.get("relaxed") or [])
    found = len(state.get("relevant_keys") or [])
    changes: list[str] = []

    newly = [slot for slot in RELAX_ORDER[min(attempt, 2) - 1] if slot in criteria and slot not in relaxed]
    if newly:
        relaxed += newly
        changes.append(f"stopped filtering on {', '.join(NAMES[s] for s in newly)}")

    if attempt == 1:
        if plan.get("keywords"):
            plan["keywords"] = []
            changes.append("dropped the search keywords")
        if plan["max_days_old"] < settings.relaxed_max_days_old:
            plan["max_days_old"] = settings.relaxed_max_days_old
            changes.append(f"looked back {settings.relaxed_max_days_old} days instead of {settings.default_max_days_old}")
    else:
        wider = wider_location(plan["location"], state.get("postings") or {})
        if wider != plan["location"]:
            changes.append(
                f"widened the location from {plan['location']} to {wider or 'the whole country'}"
            )
            plan["location"] = wider

    note = (
        f"Only {found} relevant postings were found (minimum {plan['min_relevant']}), "
        f"so the search was broadened (retry {attempt} of {settings.max_fetch_retries}): "
        + ("; ".join(changes) if changes else "repeated with other title variants")
        + "."
    )
    return {
        "plan": plan,
        "relaxed": relaxed,
        "fetch_attempts": attempt,
        "tool_calls_used": 0,  # a fresh budget for the new attempt
        "messages": [RemoveMessage(id=REMOVE_ALL_MESSAGES)],  # start a fresh tool conversation
        "broadening_note": note,
        "assumptions": [note],
    }
