"""Node + router: decide in plain code whether to pause, and about what.

The model filled the HiringRequest contract; this module compares it against
fixed rules. Nothing here calls a model, so the decision to interrupt the user
is deterministic and unit-tested.

Two kinds of gap:
  blocking  - we cannot search sensibly without it (discipline, location).
              Always triggers the pause.
  refining  - narrows the search (specialisation, seniority, ...). Triggers
              the pause only for an umbrella title, and never in a tiny market
              where narrowing would shrink a thin sample.
"""

from __future__ import annotations

from typing import Optional

from scout.config import settings
from scout.schemas import SLOT_PRIORITY
from scout.state import ScoutState

BLOCKING_SLOTS = ("role_family", "location_scope")


def market_band(probe_count: Optional[int]) -> str:
    """huge / moderate / tiny. Unknown (no probe) is treated as moderate."""
    if probe_count is None:
        return "moderate"
    if probe_count >= settings.huge_market:
        return "huge"
    if probe_count < settings.tiny_market:
        return "tiny"
    return "moderate"


def find_gaps(request: dict, probe_count: Optional[int] = None) -> list[str]:
    """Return the slots to ask about, in priority order, at most max_questions."""
    blocking: list[str] = []
    if not request.get("role_family"):
        blocking.append("role_family")
    if (
        not request.get("location")
        or not request.get("country_code")
        or request.get("location_is_ambiguous")
    ):
        blocking.append("location_scope")

    empty_refining = {
        "specialisation": not request.get("specialisation"),
        "seniority": not request.get("seniority"),
        "must_have_skills": not request.get("must_have_skills"),
        "employment_type": not request.get("employment_type"),
        "domain": not request.get("domain"),
    }

    band = market_band(probe_count)
    if band == "tiny":
        allowed_refining: list[str] = []
    elif band == "huge":
        allowed_refining = ["specialisation", "seniority", "must_have_skills"]
    else:  # moderate or unknown: only the gaps that change the search most
        allowed_refining = ["specialisation", "seniority"]

    # A pause happens for a blocking gap, or for an umbrella title that has
    # refining gaps worth asking about. A specific, clear request never pauses.
    # Refining questions only make sense when the title is broad: an umbrella
    # title, or one whose discipline is still unknown. A specific title such
    # as "Data Analyst" is never asked to narrow further.
    broad_title = bool(request.get("is_umbrella_title")) or "role_family" in blocking
    refining = [s for s in allowed_refining if empty_refining[s]] if broad_title else []
    if not blocking and not refining:
        return []

    # Blocking gaps first, then the remaining budget goes to refining slots.
    wanted = set(blocking) | set(refining)
    ordered = [slot for slot in SLOT_PRIORITY if slot in wanted]
    return ordered[: settings.max_questions]


def detect_gaps(state: ScoutState) -> dict:
    return {"gaps": find_gaps(state["request"], state.get("probe_count"))}


def route_after_gaps(state: ScoutState) -> str:
    """Conditional edge #1: clarify or skip."""
    return "write_questions" if state.get("gaps") else "build_criteria"
