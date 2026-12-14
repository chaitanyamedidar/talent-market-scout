"""The graph state: one typed dict that every node reads from and writes to.

Contracts from schemas.py are stored as plain dicts. Fields with a reducer
(the ``Annotated`` ones) are merged into, not overwritten, when a node
returns them.
"""

from __future__ import annotations

import operator
from typing import Annotated, Any, Optional, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_postings(current: dict[str, dict], new: dict[str, dict]) -> dict[str, dict]:
    """Reducer for ``postings``: dedupe by key, keeping the richer record.

    When the same job arrives twice, keep the longer description and prefer a
    stated salary over a predicted or missing one. Re-running a fetch is
    therefore harmless (the node is safe to retry).
    """
    merged = dict(current or {})
    for key, incoming in (new or {}).items():
        existing = merged.get(key)
        if existing is None:
            merged[key] = incoming
            continue
        best = dict(existing)
        if len(incoming.get("description") or "") > len(existing.get("description") or ""):
            best["description"] = incoming["description"]
        if _salary_rank(incoming) > _salary_rank(existing):
            for field in (
                "salary_min",
                "salary_max",
                "salary_currency",
                "salary_period",
                "salary_is_predicted",
            ):
                best[field] = incoming.get(field)
        for field, value in incoming.items():
            if best.get(field) in (None, "", []) and value not in (None, "", []):
                best[field] = value
        merged[key] = best
    return merged


def _salary_rank(posting: dict) -> int:
    """0 = no salary, 1 = predicted by the source, 2 = stated by the employer."""
    if posting.get("salary_min") is None and posting.get("salary_max") is None:
        return 0
    return 1 if posting.get("salary_is_predicted") else 2


def merge_dicts(current: dict, new: dict) -> dict:
    """Reducer for small per-source dicts: shallow merge, new values win."""
    return {**(current or {}), **(new or {})}


class ScoutState(TypedDict, total=False):
    # --- Request ---------------------------------------------------------
    raw_request: str  # exactly what the user typed; kept for the run notes
    request: dict  # HiringRequest: the parsed contract

    # --- Market probe (filled in build step 2) ---------------------------
    probe_count: Optional[int]  # total postings for the bare role + location
    probe_sample: list[dict]  # a first page of postings, used to ground options

    # --- Clarification ---------------------------------------------------
    gaps: list[str]  # slots to ask about, max 3; empty means no pause
    questions: list[dict]  # ClarifyingQuestion objects shown at the pause
    answers: dict[str, Any]  # raw answers from the user, keyed by slot
    qa_log: Annotated[list[dict], operator.add]  # question + answer pairs
    criteria: dict[str, dict]  # slot -> Criterion: what we search and screen on
    interpretation: str  # one line: "Searching for: ..."
    fatal: Optional[str]  # set when the run cannot continue (e.g. no location)

    # --- Search ----------------------------------------------------------
    plan: dict  # SearchPlan
    review_plan: bool  # set at the start of a run: always pause on the plan (otherwise only when something was assumed)
    plan_review: str  # "approved as drafted" or "edited", when that pause was used
    messages: Annotated[list[AnyMessage], add_messages]  # fetch tool-calling chat
    postings: Annotated[dict[str, dict], merge_postings]  # dedupe key -> Posting
    tool_calls_used: int  # counts against the per-attempt budget
    largest_query_total: int  # biggest 'total available' any search query reported
    fetch_attempts: int  # broadenings used so far (0, 1 or 2)
    source_status: Annotated[dict[str, dict], merge_dicts]  # circuit breaker per source
    source_report: Annotated[dict[str, dict], merge_dicts]  # calls, postings, errors

    broadening_note: str  # what the last relax step changed, shown to the fetch model
    relaxed: list[str]  # soft criteria no longer used to drop postings

    # --- Analysis --------------------------------------------------------
    screened: Annotated[dict[str, dict], merge_dicts]  # posting key -> ScreenVerdict
    relevant_keys: list[str]  # postings that passed screening, best match first
    extractions: Annotated[list[dict], operator.add]  # per-posting skills etc. (parallel batches)
    issues: Annotated[list[str], operator.add]  # things that went wrong but did not stop the run
    skill_aliases: dict[str, str]  # lowercase variant -> canonical skill name
    stats: dict  # every computed number (analysis/stats.py)

    # --- Output ----------------------------------------------------------
    assumptions: Annotated[list[str], operator.add]  # decisions made for the user
    brief_prose: dict  # BriefProse: what the model wrote
    brief_attempts: int  # drafts written so far (max 2)
    check_results: dict  # {"passed": bool, "problems": [...]}
    brief: dict  # MarketBrief: the final structured brief
    brief_markdown: str  # the same brief, rendered for reading
