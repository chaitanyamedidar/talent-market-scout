"""Node: draft the search plan (reasoning model), then pin the facts in code.

The model contributes what needs judgement: the title variants and keywords.
Country, targets, date range and sources are set by code so the model cannot
drift from what the user confirmed.
"""

from __future__ import annotations

import json

from scout import llm
from scout.config import settings
from scout.prompts.texts import PLAN_SYSTEM
from scout.schemas import SearchPlan
from scout.state import ScoutState
from scout.tools.registry import available_sources


def plan(state: ScoutState) -> dict:
    request = state["request"]
    sources = available_sources(request["country_code"])
    user = (
        f"Hiring request: {json.dumps(request)}\n"
        f"Confirmed criteria: {json.dumps(state.get('criteria') or {})}\n"
        f"Country code: {request['country_code']}\n"
        f"Date range: last {settings.default_max_days_old} days\n"
        f"Target postings: {settings.target_postings}; minimum relevant: {settings.min_relevant}\n"
        f"Sources available: {sources}"
    )
    drafted = llm.structured("reasoning", SearchPlan, PLAN_SYSTEM, user)

    titles = [t.strip() for t in drafted.title_variants if t.strip()][:6] or [request["role_title"]]
    final = SearchPlan(
        title_variants=titles,
        keywords=[k.strip() for k in drafted.keywords if k.strip()][:3],
        location=request["location"],
        country_code=request["country_code"],
        max_days_old=settings.default_max_days_old,
        target_postings=settings.target_postings,
        min_relevant=settings.min_relevant,
        sources=sources,
    )
    return {"plan": final.model_dump()}
