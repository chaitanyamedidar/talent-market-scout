"""Node: compute every number for the brief (pure Python, no model)."""

from __future__ import annotations

from scout.analysis.salary import COUNTRY_CURRENCY
from scout.analysis.stats import compute_stats
from scout.state import ScoutState


def aggregate(state: ScoutState) -> dict:
    request = state["request"]
    criteria = state.get("criteria") or {}
    postings = state.get("postings") or {}
    relevant = [postings[k] for k in state.get("relevant_keys") or [] if k in postings]

    currency = (request.get("currency") or "").upper() or COUNTRY_CURRENCY.get(
        request["country_code"], "USD"
    )
    # Market size as the source reports it: the largest "total available" any
    # title search returned (titles are matched, so most of these are the
    # role). It is a count from the source, not an estimate we compute.
    market_total = state.get("largest_query_total") or None

    stats = compute_stats(
        relevant,
        state.get("extractions") or [],
        state.get("skill_aliases") or {},
        fetched=len(postings),
        market_total=market_total,
        currency=currency,
        # What the user asked for is reported as "specified by you", not ranked
        # as a finding: searching for "backend" makes "Backend" appear in
        # nearly every posting, which says nothing about the market.
        specified_skills=[
            value
            for slot in ("must_have_skills", "specialisation")
            for value in (criteria.get(slot) or {}).get("values") or []
        ],
        retries_used=state.get("fetch_attempts", 0),
        narrowed=any(slot in criteria for slot in ("specialisation", "must_have_skills", "seniority", "domain")),
    )
    assumptions = []
    if stats["compensation"]["postings_with_stated_pay"] and any(
        (p.get("salary_currency") or currency) != currency
        for p in relevant
        if p.get("salary_min") is not None and not p.get("salary_is_predicted")
    ):
        assumptions.append(f"Salaries in other currencies were converted to {currency} at fixed approximate rates.")
    return {"stats": stats, "assumptions": assumptions}
