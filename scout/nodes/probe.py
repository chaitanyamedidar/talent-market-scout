"""Node: size the market before deciding what to ask (one API call, no model).

Fetches the first page for the bare role and location. The total tells
detect_gaps whether narrowing questions are worth asking; the sample titles
let write_questions offer options that real postings back up. If the call
fails, the run simply continues without it.
"""

from __future__ import annotations

import logging

from scout.config import settings
from scout.state import ScoutState
from scout.tools.adzuna import search_adzuna

log = logging.getLogger("scout.probe")


def probe(state: ScoutState) -> dict:
    request = state["request"]
    if not request.get("country_code"):
        return {"probe_count": None, "probe_sample": []}
    try:
        result = search_adzuna.invoke(
            {
                "title": request["role_title"],
                "location": request.get("location") or "",
                "country_code": request["country_code"],
                "max_days_old": settings.default_max_days_old,
            }
        )
    except Exception as error:  # never let the probe stop a run
        log.warning("market probe failed: %s", error)
        return {"probe_count": None, "probe_sample": []}
    if not result.get("ok"):
        log.warning("market probe unavailable: %s", result.get("error"))
        return {"probe_count": None, "probe_sample": []}
    sample = [{"title": p["title"], "company": p.get("company")} for p in result["postings"]]
    return {"probe_count": result["total_available"], "probe_sample": sample}
