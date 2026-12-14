"""The Adzuna jobs API, exposed to the model as a LangChain tool."""

from __future__ import annotations

from typing import Optional

from langchain_core.tools import tool

from scout.config import settings
from scout.schemas import Posting
from scout.tools.http import SourceError, get_json
from scout.tools.normalise import ADZUNA_CURRENCY, adzuna_to_posting

SOURCE = "adzuna"
ADZUNA_COUNTRIES = sorted(ADZUNA_CURRENCY)
PAGE_SIZE = 50


def _error(kind: str, message: str) -> dict:
    return {"source": SOURCE, "ok": False, "error_kind": kind, "error": message, "postings": [], "total_available": 0}


@tool
def search_adzuna(
    title: str,
    location: str,
    country_code: str,
    keywords: str = "",
    page: int = 1,
    max_days_old: int = 30,
    employment_type: Optional[str] = None,
) -> dict:
    """Search Adzuna for job postings. Good structured salary data; descriptions are short snippets.

    Covers only these countries: at, au, be, br, ca, ch, de, es, fr, gb, in, it,
    mx, nl, nz, pl, sg, us, za. Returns up to 50 postings per page, newest first.

    Args:
        title: One job title, e.g. "Backend Engineer". Postings whose title contains these words are returned.
        location: City or region name, e.g. "Austin" or "Bangalore". Empty for the whole country.
        country_code: Lowercase two-letter country code, e.g. "us".
        keywords: Optional terms that must also appear in the posting, space separated, e.g. "java". Narrows results a lot; leave empty unless needed.
        page: Result page, starting at 1.
        max_days_old: Only postings newer than this many days.
        employment_type: Optional "permanent" or "contract".
    """
    country = (country_code or "").strip().lower()
    if country not in ADZUNA_CURRENCY:
        return _error(
            "unsupported_country",
            f"Adzuna does not cover '{country_code}'. Supported: {', '.join(ADZUNA_COUNTRIES)}.",
        )
    if not settings.adzuna_app_id or not settings.adzuna_app_key:
        return _error("auth", "Adzuna credentials are not configured (ADZUNA_APP_ID / ADZUNA_APP_KEY).")

    params = {
        "app_id": settings.adzuna_app_id,
        "app_key": settings.adzuna_app_key,
        "results_per_page": PAGE_SIZE,
        # title_only matches the posting's title. Adzuna's plain "what" search
        # also matches description text, and in testing about 70% of what it
        # returned was a different job that merely mentioned the words.
        "title_only": title.strip(),
        "max_days_old": max(1, int(max_days_old)),
        "sort_by": "date",
        "content-type": "application/json",
    }
    if keywords.strip():
        params["what"] = keywords.strip()
    if location.strip():
        params["where"] = location.strip()
    if employment_type in ("permanent", "contract"):
        params[employment_type] = 1

    url = f"https://api.adzuna.com/v1/api/jobs/{country}/search/{max(1, int(page))}"
    try:
        data = get_json(SOURCE, url, params)
    except SourceError as error:
        return _error(error.kind, str(error))

    postings = []
    for raw in data.get("results") or []:
        try:
            postings.append(Posting.model_validate(adzuna_to_posting(raw, country)).model_dump())
        except Exception:  # one malformed record must not sink the page
            continue
    return {
        "source": SOURCE,
        "ok": True,
        "error_kind": None,
        "error": None,
        "postings": postings,
        "total_available": int(data.get("count") or 0),
    }
