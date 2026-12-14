"""The Jooble jobs API, exposed to the model as a LangChain tool.

Jooble issues one API key per country site, so this source is available only
for countries with a configured key (see config.jooble_keys). Its results are
short snippets with a free-text salary, and it has no date filter, so
postings older than the requested window are dropped here.
"""

from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone

from langchain_core.tools import tool

from scout.analysis.salary import COUNTRY_CURRENCY
from scout.analysis.salary_text import parse_salary_text
from scout.config import settings
from scout.schemas import Posting
from scout.tools.http import SourceError, post_json
from scout.tools.normalise import dedupe_key

SOURCE = "jooble"
PAGE_SIZE = 50
HOSTS = {"us": "jooble.org", "gb": "uk.jooble.org"}  # other countries: <code>.jooble.org
TAGS = re.compile(r"<[^>]+>|&nbsp;")


def _error(kind: str, message: str) -> dict:
    return {"source": SOURCE, "ok": False, "error_kind": kind, "error": message, "postings": [], "total_available": 0}


def jooble_to_posting(raw: dict, country_code: str) -> dict:
    place = [p.strip() for p in (raw.get("location") or "").split(",") if p.strip()]
    title = " ".join(TAGS.sub(" ", raw.get("title") or "").split())
    company = (raw.get("company") or "").strip() or None
    city = place[0] if place else None
    salary = parse_salary_text(raw.get("salary"), COUNTRY_CURRENCY.get(country_code)) or {}
    return {
        "key": dedupe_key(title, company, city),
        "source": SOURCE,
        "source_id": str(raw.get("id", "")),
        "title": title,
        "company": company,
        "city": city,
        "region": place[1] if len(place) > 1 else None,
        "country_code": country_code,
        "description": " ".join(TAGS.sub(" ", raw.get("snippet") or "").split()),
        "posted_at": raw.get("updated"),
        "url": raw.get("link"),
        "salary_min": salary.get("salary_min"),
        "salary_max": salary.get("salary_max"),
        "salary_currency": salary.get("salary_currency"),
        "salary_period": salary.get("salary_period"),
        "salary_is_predicted": False,
        "employment_type": (raw.get("type") or "").strip().lower() or None,
    }


def _is_recent(posted_at: str | None, max_days_old: int) -> bool:
    if not posted_at:
        return True  # undated postings are kept, and simply don't count in recency figures
    try:
        posted = datetime.fromisoformat(posted_at.replace("Z", "+00:00"))
    except ValueError:
        return True
    if posted.tzinfo is None:
        posted = posted.replace(tzinfo=timezone.utc)
    return posted >= datetime.now(timezone.utc) - timedelta(days=max_days_old)


@tool
def search_jooble(
    title: str,
    location: str,
    country_code: str,
    keywords: str = "",
    page: int = 1,
    max_days_old: int = 30,
) -> dict:
    """Search Jooble for job postings. Broad coverage, including smaller towns; short snippets, salary often missing.

    Matches the words anywhere in a posting, so results are noisier than a
    title search. Returns up to 50 postings per page.

    Args:
        title: One job title to search for, e.g. "Backend Engineer".
        location: City or region name, e.g. "Austin". Required by Jooble.
        country_code: Lowercase two-letter country code, e.g. "us".
        keywords: Optional extra terms, space separated.
        page: Result page, starting at 1.
        max_days_old: Postings older than this many days are dropped.
    """
    country = (country_code or "").strip().lower()
    key = settings.jooble_keys.get(country)
    if not key:
        configured = ", ".join(sorted(settings.jooble_keys)) or "none"
        return _error("unsupported_country", f"No Jooble key is configured for '{country}'. Configured: {configured}.")

    body = {
        "keywords": " ".join(part for part in (title.strip(), keywords.strip()) if part),
        "location": location.strip(),
        "page": max(1, int(page)),
        "ResultOnPage": PAGE_SIZE,
    }
    host = HOSTS.get(country, f"{country}.jooble.org")
    try:
        data = post_json(SOURCE, f"https://{host}/api/{key}", body, cache_id=f"jooble:{host}")
    except SourceError as error:
        return _error(error.kind, str(error))

    postings = []
    for raw in data.get("jobs") or []:
        try:
            posting = Posting.model_validate(jooble_to_posting(raw, country)).model_dump()
        except Exception:  # one malformed record must not sink the page
            continue
        if posting["title"] and _is_recent(posting["posted_at"], max(1, int(max_days_old))):
            postings.append(posting)
    return {
        "source": SOURCE,
        "ok": True,
        "error_kind": None,
        "error": None,
        "postings": postings,
        "total_available": int(data.get("totalCount") or 0),
    }
