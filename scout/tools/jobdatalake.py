"""The JobDataLake jobs API, exposed to the model as a LangChain tool.

JobDataLake reads public company career pages and applicant tracking systems.
Search results carry structured required skills, seniority and a salary range
in USD, but no description text; one request costs one credit.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Optional

from langchain_core.tools import tool

from scout.config import settings
from scout.schemas import Posting
from scout.tools.http import SourceError, request_json
from scout.tools.normalise import dedupe_key

SOURCE = "jobdatalake"
URL = "https://api.jobdatalake.com/v1/jobs"
PAGE_SIZE = 100
EMPLOYMENT = {"permanent": "full_time", "contract": "contract"}  # our terms -> theirs
WORK_MODE = {"fully_remote": "remote", "hybrid": "hybrid", "on_site": "on-site"}


def _error(kind: str, message: str) -> dict:
    return {"source": SOURCE, "ok": False, "error_kind": kind, "error": message, "postings": [], "total_available": 0}


def _posted_at(value) -> Optional[str]:
    """The API returns a Unix timestamp; accept seconds or milliseconds."""
    if not isinstance(value, (int, float)) or value <= 0:
        return None
    seconds = value / 1000 if value > 1e11 else value
    return datetime.fromtimestamp(seconds, tz=timezone.utc).isoformat()


def _pick_location(locations: list, searched: str, country_code: str = "") -> tuple[Optional[str], Optional[str]]:
    """(city, region) from the location that matches the search, else the first real place."""
    places = [p for p in locations if isinstance(p, str) and p.strip()]
    wanted = searched.split(",")[0].strip().lower()
    match = next((p for p in places if wanted and wanted in p.lower()), None)
    chosen = match or next((p for p in places if p.strip().lower() != "remote"), None)
    if not chosen:
        return None, None
    parts = [p.strip() for p in chosen.split(",") if p.strip()]
    # Real locations are free text taken from career sites, e.g.
    # "Austin Domain 11 - HomeAway, United States" or "Bangalore, IN". When the
    # searched city is in it, use the searched name so that the same job from
    # another source gets the same dedupe key.
    city = searched.split(",")[0].strip().title() if match else parts[0]
    # The second part is kept as a region only when it looks like a state
    # code ("TX"); country names and country codes are not regions.
    second = parts[1] if len(parts) > 1 else ""
    is_state = len(second) == 2 and second.isalpha() and second.upper() != (country_code or "").upper()
    return city, (second.upper() if is_state else None)


def jobdatalake_to_posting(raw: dict, country_code: str, searched_location: str = "") -> dict:
    title = (raw.get("title") or "").strip()
    company = (raw.get("company_name") or "").strip() or None
    city, region = _pick_location(raw.get("locations") or [], searched_location, country_code)
    skills = [s.strip() for s in raw.get("required_skills") or [] if isinstance(s, str) and s.strip()]
    seniority = [s for s in raw.get("seniority") or [] if isinstance(s, str)]
    low, high = raw.get("salary_min_usd"), raw.get("salary_max_usd")
    has_salary = isinstance(low, (int, float)) or isinstance(high, (int, float))

    # There is no description in search results, so the structured fields are
    # written out as a short text for the screening and extraction steps.
    facts = []
    if isinstance(raw.get("role"), str) and raw["role"].strip():
        facts.append(f"Role category: {raw['role'].strip()}.")
    if skills:
        facts.append(f"Required skills: {', '.join(skills)}.")
    if seniority:
        facts.append(f"Seniority: {', '.join(seniority)}.")
    if raw.get("remote_type") in WORK_MODE:
        facts.append(f"Work mode: {WORK_MODE[raw['remote_type']]}.")

    return {
        "key": dedupe_key(title, company, city),
        "source": SOURCE,
        "source_id": str(raw.get("job_handle") or ""),
        "title": title,
        "company": company,
        "city": city,
        "region": region,
        "country_code": country_code,
        "description": " ".join(facts),
        "posted_at": _posted_at(raw.get("posted_at")),
        "url": raw.get("url"),
        # Salaries are given in thousands of USD per year.
        "salary_min": low * 1000 if isinstance(low, (int, float)) else None,
        "salary_max": high * 1000 if isinstance(high, (int, float)) else None,
        "salary_currency": "USD" if has_salary else None,
        "salary_period": "year" if has_salary else None,
        "salary_is_predicted": False,
        "employment_type": {"full_time": "permanent", "contract": "contract"}.get(raw.get("employment_type")),
        "skills": skills,
    }


@tool
def search_jobdatalake(
    title: str,
    location: str,
    country_code: str,
    keywords: str = "",
    page: int = 1,
    max_days_old: int = 30,
    employment_type: Optional[str] = None,
) -> dict:
    """Search JobDataLake for job postings taken from company career sites.

    Each posting has structured required skills, seniority and often a salary
    range, which the other sources lack. Strongest for professional and tech
    roles at companies with their own career site. Up to 100 postings per page.

    Args:
        title: One job title to search for, e.g. "Backend Engineer". Matches title, company and skills.
        location: City or region name, e.g. "Austin". Empty for the whole country.
        country_code: Two-letter country code, e.g. "us".
        keywords: Optional extra terms, space separated.
        page: Result page, starting at 1.
        max_days_old: Only postings newer than this many days.
        employment_type: Optional "permanent" or "contract".
    """
    if not settings.jobdatalake_api_key:
        return _error("auth", "JobDataLake is not configured (JOBDATALAKE_API_KEY).")
    country = (country_code or "").strip().lower()
    since = datetime.now(timezone.utc) - timedelta(days=max(1, int(max_days_old)))
    params = {
        "q": " ".join(part for part in (title.strip(), keywords.strip()) if part) or "*",
        "countries": country.upper(),
        # Rounded to the day so that repeated runs can reuse the dev cache.
        "posted_after": int(since.replace(hour=0, minute=0, second=0, microsecond=0).timestamp() * 1000),
        "page": max(1, int(page)),
        "per_page": PAGE_SIZE,
        "sort_by": "posted_at:desc",
    }
    if location.strip():
        # Location is matched as free text against what career sites wrote, so
        # "Houston, Texas" misses postings that say "Houston, TX". In testing
        # the full string found 2 postings where the city alone found 35.
        params["location"] = location.split(",")[0].strip()
    if employment_type in EMPLOYMENT:
        params["employment_type"] = EMPLOYMENT[employment_type]

    try:
        data = request_json(
            SOURCE, "GET", URL, params=params, headers={"X-API-Key": settings.jobdatalake_api_key}
        )
    except SourceError as error:
        return _error(error.kind, str(error))

    postings = []
    for raw in data.get("jobs") or []:
        try:
            posting = Posting.model_validate(jobdatalake_to_posting(raw, country, location)).model_dump()
        except Exception:  # one malformed record must not sink the page
            continue
        if posting["title"]:
            postings.append(posting)
    return {
        "source": SOURCE,
        "ok": True,
        "error_kind": None,
        "error": None,
        "postings": postings,
        "total_available": int(data.get("found") or 0),
    }
