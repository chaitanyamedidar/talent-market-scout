"""Turn each source's posting into the common Posting shape, and build dedupe keys."""

from __future__ import annotations

import re

COMPANY_SUFFIXES = re.compile(
    r"\b(pvt|private|ltd|limited|llc|llp|inc|incorporated|corp|corporation|co|plc|gmbh|"
    r"technologies|technology|solutions|services|group|india)\b"
)
NON_ALNUM = re.compile(r"[^a-z0-9]+")

# Adzuna reports salaries as annual figures in the country's own currency.
ADZUNA_CURRENCY = {
    "gb": "GBP", "us": "USD", "in": "INR", "ca": "CAD", "au": "AUD", "nz": "NZD",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR",
    "be": "EUR",
}


def _norm(text: str | None) -> str:
    return NON_ALNUM.sub(" ", (text or "").lower()).strip()


def dedupe_key(title: str | None, company: str | None, city: str | None) -> str:
    """Normalised title + company + city, so the same job matches across sources."""
    company_norm = " ".join(COMPANY_SUFFIXES.sub(" ", _norm(company)).split())
    return "|".join((_norm(title), company_norm, _norm(city)))


def adzuna_to_posting(raw: dict, country_code: str) -> dict:
    area = (raw.get("location") or {}).get("area") or []
    # area runs from country down to the most local place, e.g. ["US", "Texas", "Travis County", "Austin"]
    city = area[-1] if len(area) >= 2 else (raw.get("location") or {}).get("display_name")
    region = area[1] if len(area) >= 2 else None
    company = (raw.get("company") or {}).get("display_name")
    title = re.sub(r"</?strong>", "", raw.get("title") or "").strip()
    has_salary = raw.get("salary_min") is not None or raw.get("salary_max") is not None
    return {
        "key": dedupe_key(title, company, city),
        "source": "adzuna",
        "source_id": str(raw.get("id", "")),
        "title": title,
        "company": company,
        "city": city,
        "region": region,
        "country_code": country_code,
        "description": re.sub(r"</?strong>", "", raw.get("description") or "").strip(),
        "posted_at": raw.get("created"),
        "url": raw.get("redirect_url"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_currency": ADZUNA_CURRENCY.get(country_code) if has_salary else None,
        "salary_period": "year" if has_salary else None,
        "salary_is_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "employment_type": raw.get("contract_type"),
    }
