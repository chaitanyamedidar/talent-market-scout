"""Every number in the brief is computed here, in plain Python, from postings.

The model never calculates. It receives these figures and writes around them.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
from statistics import median
from typing import Optional

from scout.analysis import salary as sal
from scout.analysis.outlook import hiring_outlook
from scout.analysis.skills import canonical, count_skills
from scout.config import settings


def _pct(part: int, whole: int) -> int:
    return round(100 * part / whole) if whole else 0


def _age_days(posted_at: Optional[str], now: datetime) -> Optional[float]:
    if not posted_at:
        return None
    try:
        posted = datetime.fromisoformat(posted_at.replace("Z", "+00:00"))
    except ValueError:
        return None
    if posted.tzinfo is None:
        posted = posted.replace(tzinfo=timezone.utc)
    return max((now - posted).total_seconds() / 86400, 0)


def demand_stats(postings: list[dict], market_total: Optional[int], now: datetime) -> dict:
    ages = [a for a in (_age_days(p.get("posted_at"), now) for p in postings) if a is not None]
    employers = Counter(p["company"].strip() for p in postings if (p.get("company") or "").strip())
    titles = Counter(p["title"].strip() for p in postings if (p.get("title") or "").strip())
    with_employer = sum(employers.values())
    top = employers.most_common(5)
    return {
        "relevant_postings": len(postings),
        "market_total_postings": market_total,
        "postings_with_date": len(ages),
        "posted_last_7_days_pct": _pct(sum(a <= 7 for a in ages), len(ages)),
        "posted_last_14_days_pct": _pct(sum(a <= 14 for a in ages), len(ages)),
        "median_age_days": round(median(ages)) if ages else None,
        "postings_with_employer": with_employer,
        "distinct_employers": len(employers),
        "top_employers": [
            {"name": name, "postings": count, "share_pct": _pct(count, with_employer)}
            for name, count in top
        ],
        "top_5_employers_share_pct": _pct(sum(c for _, c in top), with_employer),
        "most_common_titles": [{"title": t, "postings": c} for t, c in titles.most_common(5)],
    }


def compensation_stats(postings: list[dict], currency: str) -> dict:
    values: list[float] = []
    statuses: Counter = Counter()
    for posting in postings:
        value, status = sal.annual_salary(posting, currency)
        statuses[status] += 1
        if value is not None:
            values.append(value)
    values.sort()
    sufficient = len(values) >= settings.min_salaries_for_range
    result = {
        "currency": currency,
        "period": "year",
        "postings_with_stated_pay": len(values),
        "stated_pay_share_pct": _pct(len(values), len(postings)),
        "postings_with_estimated_pay_only": statuses["predicted"],
        "postings_without_pay": statuses["missing"],
        "salaries_dropped_as_implausible": statuses["implausible"] + statuses["unconvertible"],
        "enough_data_for_a_range": sufficient,
        "median": None,
        "middle_50_low": None,
        "middle_50_high": None,
        "spread_ratio": None,
    }
    if sufficient:
        mid = sal.percentile(values, 0.5)
        low, high = sal.percentile(values, 0.25), sal.percentile(values, 0.75)
        result.update(
            median=sal.round_money(mid),
            middle_50_low=sal.round_money(low),
            middle_50_high=sal.round_money(high),
            spread_ratio=round((high - low) / mid, 2) if mid else None,
        )
    return result


def skills_stats(extractions: list[dict], aliases: dict[str, str], specified: list[str]) -> dict:
    with_skills = [e for e in extractions if e.get("skills")]
    counts = count_skills(with_skills, aliases)
    # A skill the user filtered on would show up in nearly every posting, so it
    # is reported as "specified by you" and kept out of the ranking.
    specified_names = {canonical(s, aliases).lower() for s in specified}
    # Ties are broken alphabetically so the same data always gives the same ranking.
    ranked = sorted(
        ((s, c) for s, c in counts.items() if s.lower() not in specified_names),
        key=lambda item: (-item[1], item[0].lower()),
    )
    return {
        "postings_with_skills": len(with_skills),
        "top_skills": [
            {"skill": skill, "postings": count, "share_pct": _pct(count, len(with_skills))}
            for skill, count in ranked[:10]
        ],
        "specified_by_user": sorted({canonical(s, aliases) for s in specified}),
    }


def _mix(extractions: list[dict], field: str) -> dict:
    counts = Counter(e.get(field) or "unknown" for e in extractions)
    return dict(counts.most_common())


def compute_stats(
    postings: list[dict],
    extractions: list[dict],
    aliases: dict[str, str],
    *,
    fetched: int,
    market_total: Optional[int],
    currency: str,
    specified_skills: list[str],
    retries_used: int,
    narrowed: bool,
    now: Optional[datetime] = None,
) -> dict:
    """``postings`` are the relevant ones; ``extractions`` are their per-posting results."""
    now = now or datetime.now(timezone.utc)
    by_key = {e["key"]: e for e in extractions}  # a re-run batch cannot double count
    extractions = [by_key[p["key"]] for p in postings if p["key"] in by_key]

    demand = demand_stats(postings, market_total, now)
    return {
        "counts": {"fetched": fetched, "relevant": len(postings), "analysed": len(extractions)},
        "demand": demand,
        "compensation": compensation_stats(postings, currency),
        "skills": skills_stats(extractions, aliases, specified_skills),
        "mix": {"seniority": _mix(extractions, "seniority"), "work_mode": _mix(extractions, "work_mode")},
        "outlook": hiring_outlook(
            relevant=len(postings),
            market_total=market_total,
            distinct_employers=demand["distinct_employers"],
            median_age_days=demand["median_age_days"],
            retries_used=retries_used,
            narrowed=narrowed,
        ),
    }
