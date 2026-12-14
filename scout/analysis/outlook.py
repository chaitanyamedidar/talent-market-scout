"""Hiring outlook: a rule-based score from demand-side signals.

We only see job postings (employer demand), not how many candidates exist. So
this is a proxy: it measures how much competition an employer faces for the
role, not the true supply of talent. Each signal adds to a "pressure" score.

  pressure >= 4  -> Hard to fill
  pressure 2-3   -> Competitive
  pressure <= 1  -> Favourable
"""

from __future__ import annotations

from typing import Optional

LABEL_MEANING = {
    "Favourable": "Limited competition from other employers for this profile; standard pay should be competitive.",
    "Competitive": "Many employers are chasing the same profile; pay and ad quality matter.",
    "Hard to fill": "High demand or a scarce profile; expect a long time-to-hire or premium pay.",
}


def hiring_outlook(
    relevant: int,
    market_total: Optional[int],
    distinct_employers: int,
    median_age_days: Optional[float],
    retries_used: int,
    narrowed: bool,
) -> dict:
    pressure = 0
    signals: list[str] = []
    volume = market_total if market_total is not None else relevant

    if volume >= 300:
        pressure += 2
        signals.append(f"very high posting volume ({volume} postings reported by the largest single search)")
    elif volume >= 100:
        pressure += 1
        signals.append(f"high posting volume ({volume} postings reported by the largest single search)")
    else:
        signals.append(f"modest posting volume ({volume} postings reported by the largest single search)")

    if distinct_employers >= 30:
        pressure += 1
        signals.append(f"{distinct_employers} different employers are hiring")
    elif distinct_employers:
        signals.append(f"{distinct_employers} different employers are hiring")

    if median_age_days is not None and median_age_days >= 20:
        pressure += 1
        signals.append(f"postings stay open a long time (median age {median_age_days:g} days)")

    if narrowed and retries_used > 0:
        pressure += 1
        signals.append("the exact profile was scarce, so the search had to be broadened")

    label = "Hard to fill" if pressure >= 4 else "Competitive" if pressure >= 2 else "Favourable"
    return {"label": label, "meaning": LABEL_MEANING[label], "pressure_score": pressure, "signals": signals}
