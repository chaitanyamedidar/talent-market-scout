"""Salary normalisation: every stated salary becomes one annual figure in one currency.

Only salaries stated by the employer count. A source's own estimate
("predicted") is excluded here and reported separately.
"""

from __future__ import annotations

from typing import Optional

# Working time used to annualise: 40 h x 52 weeks, 5 days x 52 weeks, 12 months.
PERIOD_TO_YEAR = {"year": 1, "month": 12, "day": 260, "hour": 2080}

# Fixed, approximate rates to USD. Used only when a posting's currency differs
# from the brief's currency; any conversion is recorded as an assumption.
USD_PER_UNIT = {
    "USD": 1.0, "INR": 0.012, "GBP": 1.27, "EUR": 1.08, "CAD": 0.73, "AUD": 0.66,
    "NZD": 0.60, "SGD": 0.74, "ZAR": 0.055, "BRL": 0.18, "MXN": 0.055, "PLN": 0.25,
    "CHF": 1.13,
}

# Plausible annual full-time pay per currency. Values outside the range are
# almost always a period mix-up (an hourly rate labelled annual) and are dropped.
PLAUSIBLE_ANNUAL = {
    "USD": (12_000, 1_000_000), "GBP": (10_000, 800_000), "EUR": (10_000, 800_000),
    "CAD": (15_000, 1_000_000), "AUD": (15_000, 1_000_000), "NZD": (15_000, 1_000_000),
    "SGD": (12_000, 1_000_000), "CHF": (15_000, 1_000_000), "INR": (100_000, 30_000_000),
    "ZAR": (40_000, 10_000_000), "BRL": (12_000, 3_000_000), "MXN": (40_000, 10_000_000),
    "PLN": (20_000, 2_000_000),
}

COUNTRY_CURRENCY = {
    "gb": "GBP", "us": "USD", "in": "INR", "ca": "CAD", "au": "AUD", "nz": "NZD",
    "sg": "SGD", "za": "ZAR", "br": "BRL", "mx": "MXN", "pl": "PLN", "ch": "CHF",
    "de": "EUR", "fr": "EUR", "es": "EUR", "it": "EUR", "nl": "EUR", "at": "EUR", "be": "EUR",
}


def convert(amount: float, from_currency: str, to_currency: str) -> Optional[float]:
    if from_currency == to_currency:
        return amount
    if from_currency not in USD_PER_UNIT or to_currency not in USD_PER_UNIT:
        return None
    return amount * USD_PER_UNIT[from_currency] / USD_PER_UNIT[to_currency]


def annual_salary(posting: dict, target_currency: str) -> tuple[Optional[float], str]:
    """Return (annual midpoint in target currency, status).

    status is one of: "stated", "predicted", "missing", "implausible", "unconvertible".
    Only "stated" comes with a value.
    """
    low, high = posting.get("salary_min"), posting.get("salary_max")
    if low is None and high is None:
        return None, "missing"
    if posting.get("salary_is_predicted"):
        return None, "predicted"
    low = high if low is None else low
    high = low if high is None else high
    midpoint = (float(low) + float(high)) / 2
    annual = midpoint * PERIOD_TO_YEAR.get(posting.get("salary_period") or "year", 1)

    currency = posting.get("salary_currency") or target_currency
    converted = convert(annual, currency, target_currency)
    if converted is None:
        return None, "unconvertible"
    bounds = PLAUSIBLE_ANNUAL.get(target_currency)
    if bounds and not bounds[0] <= converted <= bounds[1]:
        return None, "implausible"
    return converted, "stated"


def percentile(sorted_values: list[float], fraction: float) -> float:
    """Linear-interpolated percentile of an already sorted list."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = fraction * (len(sorted_values) - 1)
    lower = int(position)
    upper = min(lower + 1, len(sorted_values) - 1)
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * (position - lower)


def round_money(value: float) -> int:
    """Round to a figure a person would quote: nearest 1,000 (or 100 for small values)."""
    return int(round(value, -3)) if value >= 50_000 else int(round(value, -2))
