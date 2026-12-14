"""Parse a salary written as free text (e.g. Jooble's "salary" string).

Examples handled: "$50,000 - $70,000", "17,600 UAH", "$25 - $30 per hour",
"£45k a year", "INR 8,00,000 - 12,00,000 per annum", "₹50,000 per month".

Returns None when no amount can be read; the posting then counts as having no
stated pay. Nothing is guessed beyond one documented rule: an amount with no
period that is too small to be annual pay is read as an hourly rate.
"""

from __future__ import annotations

import re
from typing import Optional

SYMBOLS = {"$": "USD", "£": "GBP", "€": "EUR", "₹": "INR"}
CODES = {"USD", "GBP", "EUR", "INR", "CAD", "AUD", "NZD", "SGD", "ZAR", "BRL", "MXN", "PLN", "CHF", "UAH"}
AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k\b|lakh|lac|lpa)?", re.IGNORECASE)
PERIODS = (
    ("hour", re.compile(r"\b(per|an|a|/)\s*(hour|hr)\b|/\s*hr?\b|\bhourly\b", re.IGNORECASE)),
    ("day", re.compile(r"\b(per|a|/)\s*day\b|\bdaily\b", re.IGNORECASE)),
    ("month", re.compile(r"\b(per|a|/)\s*(month|mo)\b|\bmonthly\b|\bp\.?m\.?\b", re.IGNORECASE)),
    ("year", re.compile(r"\b(per|a|/)\s*(year|yr|annum)\b|\bannual(ly)?\b|\byearly\b|\bp\.?a\.?\b|\blpa\b", re.IGNORECASE)),
)
# Below these, an amount with no period cannot be a full-time annual salary.
HOURLY_IF_BELOW = {"USD": 500, "GBP": 500, "EUR": 500, "CAD": 500, "AUD": 500}


def parse_salary_text(text: Optional[str], default_currency: Optional[str] = None) -> Optional[dict]:
    if not text or not text.strip():
        return None
    currency = next((code for symbol, code in SYMBOLS.items() if symbol in text), None)
    if currency is None:
        currency = next((c for c in CODES if re.search(rf"\b{c}\b", text, re.IGNORECASE)), default_currency)

    amounts: list[float] = []
    for number, suffix in AMOUNT.findall(text):
        value = float(number.replace(",", ""))
        suffix = suffix.lower()
        if suffix == "k":
            value *= 1_000
        elif suffix in ("lakh", "lac", "lpa"):
            value *= 100_000
        if value > 0:
            amounts.append(value)
    if not amounts:
        return None
    low, high = min(amounts[:2]), max(amounts[:2])

    period = next((name for name, pattern in PERIODS if pattern.search(text)), None)
    if period is None and currency in HOURLY_IF_BELOW and high < HOURLY_IF_BELOW[currency]:
        period = "hour"
    return {"salary_min": low, "salary_max": high, "salary_currency": currency, "salary_period": period or "year"}
