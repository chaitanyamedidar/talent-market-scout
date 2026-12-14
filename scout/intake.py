"""Optional request details chosen from pickers (web UI) instead of typed.

The assessment's intake step accepts a role, a location and optional details
(seniority, remote or on-site, currency). The pickers only add plain sentences
to the request text, so a picked detail is read exactly like a typed one, the
CLI needs nothing new, and a request with no picks is unchanged.
"""

from __future__ import annotations

from scout.analysis.salary import USD_PER_UNIT
from scout.config import settings

ANY = "Any"
LEVELS = {
    "Entry (0-2 years)": "entry (0-2 years)",
    "Mid (3-5 years)": "mid (3-5 years)",
    "Senior (6+ years)": "senior (6+ years)",
}
WORK_MODES = ("remote", "hybrid", "on-site")
CURRENCIES = tuple(sorted(USD_PER_UNIT))


def compose_request(text: str, level: str = ANY, work_mode: str = ANY, currency: str = ANY) -> str:
    """The request text with any picked details appended as stated facts."""
    details = []
    if level in LEVELS:
        details.append(f"Level: {LEVELS[level]}.")
    if work_mode in WORK_MODES:
        details.append(f"Work mode: {work_mode}.")
    if currency in CURRENCIES:
        details.append(f"Show salaries in {currency}.")
    # Keep the whole request inside the length cap without losing the picked details.
    room = max(settings.max_request_chars - sum(len(d) + 1 for d in details), 0)
    return " ".join([text.strip()[:room], *details]).strip()
