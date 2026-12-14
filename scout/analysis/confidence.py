"""Confidence tags. The rule is the same for every insight and lives here.

  High    50+ postings behind the insight, and the data is consistent
  Medium  15-49 postings, or 50+ with mixed signals
  Low     fewer than 15

Why these thresholds: below 15 postings one large employer can swing any
share or median; from about 50 a single employer rarely moves a figure by more
than a few points. For salary insights the count is postings with a stated
salary, not all postings.
"""

from __future__ import annotations

from scout.config import settings


def tag(postings: int, consistent: bool = True, mixed_reason: str = "") -> tuple[str, str]:
    """Return (tag, one-line reason)."""
    noun = "posting" if postings == 1 else "postings"
    if postings >= settings.high_confidence_min:
        if consistent:
            return "High", f"Based on {postings} {noun} with consistent data."
        return "Medium", f"Based on {postings} {noun}, but {mixed_reason}."
    if postings >= settings.medium_confidence_min:
        extra = f", and {mixed_reason}" if not consistent and mixed_reason else ""
        return "Medium", f"Based on {postings} {noun}{extra}; share with a caveat."
    return "Low", f"Based on only {postings} {noun}; directional only."
