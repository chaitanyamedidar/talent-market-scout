"""The skimmable brief: figures in bold, a headline per insight, and the PDF export."""

import json
from pathlib import Path

import pytest

from scout import pdf
from scout.nodes.brief import insight_headline
from scout.render import bold_figures, brief_to_markdown
from scout.schemas import MarketBrief

SAMPLE = Path(__file__).parent.parent / "samples" / "ambiguous_engineer_texas" / "brief.json"
REQUEST = {"role_title": "Engineer", "location": "Austin, Texas"}
PLAN = {"location": "Austin, Texas", "country_code": "us"}


def sample_brief() -> MarketBrief:
    return MarketBrief.model_validate(json.loads(SAMPLE.read_text(encoding="utf-8")))


def test_figures_are_bold_but_window_sizes_are_not():
    text = "Of 58 postings, 49% were posted in the last 14 days; the middle 50% is $169,000 to $215,000."
    assert bold_figures(text) == (
        "Of **58** postings, **49%** were posted in the last 14 days; the middle 50% is **$169,000** to **$215,000**."
    )


def test_headlines_come_from_the_facts():
    assert insight_headline({"id": "pay_range", "facts": {"enough_data_for_a_range": False}}) == "Not enough pay data for a range"
    assert insight_headline({"id": "pay_range", "facts": {"median": 175000.0, "currency": "USD"}}) == "Median pay 175,000 USD a year"
    assert insight_headline({"id": "top_skills", "facts": {"top_skills": []}}) == "No skills named in the postings"


def test_markdown_has_a_glance_block_and_a_headline_per_insight():
    brief = sample_brief()
    plain = brief_to_markdown(brief, REQUEST, PLAN)
    assert "## At a glance" in plain and "-badge[" not in plain
    for insight in brief.insights:
        assert f"**{insight.headline}.**" in plain
    assert f":orange-badge[{brief.hiring_outlook.label}]" in brief_to_markdown(brief, REQUEST, PLAN, rich=True)


def test_pdf_export_handles_text_outside_the_built_in_font():
    if not pdf.available():
        pytest.skip("fpdf2 is not installed")
    brief = sample_brief()
    brief.recommendations.job_title = "Engineer \u2013 \u20b9 \u30c7\u30fc\u30bf **bold**"
    assert pdf.brief_to_pdf(brief, REQUEST, PLAN).startswith(b"%PDF")
