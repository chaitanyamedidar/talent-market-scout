"""Render a MarketBrief as a PDF, for sharing with someone who will not open Markdown.

Optional: needs ``fpdf2`` (part of the ``ui`` extra). Presentation only; every
value comes from the brief. The built-in PDF fonts cover Western European
characters, so anything else in a third-party name is replaced with "?".
"""

from __future__ import annotations

import importlib.util

from scout.render import NUMBER, demand_text, salary_band_text, sanitised
from scout.schemas import MarketBrief

COLOURS = {  # RGB
    "Favourable": (22, 128, 60), "Competitive": (190, 110, 0), "Hard to fill": (185, 40, 40),
    "High": (22, 128, 60), "Medium": (190, 110, 0), "Low": (185, 40, 40),
}
INK, MUTED, RULE = (25, 25, 25), (105, 105, 105), (210, 210, 210)
REPLACE = {"–": "-", "—": "-", "‘": "'", "’": "'", "“": '"', "”": '"',
           "•": "-", "·": "-", "₹": "INR ", "…": "..."}


def available() -> bool:
    return importlib.util.find_spec("fpdf") is not None


def _safe(text: str) -> str:
    """Text the built-in fonts can draw, with Markdown control characters neutralised."""
    for odd, plain in REPLACE.items():
        text = text.replace(odd, plain)
    text = text.replace("**", "").replace("__", "").replace("~~", "")
    return text.encode("latin-1", "replace").decode("latin-1")


def _bold_figures(text: str) -> str:
    return NUMBER.sub(r"**\1**", _safe(text))


def brief_to_pdf(brief: MarketBrief, request: dict, plan: dict) -> bytes:
    from fpdf import FPDF

    brief = sanitised(brief)  # no live links or markup from third-party names
    notes, rec, outlook = brief.run_notes, brief.recommendations, brief.hiring_outlook
    pdf = FPDF(format="A4")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.set_margins(18, 16, 18)
    pdf.add_page()
    width = pdf.epw

    def text(body: str, size: float = 10, style: str = "", colour=INK, markdown: bool = False, gap: float = 1.5):
        pdf.set_font("Helvetica", style, size)
        pdf.set_text_color(*colour)
        pdf.multi_cell(width, size * 0.5, body, markdown=markdown, new_x="LMARGIN", new_y="NEXT")
        pdf.ln(gap)

    def heading(title: str):
        pdf.ln(2)
        text(_safe(title), 13, "B", gap=0.5)
        pdf.set_draw_color(*RULE)
        pdf.line(pdf.l_margin, pdf.get_y(), pdf.l_margin + width, pdf.get_y())
        pdf.ln(2.5)

    location = request.get("location") or plan.get("location") or ""
    text(_safe(f"Talent market brief: {request['role_title']}, {location}"), 17, "B", gap=1)
    text(_safe(notes.interpretation), 9, "I", MUTED, gap=3)

    # At a glance
    rows = [
        ("Hiring outlook", outlook.label, COLOURS[outlook.label]),
        ("Demand", demand_text(brief), INK),
        ("Salary band", salary_band_text(brief), INK),
        ("Top skills", ", ".join(rec.top_skills) or "None named in the postings", INK),
        ("Advertise as", rec.job_title, INK),
    ]
    pdf.set_fill_color(245, 245, 242)
    for label, value, colour in rows:
        pdf.set_font("Helvetica", "", 9.5)
        pdf.set_text_color(*MUTED)
        pdf.cell(36, 7.5, "  " + label, fill=True)
        pdf.set_font("Helvetica", "B", 10.5)
        pdf.set_text_color(*colour)
        pdf.cell(width - 36, 7.5, _safe(value)[:95], fill=True, new_x="LMARGIN", new_y="NEXT")
    pdf.ln(3)

    heading("Summary")
    text(_bold_figures(brief.summary), markdown=True)

    heading(f"Hiring outlook: {outlook.label}")
    text(_bold_figures(outlook.reason), markdown=True)

    heading("Insights")
    dimension = None
    for insight in brief.insights:
        if insight.dimension != dimension:
            dimension = insight.dimension
            text(_safe(dimension), 10.5, "B", MUTED, gap=1)
        if insight.headline:
            text(_safe(insight.headline), 10.5, "B", gap=0.3)
        text(_safe(insight.statement), gap=0.3)
        pdf.set_font("Helvetica", "B", 8.5)
        pdf.set_text_color(*COLOURS[insight.confidence])
        tag = f"{insight.confidence} confidence"
        pdf.cell(pdf.get_string_width(tag) + 2, 4.5, tag)
        pdf.set_font("Helvetica", "", 8.5)
        pdf.set_text_color(*MUTED)
        pdf.cell(0, 4.5, _safe(f"- {insight.postings_count} postings - {insight.confidence_reason}"),
                 new_x="LMARGIN", new_y="NEXT")
        pdf.ln(2.5)

    heading("Recommendations")
    text(f"**Job title:** {_safe(rec.job_title)}", markdown=True, gap=0.8)
    band = f"{salary_band_text(brief)}. {rec.salary_note}" if rec.salary_band else rec.salary_note
    text(f"**Salary band:** {_safe(band)}", markdown=True, gap=0.8)
    skills = ", ".join(rec.top_skills) or "the postings did not name specific skills"
    text(f"**Lead the job description with:** {_safe(skills)}", markdown=True)

    heading("Run notes")
    small = dict(size=9, colour=MUTED, gap=0.6)
    if notes.questions_asked:
        for qa in notes.questions_asked:
            text(f"Q: {_safe(qa.question)}  **{_safe(qa.answer)}**", markdown=True, **small)
    else:
        text("No clarifying questions were needed.", **small)
    text(f"Postings: {notes.postings_fetched} fetched, {notes.postings_relevant} relevant, "
         f"{notes.postings_analysed} analysed for skills. Search retries used: {notes.search_retries_used} of 2.", **small)
    sources = "; ".join(f"{name}: {e.get('calls', 0)} calls, {e.get('postings', 0)} postings"
                        for name, e in notes.sources.items())
    if sources:
        text(_safe(f"Sources: {sources}."), **small)
    for label, items in (("Assumption", notes.assumptions), ("Issue", notes.issues)):
        for item in items:
            text(_safe(f"{label}: {item}"), **small)
    pdf.ln(2)
    text("Every figure is computed from the job postings fetched for this run. The hiring outlook reflects "
         "employer demand only; it does not measure how many candidates are available.", 8, "I", MUTED)

    return bytes(pdf.output())
