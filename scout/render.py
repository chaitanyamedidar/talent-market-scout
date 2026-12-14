"""Render a MarketBrief as Markdown. Presentation only: no numbers are computed here.

The brief is laid out for a reader who skims: an "At a glance" block first, a
bold headline on every insight, and figures in bold in the summary.

``rich=True`` adds Streamlit colour badges (outlook and confidence) for the web
UI. The plain form is what is saved to disk and renders anywhere, e.g. GitHub.
"""

from __future__ import annotations

import re

from scout.schemas import MarketBrief

OUTLOOK_COLOUR = {"Favourable": "green", "Competitive": "orange", "Hard to fill": "red"}
CONFIDENCE_COLOUR = {"High": "green", "Medium": "orange", "Low": "red"}

# A figure worth the eye: 83, 184,000, $175,000, 41%, 3.5. Numbers that only name a
# window or a group ("last 14 days", "middle 50%", "top 5") are left plain.
NUMBER = re.compile(
    r"(?<![\w*$])(?<!last )(?<!middle )(?<!top )(?<!past )"
    r"(\$?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?)(?![\w*])"
)


URL = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
MARKUP = str.maketrans({"[": "(", "]": ")", "<": "", ">": "", "`": "'", "|": "/", "\n": " ", "\r": " "})


def plain(text: str) -> str:
    """Guardrail: make third-party text inert before it is shown as Markdown.

    Employer names, job titles and skills come from job postings, and they reach
    the brief both directly and inside sentences the model wrote. A name such as
    "[Apply here](http://...)" would otherwise render as a live link or an image.
    Links are removed and the characters that build links, images, HTML, code
    spans and table cells are replaced. Ordinary names (C++, C#, Node.js, AT&T)
    are unchanged.
    """
    return URL.sub("(link removed)", text or "").translate(MARKUP).replace("**", "").replace("__", "")


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def bold_figures(text: str) -> str:
    """Put the figures in a sentence in bold, so they stand out when skimming."""
    return NUMBER.sub(r"**\1**", text)


def salary_band_text(brief: MarketBrief) -> str:
    band = brief.recommendations.salary_band
    if not band:
        return "Not enough postings state pay"
    return f"{_money(band.low, band.currency)} to {_money(band.high, band.currency)} per {band.period}"


def demand_text(brief: MarketBrief) -> str:
    first = next((i for i in brief.insights if i.headline), None)
    return first.headline if first else f"{brief.run_notes.postings_relevant} relevant postings"


def sanitised(brief: MarketBrief) -> MarketBrief:
    """A copy of the brief with every free-text field passed through ``plain``."""
    safe = brief.model_copy(deep=True)
    safe.summary = plain(safe.summary)
    safe.hiring_outlook.reason = plain(safe.hiring_outlook.reason)
    for insight in safe.insights:
        insight.headline, insight.statement = plain(insight.headline), plain(insight.statement)
    rec, notes = safe.recommendations, safe.run_notes
    rec.job_title, rec.salary_note = plain(rec.job_title), plain(rec.salary_note)
    rec.top_skills = [plain(skill) for skill in rec.top_skills]
    notes.interpretation = plain(notes.interpretation)
    notes.assumptions = [plain(a) for a in notes.assumptions]
    notes.issues = [plain(i) for i in notes.issues]
    for qa in notes.questions_asked:
        qa.question, qa.answer = plain(qa.question), plain(qa.answer)
    return safe


def _badge(text: str, colour: str, rich: bool) -> str:
    return f":{colour}-badge[{text}]" if rich else f"**{text}**"


def brief_to_markdown(brief: MarketBrief, request: dict, plan: dict, rich: bool = False) -> str:
    brief = sanitised(brief)
    notes, rec, outlook = brief.run_notes, brief.recommendations, brief.hiring_outlook
    searched = plan.get("location") or f"the whole country ({plan.get('country_code', '').upper()})"
    requested = request.get("location") or searched
    lines = [f"# Talent market brief: {request['role_title']}, {requested}", ""]
    if searched.lower() != requested.lower():
        lines += [f"_Too few postings were found in {requested}, so the figures below cover {searched}._", ""]

    lines += [
        "## At a glance",
        "",
        "| | |",
        "|---|---|",
        f"| **Hiring outlook** | {_badge(outlook.label, OUTLOOK_COLOUR[outlook.label], rich)} |",
        f"| **Demand** | **{demand_text(brief)}** |",
        f"| **Salary band** | **{salary_band_text(brief)}** |",
        f"| **Top skills** | **{', '.join(rec.top_skills) or 'None named in the postings'}** |",
        f"| **Advertise as** | **{rec.job_title}** |",
        "",
        "## Summary",
        bold_figures(brief.summary),
        "",
        f"## Hiring outlook: {outlook.label}",
        bold_figures(outlook.reason),
        "",
        "## Insights",
    ]

    dimension = None
    for insight in brief.insights:
        if insight.dimension != dimension:
            dimension = insight.dimension
            lines += ["", f"### {dimension}", ""]
        statement = insight.statement
        headline = f"**{insight.headline}.** " if insight.headline else ""
        tag = _badge(f"{insight.confidence} confidence", CONFIDENCE_COLOUR[insight.confidence], rich)
        lines.append(f"- {headline}{statement}  ")
        lines.append(f"  {tag} · {insight.postings_count} postings · _{insight.confidence_reason}_")

    lines += ["", "## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        lines.append(f"- **Salary band:** {salary_band_text(brief)}. {rec.salary_note}")
    else:
        lines.append(f"- **Salary band:** {rec.salary_note}")
    lines.append(
        f"- **Lead the job description with:** {', '.join(rec.top_skills)}"
        if rec.top_skills
        else "- **Lead the job description with:** the postings did not name specific skills."
    )

    lines += ["", "## Run notes", "", f"- {notes.interpretation}"]
    if notes.questions_asked:
        lines.append("- Questions asked:")
        lines += [f"  - {qa.question} **{qa.answer}**" for qa in notes.questions_asked]
    else:
        lines.append("- No clarifying questions were needed.")
    lines.append(
        f"- Postings: {notes.postings_fetched} fetched, {notes.postings_relevant} relevant, "
        f"{notes.postings_analysed} analysed for skills."
    )
    for source, entry in notes.sources.items():
        errors = f", errors: {', '.join(entry['errors'])}" if entry.get("errors") else ""
        lines.append(f"- Source {source}: {entry.get('calls', 0)} calls, {entry.get('postings', 0)} postings{errors}.")
    lines.append(f"- Search retries used: {notes.search_retries_used} of 2.")
    if notes.assumptions:
        lines.append("- Assumptions:")
        lines += [f"  - {a}" for a in notes.assumptions]
    if notes.issues:
        lines.append("- Issues during the run:")
        lines += [f"  - {i}" for i in notes.issues]
    lines += [
        "",
        "_Every figure above is computed from the job postings fetched for this run. "
        "The hiring outlook reflects employer demand only; it does not measure how many candidates are available._",
        "",
    ]
    return "\n".join(lines)
