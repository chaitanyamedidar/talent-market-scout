"""Render a MarketBrief as Markdown. Presentation only: no numbers are computed here."""

from __future__ import annotations

from scout.schemas import MarketBrief


def _money(value: float, currency: str) -> str:
    return f"{currency} {value:,.0f}"


def brief_to_markdown(brief: MarketBrief, request: dict, plan: dict) -> str:
    notes = brief.run_notes
    searched = plan.get("location") or f"the whole country ({plan.get('country_code', '').upper()})"
    requested = request.get("location") or searched
    lines = [f"# Talent market brief: {request['role_title']}, {requested}", ""]
    if searched.lower() != requested.lower():
        lines += [f"_Too few postings were found in {requested}, so the figures below cover {searched}._", ""]
    lines += [
        "## Summary",
        brief.summary,
        "",
        f"## Hiring outlook: {brief.hiring_outlook.label}",
        brief.hiring_outlook.reason,
        "",
        "## Insights",
        "",
        "| Dimension | Finding | Confidence | Postings |",
        "|---|---|---|---|",
    ]
    for insight in brief.insights:
        finding = insight.statement.replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {insight.dimension} | {finding} | **{insight.confidence}**: {insight.confidence_reason} | {insight.postings_count} |"
        )

    rec = brief.recommendations
    lines += ["", "## Recommendations", "", f"- **Job title:** {rec.job_title}"]
    if rec.salary_band:
        band = rec.salary_band
        lines.append(
            f"- **Salary band:** {_money(band.low, band.currency)} to {_money(band.high, band.currency)} per {band.period}. {rec.salary_note}"
        )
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
