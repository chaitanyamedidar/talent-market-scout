"""Nodes + router: write the brief, check it against the data, assemble it.

  write_brief  - the reasoning model writes the prose (summary, one statement
                 per insight, a job title, the outlook reason) around facts
                 computed in analysis/stats.py.
  run_checks   - plain code: every number in that prose must exist in the
                 facts. On failure the brief is redrafted once.
  finalise     - plain code: builds the MarketBrief. Numbers, posting counts,
                 confidence tags, the salary band, the skills list and the
                 outlook label are filled in here from the statistics, so the
                 model cannot alter them.
"""

from __future__ import annotations

import json
import logging
import re

from scout import llm
from scout.analysis import confidence
from scout.config import settings
from scout.prompts.texts import BRIEF_SYSTEM
from scout.render import brief_to_markdown
from scout.schemas import BriefProse, MarketBrief
from scout.state import ScoutState

log = logging.getLogger("scout.brief")

NUMBER = re.compile(r"(?<![A-Za-z0-9.])\d[\d,]*(?:\.\d+)?")
# Numbers that are wording, not findings: "top 5", "middle 50%", "25th percentile".
ALWAYS_ALLOWED = {float(n) for n in range(0, 11)} | {25.0, 50.0, 75.0, 100.0}
MAX_DRAFTS = 2


def plan_insights(stats: dict) -> list[dict]:
    """Decide which insights the brief has, with the facts and confidence for each."""
    demand, pay, skills = stats["demand"], stats["compensation"], stats["skills"]
    relevant = stats["counts"]["relevant"]
    insights: list[dict] = []

    def add(id_: str, dimension: str, postings: int, facts: dict, consistent: bool = True, mixed: str = ""):
        tag, reason = confidence.tag(postings, consistent, mixed)
        insights.append(
            {"id": id_, "dimension": dimension, "postings_count": postings, "facts": facts,
             "confidence": tag, "confidence_reason": reason}
        )

    add("demand_volume", "Demand & volume", relevant, {
        "relevant_postings_analysed": relevant,
        "postings_fetched": stats["counts"]["fetched"],
        "postings_the_largest_single_search_reported_as_available": demand["market_total_postings"],
        "distinct_employers": demand["distinct_employers"],
    })
    if not relevant:
        return insights

    if demand["postings_with_date"]:
        add("demand_recency", "Demand & volume", demand["postings_with_date"], {
            "posted_last_7_days_pct": demand["posted_last_7_days_pct"],
            "posted_last_14_days_pct": demand["posted_last_14_days_pct"],
            "median_age_days": demand["median_age_days"],
        })
    if demand["postings_with_employer"]:
        add("top_employers", "Demand & volume", demand["postings_with_employer"], {
            "top_employers": demand["top_employers"],
            "top_5_employers_share_pct": demand["top_5_employers_share_pct"],
        })

    stated = pay["postings_with_stated_pay"]
    if pay["enough_data_for_a_range"]:
        wide = (pay["spread_ratio"] or 0) > 0.8
        add("pay_range", "Compensation", stated, {
            "currency": pay["currency"], "period": "year", "median": pay["median"],
            "middle_50_pct_low": pay["middle_50_low"], "middle_50_pct_high": pay["middle_50_high"],
            "postings_with_stated_pay": stated,
        }, consistent=not wide, mixed="the pay range is wide")
    else:
        add("pay_range", "Compensation", stated, {
            "enough_data_for_a_range": False, "postings_with_stated_pay": stated,
            "minimum_needed": settings.min_salaries_for_range,
        })
    add("pay_disclosure", "Compensation", relevant, {
        "stated_pay_share_pct": pay["stated_pay_share_pct"],
        "postings_with_stated_pay": stated,
        "postings_with_only_a_source_estimate": pay["postings_with_estimated_pay_only"],
        "postings_without_pay": pay["postings_without_pay"],
    })

    add("top_skills", "Skills", skills["postings_with_skills"], {
        "top_skills": skills["top_skills"],
        "skills_specified_by_user_and_excluded_from_ranking": skills["specified_by_user"],
        "postings_with_any_skill_named": skills["postings_with_skills"],
    })
    return insights


def insight_headline(insight: dict) -> str:
    """The one figure a skimming reader should take from an insight. Built in code."""
    facts, id_ = insight["facts"], insight["id"]
    if id_ == "demand_volume":
        if not facts["relevant_postings_analysed"]:
            return "No relevant postings found"
        return f"{facts['relevant_postings_analysed']} relevant postings from {facts['distinct_employers']} employers"
    if id_ == "demand_recency":
        return f"{facts['posted_last_14_days_pct']}% posted in the last 14 days"
    if id_ == "top_employers":
        return f"Top 5 employers hold {facts['top_5_employers_share_pct']}% of postings"
    if id_ == "pay_range":
        if facts.get("enough_data_for_a_range") is False:
            return "Not enough pay data for a range"
        return f"Median pay {facts['median']:,.0f} {facts['currency']} a year"
    if id_ == "pay_disclosure":
        return f"{facts['stated_pay_share_pct']}% of postings state pay"
    if id_ == "top_skills":
        names = [s["skill"] for s in facts["top_skills"][:3]]
        return ("Most requested: " + ", ".join(names)) if names else "No skills named in the postings"
    return ""


def facts_payload(state: ScoutState) -> dict:
    stats = state["stats"]
    return {
        "role": state["request"]["role_title"],
        "location": state["plan"]["location"] or f"country {state['plan']['country_code']}",
        "interpretation": state.get("interpretation"),
        "evidence_is_thin": stats["counts"]["relevant"] < settings.medium_confidence_min,
        "insights": [
            {"id": i["id"], "dimension": i["dimension"], "headline_shown_before_it": insight_headline(i),
             "postings_behind_it": i["postings_count"], "facts": i["facts"]}
            for i in plan_insights(stats)
        ],
        "most_common_titles": stats["demand"]["most_common_titles"],
        "title_variants_searched": state["plan"]["title_variants"],
        "hiring_outlook": {
            "label": stats["outlook"]["label"],
            "what_the_label_means": stats["outlook"]["meaning"],
            "signals": stats["outlook"]["signals"],
        },
        "search_notes": state.get("assumptions") or [],
    }


def fallback_prose(payload: dict) -> dict:
    """Plain wording built in code, used only if the model cannot produce the brief."""
    first = payload["insights"][0]["facts"]
    return {
        "summary": (
            f"{first['relevant_postings_analysed']} relevant postings were analysed for "
            f"{payload['role']} in {payload['location']}. The figures below are computed from those postings."
        ),
        "insights": [],
        "recommended_job_title": "",
        "outlook_reason": "; ".join(payload["hiring_outlook"]["signals"]) or "Too little data to say more.",
    }


def empty_market_prose(payload: dict, state: ScoutState) -> dict:
    """Fixed wording for a run that found no relevant postings at all."""
    failed = [name for name, status in (state.get("source_status") or {}).items() if status.get("open")]
    cause = (
        f"The job source(s) {', '.join(sorted(failed))} became unavailable during the run, so this is more likely "
        "a data problem than a real absence of hiring."
        if failed
        else "This can mean the role is rarely advertised there, is advertised under a different title, "
        "or is not covered by the job sources used."
    )
    return {
        "summary": (
            f"No relevant postings were found for {payload['role']} in {payload['location']}, even after "
            f"broadening the search. {cause} No market figures can be given."
        ),
        "insights": [],
        "recommended_job_title": "",
        "outlook_reason": (
            "No competing postings were found, so there is no evidence of employer competition. "
            "This rests on an absence of data, not on evidence, so treat it as unconfirmed."
        ),
    }


def write_brief(state: ScoutState) -> dict:
    payload = facts_payload(state)
    user = f"Facts:\n{json.dumps(payload, indent=1)}"
    problems = (state.get("check_results") or {}).get("problems") or []
    if problems:
        user += (
            "\n\nYour previous draft was rejected because it contained numbers that are not in the facts: "
            f"{problems}. Rewrite it using only numbers that appear in the facts above."
        )
    update: dict = {"brief_attempts": state.get("brief_attempts", 0) + 1}
    if state["stats"]["counts"]["relevant"] == 0:
        # Nothing to describe, so the model is not asked to describe it.
        return {**update, "brief_prose": empty_market_prose(payload, state)}
    try:
        prose = llm.structured("reasoning", BriefProse, BRIEF_SYSTEM, user).model_dump()
    except llm.StructuredOutputError:
        prose = fallback_prose(payload)
        update["issues"] = ["The model could not write the brief text, so plain generated wording was used."]
    return {**update, "brief_prose": prose}


def numbers_in(text: str) -> set[float]:
    found = set()
    for match in NUMBER.findall(text or ""):
        try:
            found.add(float(match.replace(",", "").rstrip(".")))
        except ValueError:
            continue
    return found


def _third_party_names(payload: dict) -> list[str]:
    """Every employer name, job title and skill in the facts, longest first."""
    names: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("name", "title", "skill") and isinstance(value, str):
                    names.add(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk({k: v for k, v in payload.items() if k != "title_variants_searched"})
    return sorted((n for n in names if n.strip()), key=len, reverse=True)


def check_prose(prose: dict, payload: dict, extra_sources: list[str]) -> list[str]:
    """Return the numbers in the prose that do not appear anywhere in the facts.

    Employer names, job titles and skills are third-party text, so a number
    inside one of them ("pays 999,999") does not count as a fact. A name the
    prose repeats word for word is removed before its numbers are read, so an
    employer such as "Studio 71" is not reported.
    """
    names = _third_party_names(payload)
    facts = json.dumps(payload)
    for name in names:
        facts = facts.replace(json.dumps(name)[1:-1], " ")
    allowed = numbers_in(facts) | ALWAYS_ALLOWED
    for source in extra_sources:
        allowed |= numbers_in(source)
    text = " ".join(
        [prose.get("summary", ""), prose.get("outlook_reason", "")]
        + [i.get("statement", "") for i in prose.get("insights") or []]
    )
    for name in names:
        text = text.replace(name, " ")
    unknown = sorted(numbers_in(text) - allowed)
    return [f"{n:g}" for n in unknown]


def run_checks(state: ScoutState) -> dict:
    payload = facts_payload(state)
    problems = check_prose(
        state["brief_prose"], payload, [state.get("raw_request", ""), state.get("interpretation", "")]
    )
    stats = state["stats"]
    for insight in plan_insights(stats):  # by construction; guards against future edits
        if insight["postings_count"] > max(stats["counts"]["relevant"], 0):
            problems.append(f"insight {insight['id']} cites more postings than were analysed")
    return {"check_results": {"passed": not problems, "problems": problems}}


def route_after_checks(state: ScoutState) -> str:
    """Redraft once if the prose contains numbers that are not in the data."""
    if not state["check_results"]["passed"] and state.get("brief_attempts", 0) < MAX_DRAFTS:
        return "write_brief"
    return "finalise"


FALLBACK_STATEMENTS = {
    "demand_volume": "{relevant_postings_analysed} relevant postings were analysed, from {distinct_employers} employers.",
    "demand_recency": "{posted_last_14_days_pct}% of postings were published in the last 14 days; the median posting is {median_age_days} days old.",
    "top_employers": "The five most active employers account for {top_5_employers_share_pct}% of postings.",
    "pay_disclosure": "{stated_pay_share_pct}% of postings state pay.",
}


def _fallback_statement(insight: dict) -> str:
    facts = insight["facts"]
    if insight["id"] == "pay_range":
        if facts.get("enough_data_for_a_range") is False:
            return f"Only {facts['postings_with_stated_pay']} postings state pay, too few to give a reliable range."
        return (
            f"Median stated pay is {facts['median']:,} {facts['currency']} a year; the middle 50% is "
            f"{facts['middle_50_pct_low']:,} to {facts['middle_50_pct_high']:,}."
        )
    if insight["id"] == "top_skills":
        names = [s["skill"] for s in facts["top_skills"][:5]]
        return f"Most-requested skills: {', '.join(names)}." if names else "The postings did not name specific skills."
    return FALLBACK_STATEMENTS[insight["id"]].format(**facts)


def finalise(state: ScoutState) -> dict:
    stats, prose, plan = state["stats"], state["brief_prose"], state["plan"]
    pay, relevant = stats["compensation"], stats["counts"]["relevant"]
    written = {i["id"]: i["statement"].strip() for i in prose.get("insights") or [] if i.get("statement")}

    insights = [
        {
            "dimension": insight["dimension"],
            "headline": insight_headline(insight),
            "statement": written.get(insight["id"]) or _fallback_statement(insight),
            "confidence": insight["confidence"],
            "confidence_reason": insight["confidence_reason"],
            "postings_count": insight["postings_count"],
        }
        for insight in plan_insights(stats)
    ]

    known_titles = {t["title"].lower(): t["title"] for t in stats["demand"]["most_common_titles"]}
    known_titles.update({t.lower(): t for t in plan["title_variants"]})
    job_title = known_titles.get((prose.get("recommended_job_title") or "").strip().lower()) or plan["title_variants"][0]

    if pay["enough_data_for_a_range"]:
        band = {"low": pay["middle_50_low"], "high": pay["middle_50_high"], "currency": pay["currency"], "period": "year"}
        salary_note = f"The middle 50% of {pay['postings_with_stated_pay']} postings that state pay."
    else:
        band = None
        salary_note = (
            f"Not enough data: the number of relevant postings that state pay is {pay['postings_with_stated_pay']} "
            f"(at least {settings.min_salaries_for_range} are needed for a range)."
        )

    reason = (prose.get("outlook_reason") or "").strip() or "; ".join(stats["outlook"]["signals"])
    if 0 < relevant < settings.medium_confidence_min:
        reason = f"Based on only {relevant} relevant postings, so directional only: {reason}"

    issues = list(state.get("issues") or [])
    checks = state.get("check_results") or {}
    if not checks.get("passed", True):
        issues.append(
            "The brief text mentions figures that could not be matched to the data: "
            + ", ".join(checks.get("problems") or [])
        )
    for source, status in (state.get("source_status") or {}).items():
        if status.get("open"):
            issues.append(f"{source} became unavailable during the run: {status.get('reason')}")

    brief = MarketBrief.model_validate(
        {
            "summary": prose.get("summary", "").strip(),
            "insights": insights,
            "recommendations": {
                "job_title": job_title,
                "salary_band": band,
                "salary_note": salary_note,
                "top_skills": [s["skill"] for s in stats["skills"]["top_skills"][:5]],
            },
            "hiring_outlook": {"label": stats["outlook"]["label"], "reason": reason},
            "run_notes": {
                "interpretation": state.get("interpretation", ""),
                "questions_asked": [
                    {"question": q["question"], "answer": q["answer"]} for q in state.get("qa_log") or []
                ],
                "postings_fetched": stats["counts"]["fetched"],
                "postings_relevant": relevant,
                "postings_analysed": stats["counts"]["analysed"],
                "sources": state.get("source_report") or {},
                "search_retries_used": state.get("fetch_attempts", 0),
                "assumptions": list(state.get("assumptions") or []),
                "issues": issues,
            },
        }
    )
    return {"brief": brief.model_dump(), "brief_markdown": brief_to_markdown(brief, state["request"], plan)}
