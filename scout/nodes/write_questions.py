"""Node: word one question per gap (reasoning model), then check it in code.

The model writes; code guarantees. Any question that breaks the rules is
replaced by a fixed, hand-written one for that slot, so the user always sees a
well-formed question even when the model misbehaves.
"""

from __future__ import annotations

import json
import logging

from scout import llm
from scout.prompts.texts import FALLBACK_QUESTIONS, WRITE_QUESTIONS_SYSTEM
from scout.schemas import ANY_VALUE, ClarifyingQuestion, QuestionSet
from scout.state import ScoutState

log = logging.getLogger("scout.questions")

ANY_OPTION = {"label": "Any / not sure", "value": ANY_VALUE}
NO_RECOMMENDATION = {"role_family", "location_scope"}  # never steer on blocking gaps
MULTI_CAP = {"must_have_skills": 3, "specialisation": 2}
MAX_TEXT_CHARS = 160


def clean_question(question: dict, gaps: list[str]) -> dict | None:
    """Return a rule-abiding copy of ``question``, or None if it is unusable."""
    slot = question.get("slot")
    text = (question.get("text") or "").strip()
    if slot not in gaps or not text or len(text) > MAX_TEXT_CHARS:
        return None

    answer_type = question.get("answer_type")
    # A dependent question cannot offer options before its parent is answered.
    if slot == "specialisation" and "role_family" in gaps:
        answer_type = "text"

    options: list[dict] = []
    if answer_type in ("single", "multi"):
        seen: set[str] = set()
        for option in question.get("options") or []:
            label = (option.get("label") or "").strip()
            value = (option.get("value") or "").strip()
            if not label or not value or value.lower() == ANY_VALUE:
                continue
            if label.lower() in seen:
                continue
            seen.add(label.lower())
            options.append({"label": label, "value": value})
        if not 2 <= len(options) <= 5:
            return None
        options.append(dict(ANY_OPTION))

    recommended = question.get("recommended")
    if slot in NO_RECOMMENDATION or recommended not in {o["value"] for o in options}:
        recommended = None

    cleaned = {
        "slot": slot,
        "text": text,
        "answer_type": answer_type,
        "max_select": MULTI_CAP.get(slot, 2) if answer_type == "multi" else 1,
        "options": options,
        "recommended": recommended,
        "reason": (question.get("reason") or "").strip(),
    }
    return ClarifyingQuestion.model_validate(cleaned).model_dump()


def fallback_question(slot: str) -> dict:
    question = json.loads(json.dumps(FALLBACK_QUESTIONS[slot]))  # deep copy
    if question["answer_type"] in ("single", "multi"):
        question["options"].append(dict(ANY_OPTION))
    return question


def finalise_questions(drafted: list[dict], gaps: list[str]) -> list[dict]:
    """Exactly one valid question per gap, in gap order."""
    by_slot: dict[str, dict] = {}
    for question in drafted:
        try:
            cleaned = clean_question(question, gaps)
        except Exception:  # schema validation failed
            cleaned = None
        if cleaned and cleaned["slot"] not in by_slot:
            by_slot[cleaned["slot"]] = cleaned
    final = []
    for slot in gaps:
        if slot not in by_slot:
            log.warning("using the fixed fallback question for slot %s", slot)
        final.append(by_slot.get(slot) or fallback_question(slot))
    return final


def _sample_summary(state: ScoutState) -> str:
    sample = state.get("probe_sample") or []
    if not sample:
        return "No market sample is available."
    titles = [p.get("title", "") for p in sample[:50]]
    return (
        f"Market sample: about {state.get('probe_count')} postings in total. "
        f"Titles from a sample of {len(titles)}:\n- " + "\n- ".join(titles)
    )


def write_questions(state: ScoutState) -> dict:
    gaps = state["gaps"]
    user = (
        f"Hiring request as typed: {state['raw_request']!r}\n"
        f"What we extracted: {json.dumps(state['request'])}\n"
        f"Slots to ask about, in order: {gaps}\n"
        f"{_sample_summary(state)}"
    )
    try:
        drafted = [
            q.model_dump()
            for q in llm.structured("reasoning", QuestionSet, WRITE_QUESTIONS_SYSTEM, user).questions
        ]
    except llm.StructuredOutputError:
        drafted = []
    return {"questions": finalise_questions(drafted, gaps)}
