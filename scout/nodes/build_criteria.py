"""Node + router: turn the request and any answers into search criteria.

Runs on both paths (with or without the pause), so there is one place where
"what are we searching for" is decided. It never asks a follow-up: a vague or
missing answer becomes "no filter" or the most common reading, and is recorded
in ``assumptions`` for the run notes.

Clicked options carry machine values and need no interpretation. Only a typed
location is sent to the fast model, to resolve it to a place and a country.
"""

from __future__ import annotations

from typing import Optional

from scout import llm
from scout.prompts.texts import RESOLVE_LOCATION_SYSTEM
from scout.schemas import ANY_VALUE, SLOT_STRENGTH, Criterion, ResolvedLocation
from scout.state import ScoutState

VAGUE_ANSWERS = {
    "", "any", "anything", "all", "not sure", "unsure", "no idea", "idk",
    "don't know", "dont know", "no preference", "whatever", "n/a", "na", "none",
    "the usual", "the usual kind", "doesn't matter", "doesnt matter",
}

SLOT_NAMES = {
    "role_family": "discipline",
    "location_scope": "location",
    "specialisation": "specialisation",
    "seniority": "experience level",
    "must_have_skills": "must-have skills",
    "employment_type": "employment type",
    "domain": "industry",
    "work_mode": "work mode",
}


def _criterion(slot: str, values: list[str], origin: str) -> dict:
    return Criterion(
        slot=slot, values=values, strength=SLOT_STRENGTH[slot], origin=origin
    ).model_dump()


def _is_vague(answer: dict) -> bool:
    selected = [v for v in (answer.get("selected") or []) if v]
    text = (answer.get("text") or "").strip().lower().rstrip(".!")
    if ANY_VALUE in [v.lower() for v in selected]:
        return True
    return not selected and text in VAGUE_ANSWERS


def _resolve_location(text: str) -> Optional[ResolvedLocation]:
    try:
        return llm.structured(
            "fast", ResolvedLocation, RESOLVE_LOCATION_SYSTEM, f"Location: {text!r}"
        )
    except llm.StructuredOutputError:
        return None


def stated_criteria(request: dict) -> dict[str, dict]:
    """Criteria the user gave in the request itself."""
    criteria: dict[str, dict] = {}
    if request.get("role_family"):
        criteria["role_family"] = _criterion("role_family", [request["role_family"]], "stated")
    if (
        request.get("location")
        and request.get("country_code")
        and not request.get("location_is_ambiguous")
    ):
        criteria["location_scope"] = _criterion("location_scope", [request["location"]], "stated")
    for slot in ("specialisation", "seniority", "employment_type", "domain", "work_mode"):
        if request.get(slot):
            criteria[slot] = _criterion(slot, [request[slot]], "stated")
    if request.get("must_have_skills"):
        criteria["must_have_skills"] = _criterion(
            "must_have_skills", list(request["must_have_skills"])[:3], "stated"
        )
    return criteria


def interpretation_line(request: dict, criteria: dict[str, dict]) -> str:
    """One plain sentence stating what the agent understood. Built in code."""

    def first(slot: str) -> str:
        values = (criteria.get(slot) or {}).get("values") or []
        return ", ".join(values)

    specialisation = first("specialisation").replace(", ", " / ")
    role = " ".join(
        part for part in (first("seniority"), specialisation, request["role_title"]) if part
    )
    family = first("role_family")
    if family and family.lower() not in role.lower():
        role += f" ({family})"
    line = f"Searching for: {role} roles"
    if first("must_have_skills"):
        line += f" requiring {first('must_have_skills')}"
    line += f" in {request.get('location') or 'an unknown location'}"
    extras = [e for e in (first("employment_type"), first("work_mode"), first("domain")) if e]
    if extras:
        line += f" ({'; '.join(extras)})"
    return line + "."


def build_criteria(state: ScoutState) -> dict:
    request = dict(state["request"])
    criteria = stated_criteria(request)
    assumptions: list[str] = []
    answers = state.get("answers") or {}

    for question in state.get("questions") or []:
        slot = question["slot"]
        answer = answers.get(slot) or {}
        selected = [v for v in (answer.get("selected") or []) if v]
        text = (answer.get("text") or "").strip()
        name = SLOT_NAMES[slot]

        if _is_vague(answer):
            if slot == "role_family":
                criteria[slot] = _criterion(slot, [request["role_title"]], "assumed")
                assumptions.append(
                    f"No discipline was given, so '{request['role_title']}' was searched as written."
                )
            elif slot == "location_scope" and request.get("location") and request.get("country_code"):
                criteria[slot] = _criterion(slot, [request["location"]], "assumed")
                assumptions.append(
                    f"No specific area was chosen, so all of {request['location']} was searched."
                )
            else:
                assumptions.append(f"No {name} was specified, so postings were not filtered on it.")
            continue

        if slot == "location_scope":
            chosen = selected[0] if selected else text
            resolved = None
            if text or not request.get("country_code"):
                resolved = _resolve_location(chosen)
            request["location"] = resolved.location if resolved else chosen
            if resolved and resolved.country_code:
                request["country_code"] = resolved.country_code.lower()
            request["location_is_ambiguous"] = False
            criteria[slot] = _criterion(slot, [request["location"]], "answered")
        elif slot == "must_have_skills":
            values = selected + [s.strip() for s in text.split(",") if s.strip()]
            criteria[slot] = _criterion(slot, values[:3], "answered")
        else:
            typed = [t.strip() for t in text.split(",") if t.strip()] if slot == "specialisation" else ([text] if text else [])
            values = selected + typed
            limit = max(question.get("max_select") or 1, 2 if slot == "specialisation" else 1)
            criteria[slot] = _criterion(slot, values[:limit], "answered")
            if slot == "role_family":
                request["role_family"] = values[0]

    # Last resort for a location we still cannot place in a country.
    if request.get("location") and not request.get("country_code"):
        resolved = _resolve_location(request["location"])
        if resolved and resolved.country_code:
            request["country_code"] = resolved.country_code.lower()
            request["location"] = resolved.location
            criteria["location_scope"] = _criterion(
                "location_scope", [request["location"]], "assumed"
            )
            assumptions.append(f"The location was read as {request['location']}.")

    if "work_mode" in criteria:
        assumptions.append(
            f"Work mode ({criteria['work_mode']['values'][0]}): postings that clearly state a different "
            "arrangement were left out. Most postings do not say, and those were kept."
        )

    fatal = None
    if not request.get("location") or not request.get("country_code"):
        fatal = (
            "No searchable location could be determined from the request, "
            "so no postings were fetched."
        )

    return {
        "request": request,
        "criteria": criteria,
        "assumptions": assumptions,
        "interpretation": interpretation_line(request, criteria),
        "fatal": fatal,
    }


def route_after_criteria(state: ScoutState) -> str:
    """Stop cleanly when there is nothing we can search for."""
    return "stop" if state.get("fatal") else "plan"
