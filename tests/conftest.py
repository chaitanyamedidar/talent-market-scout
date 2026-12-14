"""Fakes for the model and the jobs API, so the whole graph can be tested offline."""

from __future__ import annotations

import json

import pytest
from langchain_core.messages import AIMessage

from scout import llm
from scout.config import settings
from scout.schemas import (
    BriefProse, ExtractionBatch, HiringRequest, QuestionSet, ResolvedLocation,
    ScreenBatch, SearchPlan, SkillMap,
)
from scout.tools import adzuna

CLEAR = HiringRequest(
    role_title="Data Analyst", role_family="data analysis", is_umbrella_title=False,
    location="Bangalore", country_code="in", location_is_ambiguous=False,
)
AMBIGUOUS = HiringRequest(
    role_title="Engineer", role_family=None, is_umbrella_title=True,
    location="Texas", country_code="us", location_is_ambiguous=True,
)
QUESTIONS = QuestionSet.model_validate({"questions": [
    {"slot": "role_family", "text": "Which engineering discipline?", "answer_type": "single",
     "options": [{"label": "Software", "value": "software engineering"},
                 {"label": "Civil", "value": "civil engineering"}],
     "recommended": "software engineering", "reason": "Different jobs entirely."},
    {"slot": "location_scope", "text": "All of Texas or one metro?", "answer_type": "single",
     "options": [{"label": "Statewide", "value": "Texas"}, {"label": "Austin", "value": "Austin, Texas"}],
     "reason": "Pay varies by city."},
    {"slot": "specialisation", "text": "Any specialisation?", "answer_type": "multi",
     "options": [{"label": "Backend", "value": "backend"}, {"label": "Frontend", "value": "frontend"}],
     "reason": "Skills differ."},
]})


def raw_posting(i: int, title: str = "Data Analyst") -> dict:
    return {
        "id": i, "title": title, "company": {"display_name": f"Company {i % 12} Pvt Ltd"},
        "location": {"display_name": "Bangalore", "area": ["India", "Karnataka", f"Area {i}"]},
        "description": "SQL and Excel required.", "created": "2026-12-01T00:00:00Z",
        "redirect_url": f"https://example.test/{i}", "salary_min": 800000 + i * 1000,
        "salary_max": 1200000 + i * 1000, "salary_is_predicted": "0",
    }


def page_of(url: str) -> int:
    return int(url.rsplit("/", 1)[1])


class FakeToolModel:
    """Asks for one search per turn, ``calls`` times per fetch attempt, then stops."""

    def __init__(self, calls: int):
        self.calls = calls
        self.turns = 0
        self.page = 0
        self.attempts = 0

    def invoke(self, messages):
        if len(messages) == 2:  # system + briefing: a new fetch attempt
            self.turns = 0
            self.attempts += 1
        self.turns += 1
        if self.turns > self.calls:
            return AIMessage(content="Collected what was available.")
        self.page += 1
        return AIMessage(content="", tool_calls=[{
            "name": "search_adzuna", "id": f"call_{self.page}",
            "args": {"title": "Data Analyst", "location": "Bangalore", "country_code": "in", "page": self.page},
        }])


def _listing(user: str) -> list[dict]:
    return json.loads(user.split("Postings:\n", 1)[1])


@pytest.fixture
def fakes(monkeypatch):
    """Install fakes; returns a dict the test can tweak before running."""
    monkeypatch.setattr(settings, "adzuna_app_id", "id")
    monkeypatch.setattr(settings, "adzuna_app_key", "key")
    monkeypatch.setattr(settings, "jooble_keys", {})          # optional sources are off unless a test turns them on
    monkeypatch.setattr(settings, "jobdatalake_api_key", "")
    monkeypatch.setattr(settings, "verdict_cache", False)
    monkeypatch.setattr(settings, "min_relevant", 5)
    box = {
        "request": CLEAR,
        "questions": QUESTIONS,
        "tool_model": FakeToolModel(calls=2),
        # 4 postings a page, overlapping the next page by one, to exercise dedupe
        "http": lambda source, url, params: {
            "count": 120,
            "results": [raw_posting(i) for i in range(page_of(url) * 3 - 3, page_of(url) * 3 + 1)],
        },
        "is_relevant": lambda title: True,
        "skills": lambda title: ["SQL", "ms excel", "Postgres"],
        "prose": lambda facts: BriefProse(
            summary="Hiring is active.",
            insights=[{"id": i["id"], "statement": f"Finding for {i['id']}."} for i in facts["insights"]],
            recommended_job_title="Data Analyst",
            outlook_reason="Many employers are hiring.",
        ),
        "fail": set(),  # schema names that should raise StructuredOutputError
        "calls": [],
    }

    def fake_structured(tier, schema, system, user):
        box["calls"].append((tier, schema.__name__))
        if schema.__name__ in box["fail"]:
            raise llm.StructuredOutputError(f"fake failure for {schema.__name__}")
        if schema is HiringRequest:
            return box["request"].model_copy(deep=True)
        if schema is QuestionSet:
            return box["questions"].model_copy(deep=True)
        if schema is ResolvedLocation:
            return ResolvedLocation(location="Dallas, Texas", country_code="us")
        if schema is SearchPlan:
            return SearchPlan(title_variants=["Data Analyst", "Business Analyst"], keywords=["sql"],
                              location="x", country_code="xx", max_days_old=1, target_postings=1,
                              min_relevant=1, sources=["made-up"])
        if schema is ScreenBatch:
            return ScreenBatch(verdicts=[
                {"id": p["id"], "role_match": box["is_relevant"](p["title"])} for p in _listing(user)])
        if schema is ExtractionBatch:
            return ExtractionBatch(items=[
                {"id": p["id"], "skills": box["skills"](p["title"]), "seniority": "mid"} for p in _listing(user)])
        if schema is SkillMap:
            return SkillMap(groups=[])
        if schema is BriefProse:
            return box["prose"](json.loads(user.split("Facts:\n", 1)[1].split("\n\nYour previous draft", 1)[0]))
        raise AssertionError(f"unexpected schema {schema}")

    monkeypatch.setattr(llm, "structured", fake_structured)
    monkeypatch.setattr(llm, "tool_model", lambda tools: box["tool_model"])
    monkeypatch.setattr(adzuna, "get_json", lambda source, url, params: box["http"](source, url, params))
    return box
