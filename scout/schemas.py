"""Pydantic contracts: every structured thing the agent reads or writes.

The model only ever fills these schemas; it never returns free text that we
parse. Graph state stores them as plain dicts (``model_dump()``) so that
checkpoints stay simple JSON.
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

# The seven things worth asking about, in priority order. Each one controls a
# specific lever in retrieval or screening (see nodes/detect_gaps.py).
Slot = Literal[
    "role_family",
    "location_scope",
    "specialisation",
    "seniority",
    "must_have_skills",
    "employment_type",
    "domain",
    "work_mode",  # a criterion when the user states it; never asked about
]

SLOT_PRIORITY: list[str] = [
    "role_family",
    "location_scope",
    "specialisation",
    "seniority",
    "must_have_skills",
    "employment_type",
    "domain",
]

# Hard criteria drop a posting that fails them; soft ones only move its score.
SLOT_STRENGTH: dict[str, str] = {
    "role_family": "hard",
    "location_scope": "hard",
    "specialisation": "soft",
    "seniority": "soft",
    "must_have_skills": "soft",
    "employment_type": "hard",
    "domain": "soft",
    "work_mode": "soft",
}

MAX_TITLE_CHARS, MAX_NAME_CHARS, MAX_SKILL_CHARS = 120, 60, 40  # third-party labels

ANY_VALUE = "any"  # the machine value of the "Any / not sure" option


class HiringRequest(BaseModel):
    """The request contract. The model extracts; code decides what is missing."""

    role_title: str = Field(description="The job title as the user stated it.")
    role_family: Optional[str] = Field(
        default=None,
        description=(
            "The discipline the title belongs to, e.g. 'software engineering', "
            "'data analysis', 'civil engineering'. Null when the title could "
            "belong to several disciplines (e.g. just 'Engineer')."
        ),
    )
    is_umbrella_title: bool = Field(
        description=(
            "True when postings under this title differ materially in skills "
            "and pay by sub-type (e.g. 'Software Engineer' spans backend, "
            "frontend, data). False for specific titles (e.g. 'Data Analyst')."
        )
    )
    location: Optional[str] = Field(
        default=None, description="The location as stated, or null if none given."
    )
    country_code: Optional[str] = Field(
        default=None,
        description="Lowercase ISO 3166-1 alpha-2 code of the location's country, or null if unknown.",
    )
    location_is_ambiguous: bool = Field(
        description=(
            "True when the location is a large region where hiring usually "
            "targets one city (e.g. 'Texas'), or a name matching several places."
        )
    )
    specialisation: Optional[str] = Field(
        default=None, description="Sub-area if stated, e.g. 'backend'."
    )
    seniority: Optional[str] = Field(
        default=None, description="Level or years of experience if stated."
    )
    must_have_skills: list[str] = Field(
        default_factory=list, description="Skills the user explicitly requires."
    )
    employment_type: Optional[Literal["permanent", "contract"]] = None
    work_mode: Optional[Literal["remote", "hybrid", "on-site"]] = None
    domain: Optional[str] = Field(default=None, description="Industry if stated.")
    currency: Optional[str] = Field(
        default=None, description="ISO 4217 currency code if the user asked for one."
    )


class QuestionOption(BaseModel):
    label: str = Field(description="What the user sees.")
    value: str = Field(description="The value written into the search criteria.")


class ClarifyingQuestion(BaseModel):
    slot: Slot
    text: str = Field(description="The question, about 15 words at most.")
    answer_type: Literal["single", "multi", "text"]
    max_select: int = Field(default=1, description="Selection cap for 'multi' questions.")
    options: list[QuestionOption] = Field(default_factory=list)
    recommended: Optional[str] = Field(
        default=None, description="Value of a suggested option; refining questions only."
    )
    reason: str = Field(description="One line on what the answer changes.")


class QuestionSet(BaseModel):
    questions: list[ClarifyingQuestion]


class Criterion(BaseModel):
    """One search criterion, with where it came from (for the run notes)."""

    slot: Slot
    values: list[str]
    strength: Literal["hard", "soft"]
    origin: Literal["stated", "answered", "assumed"]


class ResolvedLocation(BaseModel):
    location: str = Field(description="A searchable place name, e.g. 'Austin, Texas'.")
    country_code: Optional[str] = Field(
        default=None, description="Lowercase ISO 3166-1 alpha-2 code, or null if unknown."
    )


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(
        description="3 to 6 job titles employers use for this role, most common first."
    )
    keywords: list[str] = Field(
        default_factory=list,
        description="Up to 3 short search keywords distilled from the specialisation and must-have skills.",
    )
    location: str = Field(description="The place name to search in.")
    country_code: str = Field(description="Lowercase ISO 3166-1 alpha-2 code.")
    max_days_old: int = Field(description="Only postings newer than this many days.")
    target_postings: int = Field(description="How many postings to aim for.")
    min_relevant: int = Field(description="Fewer relevant postings than this triggers a broader search.")
    sources: list[str] = Field(description="Job sources to use, best first.")


class Posting(BaseModel):
    """One job posting, normalised to the same shape whatever the source."""

    key: str = Field(description="Dedupe key: normalised title + company + city.")
    source: str
    source_id: str
    title: str
    company: Optional[str] = None
    city: Optional[str] = None
    region: Optional[str] = None
    country_code: Optional[str] = None
    description: str = ""
    posted_at: Optional[str] = None  # ISO 8601
    url: Optional[str] = None
    salary_min: Optional[float] = None
    salary_max: Optional[float] = None
    salary_currency: Optional[str] = None
    salary_period: Optional[Literal["year", "month", "day", "hour"]] = None
    salary_is_predicted: bool = False
    employment_type: Optional[str] = None
    skills: list[str] = Field(
        default_factory=list, description="Required skills as structured by the source, if it provides them."
    )

    # Guardrail: these three are shown to models and to the reader as short
    # labels. A source could return a paragraph in any of them (by accident, or
    # as an attempt to steer a model), so they are cut to label length here,
    # once, for every source.
    @field_validator("title", "company", mode="before")
    @classmethod
    def _label(cls, value, info):
        if not isinstance(value, str):
            return value
        return " ".join(value.split())[: MAX_TITLE_CHARS if info.field_name == "title" else MAX_NAME_CHARS]

    @field_validator("skills", mode="before")
    @classmethod
    def _skill_labels(cls, value):
        if not isinstance(value, list):
            return value
        return [" ".join(str(s).split())[:MAX_SKILL_CHARS] for s in value if str(s).strip()]


# --- Screening and extraction (fast model, in batches) -----------------------

MatchVerdict = Literal["match", "mismatch", "unknown"]


class ScreenVerdict(BaseModel):
    id: int = Field(description="The posting's number in the batch.")
    role_match: bool = Field(description="True if this posting is for the role being hired.")
    specialisation: MatchVerdict = "unknown"
    seniority: MatchVerdict = "unknown"
    skills: MatchVerdict = "unknown"
    domain: MatchVerdict = "unknown"
    work_mode: MatchVerdict = "unknown"


class ScreenBatch(BaseModel):
    verdicts: list[ScreenVerdict]


class PostingExtraction(BaseModel):
    id: int = Field(description="The posting's number in the batch.")
    skills: list[str] = Field(
        default_factory=list,
        description="Skills, tools and technologies the posting asks for. Short names, no sentences.",
    )
    seniority: Literal["entry", "mid", "senior", "lead", "unknown"] = "unknown"
    work_mode: Literal["remote", "hybrid", "on-site", "unknown"] = "unknown"


class ExtractionBatch(BaseModel):
    items: list[PostingExtraction]


class SkillGroup(BaseModel):
    canonical: str = Field(description="The standard name for the skill.")
    variants: list[str] = Field(description="Every spelling from the input that means this skill.")


class SkillMap(BaseModel):
    groups: list[SkillGroup]


# --- The brief ----------------------------------------------------------------

Confidence = Literal["High", "Medium", "Low"]
OutlookLabel = Literal["Favourable", "Competitive", "Hard to fill"]


class InsightText(BaseModel):
    id: str = Field(description="The insight id given in the facts.")
    statement: str = Field(description="One or two sentences stating the finding.")


class BriefProse(BaseModel):
    """What the model writes. Numbers, tags and the outlook label are added by code."""

    summary: str = Field(description="2 to 3 sentences on the market for this role and location.")
    insights: list[InsightText]
    recommended_job_title: str = Field(description="One job title to advertise, chosen from the titles given.")
    outlook_reason: str = Field(description="One line explaining the hiring outlook label.")


class Insight(BaseModel):
    dimension: Literal["Demand & volume", "Compensation", "Skills"]
    headline: str = Field(default="", description="The key figure in a few words, built in code, for skimming.")
    statement: str
    confidence: Confidence
    confidence_reason: str
    postings_count: int = Field(description="Number of postings behind this insight.")


class SalaryBand(BaseModel):
    low: float
    high: float
    currency: str
    period: str = "year"


class Recommendations(BaseModel):
    job_title: str
    salary_band: Optional[SalaryBand] = None
    salary_note: str
    top_skills: list[str]


class HiringOutlook(BaseModel):
    label: OutlookLabel
    reason: str


class QuestionAnswer(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    interpretation: str
    questions_asked: list[QuestionAnswer]
    postings_fetched: int
    postings_relevant: int
    postings_analysed: int
    sources: dict[str, dict]
    search_retries_used: int
    assumptions: list[str]
    issues: list[str]


class MarketBrief(BaseModel):
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
