"""All settings in one place. Values come from the environment (.env)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()


@dataclass
class Settings:
    # Model tiers: "reasoning" for judgement, "fast" for bulk or minimal tasks.
    reasoning_model: str = os.getenv("SCOUT_REASONING_MODEL", "claude-sonnet-5-5")
    fast_model: str = os.getenv("SCOUT_FAST_MODEL", "claude-haiku-5-5")
    # How hard each tier thinks (low / medium / high). Lower is faster and cheaper.
    reasoning_effort: str = os.getenv("SCOUT_REASONING_EFFORT", "medium")
    fast_effort: str = os.getenv("SCOUT_FAST_EFFORT", "low")
    # Which tier drives the search tool loop ("reasoning" or "fast").
    fetch_tier: str = os.getenv("SCOUT_FETCH_TIER", "reasoning")

    adzuna_app_id: str = os.getenv("ADZUNA_APP_ID", "")
    adzuna_app_key: str = os.getenv("ADZUNA_APP_KEY", "")

    # Jooble issues one key per country site. JOOBLE_API_KEY is the jooble.org
    # key (United States); JOOBLE_API_KEY_<CC> adds another country, e.g.
    # JOOBLE_API_KEY_IN for in.jooble.org.
    jooble_keys: dict = field(default_factory=lambda: {
        **({"us": os.environ["JOOBLE_API_KEY"]} if os.getenv("JOOBLE_API_KEY") else {}),
        **{k[len("JOOBLE_API_KEY_"):].lower(): v for k, v in os.environ.items()
           if k.startswith("JOOBLE_API_KEY_") and v},
    })

    jobdatalake_api_key: str = os.getenv("JOBDATALAKE_API_KEY", "")

    # Remember each screening verdict on disk, so the same posting judged
    # against the same criteria gets the same answer on every run.
    verdict_cache: bool = os.getenv("SCOUT_VERDICT_CACHE", "1") != "0"

    db_path: str = os.getenv("SCOUT_DB_PATH", "scout_checkpoints.sqlite")
    http_cache: bool = os.getenv("SCOUT_HTTP_CACHE", "0") == "1"

    # Guardrail: a request longer than this is cut before it reaches a model.
    max_request_chars: int = 1000

    # Clarification: one pause, never more than this many questions.
    max_questions: int = 3
    # Market size bands (total postings reported by the probe).
    huge_market: int = 500
    tiny_market: int = 60

    # Search.
    target_postings: int = 100
    min_relevant: int = 30
    default_max_days_old: int = 30
    fetch_tool_budget: int = 8  # tool calls allowed per fetch attempt
    max_fetch_retries: int = 2
    source_failures_to_trip: int = 2  # circuit breaker threshold per run

    relaxed_max_days_old: int = 90
    max_analysed: int = 400  # cap on postings analysed; best matches are kept
    screen_batch_size: int = 20  # 20 screens ~4 s faster than 40 with the same verdicts (measured)
    extract_batch_size: int = 20

    # Confidence tags: number of postings behind an insight.
    high_confidence_min: int = 50
    medium_confidence_min: int = 15
    min_salaries_for_range: int = 5  # fewer stated salaries than this = "insufficient data"

    # HTTP.
    http_timeout_s: float = 10.0
    http_max_tries: int = 3


settings = Settings()
