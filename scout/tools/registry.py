"""The jobs tools the model can call, and which source each belongs to.

Adding a source means adding one adapter module and one entry in SOURCES;
no node changes. A source is offered only where it is configured (has keys)
and covers the country being searched.
"""

from __future__ import annotations

from scout.config import settings
from scout.tools.adzuna import ADZUNA_COUNTRIES, search_adzuna
from scout.tools.jobdatalake import search_jobdatalake
from scout.tools.jooble import search_jooble

# name -> (tool, is it configured?, countries it covers right now; None = any country)
SOURCES = {
    "adzuna": (
        search_adzuna,
        lambda: bool(settings.adzuna_app_id and settings.adzuna_app_key),
        lambda: set(ADZUNA_COUNTRIES),
    ),
    "jobdatalake": (
        search_jobdatalake,
        lambda: bool(settings.jobdatalake_api_key),
        lambda: None,  # no fixed country list
    ),
    "jooble": (
        search_jooble,
        lambda: bool(settings.jooble_keys),
        lambda: set(settings.jooble_keys),
    ),
}
TOOL_SOURCE = {tool.name: source for source, (tool, _, _) in SOURCES.items()}
TOOLS = {tool.name: tool for tool, _, _ in SOURCES.values()}


def available_sources(country_code: str) -> list[str]:
    """Configured sources that cover this country, in preference order."""
    return [
        source
        for source, (_, configured, countries) in SOURCES.items()
        if configured() and (countries() is None or country_code in countries())
    ]


def tools_for(sources: list[str]) -> list:
    """The tools to bind for one run: only sources the plan can actually use."""
    return [SOURCES[source][0] for source in sources if source in SOURCES]
