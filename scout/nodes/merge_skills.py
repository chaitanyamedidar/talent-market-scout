"""Node: map spelling variants of a skill to one name (fast model, one call).

A built-in table handles the common cases without a model. The model is then
asked only about the remaining distinct spellings. If it fails, the built-in
table alone is used.
"""

from __future__ import annotations

import json
import logging

from scout import llm
from scout.analysis.skills import BUILT_IN_ALIASES, normalise, unique_variants
from scout.prompts.texts import MERGE_SKILLS_SYSTEM
from scout.schemas import SkillMap
from scout.state import ScoutState

log = logging.getLogger("scout.skills")
MAX_VARIANTS = 200  # most-mentioned first; rare spellings beyond this are left as they are


def merge_skills(state: ScoutState) -> dict:
    counts = unique_variants(state.get("extractions") or [])
    variants = [v for v, _ in counts.most_common(MAX_VARIANTS) if v not in BUILT_IN_ALIASES]
    if len(variants) < 2:
        return {"skill_aliases": {}}
    try:
        result = llm.structured(
            "fast", SkillMap, MERGE_SKILLS_SYSTEM, f"Skill names:\n{json.dumps(variants)}"
        )
    except llm.StructuredOutputError:
        return {
            "skill_aliases": {},
            "issues": ["Skill spelling variants were merged with the built-in table only."],
        }

    known = set(variants)
    aliases: dict[str, str] = {}
    for group in result.groups:
        members = [normalise(v) for v in group.variants if normalise(v) in known]
        if len(members) >= 2 and group.canonical.strip():
            for member in members:
                aliases.setdefault(member, group.canonical.strip())
    return {"skill_aliases": aliases}
