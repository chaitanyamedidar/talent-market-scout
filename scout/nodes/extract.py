"""Node: pull skills, seniority and work mode out of one batch of postings.

One task per batch is started by ``Send`` (see route_after_screen), so the
batches run in parallel and their results are merged by the ``extractions``
reducer. A batch that fails does not stop the run: it is reported in
``issues`` and its postings still count for demand and pay.
"""

from __future__ import annotations

import json

from scout import llm
from scout.prompts.texts import EXTRACT_SYSTEM
from scout.schemas import ExtractionBatch, MAX_SKILL_CHARS


def extract_batch(payload: dict) -> dict:
    batch: list[dict] = payload["batch"]
    listing = [
        {"id": i, "title": p["title"], "text": (p.get("description") or "")[:1500]}
        for i, p in enumerate(batch)
    ]
    try:
        result = llm.structured("fast", ExtractionBatch, EXTRACT_SYSTEM, f"Postings:\n{json.dumps(listing)}")
        items = {item.id: item for item in result.items if 0 <= item.id < len(batch)}
        issues = []
    except llm.StructuredOutputError:
        items = {}
        issues = [f"Skill extraction failed for a batch of {len(batch)} postings; only skills supplied by the source are counted for them."]

    extractions = []
    for index, posting in enumerate(batch):
        item = items.get(index)
        # Skills the source already structured are trusted and merged with what the model found.
        skills = list(posting.get("skills") or []) + ([s.strip() for s in item.skills if s.strip()] if item else [])
        if item is None and not skills:
            continue
        extractions.append(
            {
                "key": posting["key"],
                "skills": [s[:MAX_SKILL_CHARS] for s in skills[:20]],
                "seniority": item.seniority if item else "unknown",
                "work_mode": item.work_mode if item else "unknown",
            }
        )
    update: dict = {"extractions": extractions}
    if issues:
        update["issues"] = issues
    return update
