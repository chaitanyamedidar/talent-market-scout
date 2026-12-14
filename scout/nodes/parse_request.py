"""Node: turn the raw request into the HiringRequest contract (reasoning model)."""

from __future__ import annotations

from scout import llm
from scout.prompts.texts import PARSE_REQUEST_SYSTEM
from scout.schemas import HiringRequest
from scout.state import ScoutState


def parse_request(state: ScoutState) -> dict:
    request = llm.structured(
        "reasoning",
        HiringRequest,
        PARSE_REQUEST_SYSTEM,
        f"Hiring request:\n<request>\n{state['raw_request']}\n</request>",
    )
    if request.country_code:
        request.country_code = request.country_code.strip().lower()
    return {"request": request.model_dump()}
