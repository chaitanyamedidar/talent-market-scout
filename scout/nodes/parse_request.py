"""Node: turn the raw request into the HiringRequest contract (reasoning model)."""

from __future__ import annotations

from scout import llm
from scout.config import settings
from scout.prompts.texts import PARSE_REQUEST_SYSTEM
from scout.schemas import HiringRequest
from scout.state import ScoutState


def parse_request(state: ScoutState) -> dict:
    # Guardrail: the request is untrusted text. Cap its length (cost, and room
    # for hidden instructions) and keep it from closing its own <request> tag.
    raw = state["raw_request"]
    text = raw[: settings.max_request_chars].replace("</request>", "")
    request = llm.structured(
        "reasoning",
        HiringRequest,
        PARSE_REQUEST_SYSTEM,
        f"Hiring request:\n<request>\n{text}\n</request>",
    )
    if request.country_code:
        request.country_code = request.country_code.strip().lower()
    update: dict = {"request": request.model_dump()}
    if len(raw) > settings.max_request_chars:
        update["issues"] = [
            f"The request was longer than {settings.max_request_chars} characters; only the first "
            f"{settings.max_request_chars} were read."
        ]
    return update
