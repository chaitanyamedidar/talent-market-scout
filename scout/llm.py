"""The only place that talks to the model provider.

Nodes ask for a *tier* ("reasoning" or "fast"), never a model name, so the
model behind a tier can be changed in .env without touching any node.

Structured output uses Anthropic's native JSON-schema mode
(``method="json_schema"``). The default tool-forcing mode is rejected by
current Sonnet models, so it is not used anywhere.
"""

from __future__ import annotations

import logging
from typing import Literal, Sequence, TypeVar

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel

from scout.config import settings

log = logging.getLogger("scout.llm")

Tier = Literal["reasoning", "fast"]
T = TypeVar("T", bound=BaseModel)


class StructuredOutputError(RuntimeError):
    """The model could not produce valid output for a schema, after retries."""


def get_model(tier: Tier) -> ChatAnthropic:
    reasoning = tier == "reasoning"
    return ChatAnthropic(
        model=settings.reasoning_model if reasoning else settings.fast_model,
        max_tokens=8000,
        max_retries=2,
        timeout=120,
        output_config={"effort": settings.reasoning_effort if reasoning else settings.fast_effort},
    )


def tool_model(tools: Sequence):
    """A model with the job tools bound, for the fetch loop."""
    return get_model("fast" if settings.fetch_tier == "fast" else "reasoning").bind_tools(list(tools))


def structured(tier: Tier, schema: type[T], system: str, user: str) -> T:
    """Call a model and get back a validated instance of ``schema``.

    Failure handling goes upward only:
      fast tier      -> retry once on fast, then once on reasoning
      reasoning tier -> retry once on reasoning
    After that it raises, and the calling node decides how to degrade.
    """
    attempts: list[Tier] = [tier, tier] + (["reasoning"] if tier == "fast" else [])
    last_error: Exception | None = None
    for attempt_tier in attempts:
        try:
            runnable = get_model(attempt_tier).with_structured_output(
                schema, method="json_schema"
            )
            result = runnable.invoke(
                [SystemMessage(content=system), HumanMessage(content=user)]
            )
            if isinstance(result, schema):
                return result
            return schema.model_validate(result)
        except Exception as error:  # malformed output, refusal, API error
            last_error = error
            log.warning(
                "structured output failed for %s on %s tier: %s",
                schema.__name__,
                attempt_tier,
                error,
            )
    raise StructuredOutputError(
        f"Could not get valid {schema.__name__} from the model: {last_error}"
    ) from last_error
