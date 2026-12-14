"""Optional Langfuse tracing. Off unless Langfuse keys are present in .env.

Tracing is attached through LangChain's callback mechanism where the graph is
invoked, so no node knows about it.
"""

from __future__ import annotations

import logging
import os

from scout.config import settings
from scout.prompts.texts import PROMPT_VERSION

log = logging.getLogger("scout.observability")


def tracing_enabled() -> bool:
    return bool(os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"))


def run_config(thread_id: str, user_id: str = "default") -> dict:
    """The config passed to every graph call for one run.

    ``thread_id`` selects the checkpoint thread. With tracing on, the same id
    is the Langfuse session, so the part of a run before the pause and the
    part after it appear together.
    """
    config: dict = {"configurable": {"thread_id": thread_id, "user_id": user_id}}
    if not tracing_enabled():
        return config
    try:
        from langfuse.langchain import CallbackHandler
    except ImportError:
        log.warning("Langfuse keys are set but the 'langfuse' package is not installed.")
        return config
    config["callbacks"] = [CallbackHandler()]
    config["metadata"] = {
        "langfuse_session_id": thread_id,
        "langfuse_tags": ["talent-market-scout", f"prompts-{PROMPT_VERSION}"],
        "reasoning_model": settings.reasoning_model,
        "fast_model": settings.fast_model,
    }
    return config
