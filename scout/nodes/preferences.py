"""Node: remember the user's preferred salary currency between runs.

This is the only long-term memory the agent keeps, and it lives in a LangGraph
Store, not in the run's own state: state belongs to one run (one thread), the
store is shared by every run of the same user.

- The request names a currency  -> use it, and remember it.
- The request names none, and one is remembered -> use the remembered one and
  say so in the run notes, so the choice is never silent.
- Neither -> do nothing; the country's own currency is used later.
"""

from __future__ import annotations

from langchain_core.runnables import RunnableConfig
from langgraph.config import get_store

from scout.analysis.salary import USD_PER_UNIT
from scout.state import ScoutState

PREFERENCE_KEY = "salary_currency"


def _namespace(config: RunnableConfig) -> tuple[str, str]:
    user_id = (config.get("configurable") or {}).get("user_id") or "default"
    return ("preferences", str(user_id))


def recall_preferences(state: ScoutState, config: RunnableConfig) -> dict:
    try:
        store = get_store()
    except Exception:  # no store attached to this graph: run without memory
        store = None
    if store is None:
        return {}

    request = dict(state["request"])
    namespace = _namespace(config)
    stated = (request.get("currency") or "").strip().upper()

    if stated:
        if stated in USD_PER_UNIT:  # only remember a currency we can convert to
            store.put(namespace, PREFERENCE_KEY, {"value": stated})
        return {}

    remembered = store.get(namespace, PREFERENCE_KEY)
    value = (remembered.value or {}).get("value") if remembered else None
    if not value:
        return {}
    request["currency"] = value
    return {
        "request": request,
        "assumptions": [
            f"Salaries are shown in {value}, the currency you asked for in an earlier run. "
            "Name a different currency in the request to change it."
        ],
    }
