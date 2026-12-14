"""Nodes + routers: the bounded reason-act loop that gathers postings.

  fetch      - the reasoning model, with the jobs tools bound, decides the
               next tool calls from the plan and what came back so far.
  run_tools  - plain code: runs those calls, stores normalised postings in
               state (deduplicated by the reducer), updates the per-source
               circuit breaker, and hands the model a SHORT summary of each
               result so its context stays small.

This is the one place the model chooses its next action, because the right
next query depends on what the last one returned. The loop is bounded by a
tool-call budget.
"""

from __future__ import annotations

import json
import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from scout import llm
from scout.config import settings
from scout.prompts.texts import FETCH_SYSTEM
from scout.state import ScoutState
from scout.tools.registry import TOOL_SOURCE, TOOLS, tools_for

log = logging.getLogger("scout.fetch")

# Error kinds that will not fix themselves within one run: trip immediately.
TRIP_NOW = {"rate_limited", "quota", "auth", "unsupported_country"}


def _open_sources(state: ScoutState) -> dict[str, str]:
    return {
        source: status.get("reason", "unavailable")
        for source, status in (state.get("source_status") or {}).items()
        if status.get("open")
    }


def _briefing(state: ScoutState) -> str:
    unavailable = _open_sources(state)
    retry = f"{state['broadening_note']}\n\n" if state.get("broadening_note") else ""
    return retry + (
        f"Search plan:\n{json.dumps(state['plan'], indent=2)}\n\n"
        f"Confirmed criteria: {json.dumps(state.get('criteria') or {})}\n"
        f"Postings collected so far: {len(state.get('postings') or {})}\n"
        f"Unavailable sources: {json.dumps(unavailable) if unavailable else 'none'}"
    )


def fetch(state: ScoutState) -> dict:
    new_messages = []
    if not state.get("messages"):
        new_messages = [
            SystemMessage(
                content=FETCH_SYSTEM.format(
                    target=state["plan"]["target_postings"], budget=settings.fetch_tool_budget
                )
            ),
            HumanMessage(content=_briefing(state)),
        ]
    # Only the sources this plan can use are offered to the model.
    model = llm.tool_model(tools_for(state["plan"]["sources"]) or list(TOOLS.values()))
    reply = model.invoke(list(state.get("messages") or []) + new_messages)
    return {"messages": new_messages + [reply]}


def run_tools(state: ScoutState) -> dict:
    last = state["messages"][-1]
    used = state.get("tool_calls_used", 0)
    status = {k: dict(v) for k, v in (state.get("source_status") or {}).items()}
    report = {k: dict(v) for k, v in (state.get("source_report") or {}).items()}
    known_keys = set((state.get("postings") or {}).keys())
    new_postings: dict[str, dict] = {}
    tool_messages: list[ToolMessage] = []
    largest_total = state.get("largest_query_total", 0)

    for call in getattr(last, "tool_calls", []) or []:
        name, call_id = call["name"], call["id"]
        source = TOOL_SOURCE.get(name)

        def reply(payload: dict) -> None:
            tool_messages.append(
                ToolMessage(content=json.dumps(payload), tool_call_id=call_id, name=name)
            )

        if source is None:
            reply({"ok": False, "error": f"Unknown tool '{name}'."})
            continue
        if used >= settings.fetch_tool_budget:
            reply({"ok": False, "error": "Tool-call budget for this search is used up. Stop and summarise."})
            continue
        if status.get(source, {}).get("open"):
            reply({"ok": False, "error": f"{source} is unavailable for this run: {status[source]['reason']}"})
            continue

        used += 1
        entry = report.setdefault(source, {"calls": 0, "postings": 0, "errors": []})
        entry["calls"] += 1
        try:
            result = TOOLS[name].invoke(call["args"])
        except Exception as error:  # bad arguments from the model, or a bug in an adapter
            result = {"ok": False, "error_kind": "bad_request", "error": f"Tool call failed: {error}", "postings": []}

        if not result.get("ok"):
            kind = result.get("error_kind") or "unavailable"
            entry["errors"].append(kind)
            failures = status.get(source, {}).get("failures", 0) + 1
            tripped = kind in TRIP_NOW or failures >= settings.source_failures_to_trip
            status[source] = {"open": tripped, "failures": failures, "reason": result.get("error", kind)}
            if tripped:
                log.warning("circuit breaker opened for %s: %s", source, result.get("error"))
            reply({"ok": False, "error": result.get("error"), "source_now_unavailable": tripped})
            continue

        page = result["postings"]
        largest_total = max(largest_total, int(result.get("total_available") or 0))
        fresh = 0  # postings not seen before, counting each key once
        for posting in page:
            if posting["key"] not in known_keys and posting["key"] not in new_postings:
                fresh += 1
            new_postings.setdefault(posting["key"], posting)
        entry["postings"] += fresh
        reply(
            {
                "ok": True,
                "returned": len(page),
                "new_after_dedupe": fresh,
                "total_available_for_query": result.get("total_available", 0),
                "collected_so_far": len(known_keys) + len(new_postings),
                "sample_titles": [p["title"] for p in page[:8]],
            }
        )

    return {
        "messages": tool_messages,
        "postings": new_postings,
        "tool_calls_used": used,
        "largest_query_total": largest_total,
        "source_status": status,
        "source_report": report,
    }


def route_after_fetch(state: ScoutState) -> str:
    """Did the model ask for more tool calls, and is there budget left?"""
    last = state["messages"][-1]
    wants_tools = isinstance(last, AIMessage) and bool(last.tool_calls)
    if wants_tools and state.get("tool_calls_used", 0) < settings.fetch_tool_budget:
        return "run_tools"
    return "done"


def route_after_tools(state: ScoutState) -> str:
    """Skip a wasted model call once the budget or the target is reached."""
    if state.get("tool_calls_used", 0) >= settings.fetch_tool_budget:
        return "done"
    if len(state.get("postings") or {}) >= state["plan"]["target_postings"]:
        return "done"
    return "fetch"
