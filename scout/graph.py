"""The agent as an explicit LangGraph StateGraph.

  START -> parse_request -> recall_preferences -> probe -> detect_gaps
                                                              |
                          +-----------------------------------+
                          |                                   |
                   write_questions -> clarify (pause 1) -> build_criteria
                                                              |
                                         (no location: END) --+--> plan
                                                                    |
                                  approve_plan (pause 2, if assumed) -+
                                                                    |
              +--------------------------------------------------------> fetch <-> run_tools
              |                                                              |
            relax <-- too few, retries left -- [enough relevant?] <------- screen
                                                     | yes, or retries used up
                                                     v
        extract_batch x N (Send, parallel) -> merge_skills -> aggregate -> write_brief
                                                                               ^   |
                                                              redraft once ----+   v
                                                                              run_checks -> finalise -> END

Every routing decision is a small function on a conditional edge; none is
hidden inside a model call.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy

from scout.nodes.aggregate import aggregate
from scout.nodes.approve_plan import approve_plan, route_after_plan
from scout.nodes.brief import finalise, route_after_checks, run_checks, write_brief
from scout.nodes.build_criteria import build_criteria, route_after_criteria
from scout.nodes.clarify import clarify
from scout.nodes.detect_gaps import detect_gaps, route_after_gaps
from scout.nodes.extract import extract_batch
from scout.nodes.fetch import fetch, route_after_fetch, route_after_tools, run_tools
from scout.nodes.merge_skills import merge_skills
from scout.nodes.parse_request import parse_request
from scout.nodes.plan import plan
from scout.nodes.preferences import recall_preferences
from scout.nodes.probe import probe
from scout.nodes.relax import relax
from scout.nodes.screen import route_after_screen, screen
from scout.nodes.write_questions import write_questions
from scout.state import ScoutState

# Transient failures (network, provider 5xx) are retried once per node.
# Retried nodes are safe to re-run: they only compute and return state.
MODEL_RETRY = RetryPolicy(max_attempts=2)


def build_graph(checkpointer=None, store=None):
    graph = StateGraph(ScoutState)

    # --- Understand the request ------------------------------------------
    graph.add_node("parse_request", parse_request, retry_policy=MODEL_RETRY)
    graph.add_node("recall_preferences", recall_preferences)  # long-term memory (Store)
    graph.add_node("probe", probe)
    graph.add_node("detect_gaps", detect_gaps)
    graph.add_node("write_questions", write_questions, retry_policy=MODEL_RETRY)
    graph.add_node("clarify", clarify)  # the human-in-the-loop pause
    graph.add_node("build_criteria", build_criteria, retry_policy=MODEL_RETRY)
    # --- Gather postings --------------------------------------------------
    graph.add_node("plan", plan, retry_policy=MODEL_RETRY)
    graph.add_node("approve_plan", approve_plan)  # second pause, when something was assumed
    graph.add_node("fetch", fetch, retry_policy=MODEL_RETRY)
    graph.add_node("run_tools", run_tools)
    graph.add_node("screen", screen)
    graph.add_node("relax", relax)
    # --- Analyse and write ------------------------------------------------
    graph.add_node("extract_batch", extract_batch, retry_policy=MODEL_RETRY)
    graph.add_node("merge_skills", merge_skills)
    graph.add_node("aggregate", aggregate)
    graph.add_node("write_brief", write_brief, retry_policy=MODEL_RETRY)
    graph.add_node("run_checks", run_checks)
    graph.add_node("finalise", finalise)

    graph.add_edge(START, "parse_request")
    graph.add_edge("parse_request", "recall_preferences")
    graph.add_edge("recall_preferences", "probe")
    graph.add_edge("probe", "detect_gaps")
    # Routing decision 1: is the request clear, or do we pause and ask?
    graph.add_conditional_edges(
        "detect_gaps",
        route_after_gaps,
        {"write_questions": "write_questions", "build_criteria": "build_criteria"},
    )
    graph.add_edge("write_questions", "clarify")
    graph.add_edge("clarify", "build_criteria")
    graph.add_conditional_edges(
        "build_criteria", route_after_criteria, {"plan": "plan", "stop": END}
    )
    # Optional second pause: show the plan for approval, or go straight on.
    graph.add_conditional_edges(
        "plan", route_after_plan, {"approve_plan": "approve_plan", "fetch": "fetch"}
    )
    graph.add_edge("approve_plan", "fetch")
    # The bounded tool loop: another tool call, or done?
    graph.add_conditional_edges(
        "fetch", route_after_fetch, {"run_tools": "run_tools", "done": "screen"}
    )
    graph.add_conditional_edges(
        "run_tools", route_after_tools, {"fetch": "fetch", "done": "screen"}
    )
    # Routing decision 2: enough relevant postings, or broaden and fetch again?
    # "Enough" fans out to one extract_batch task per batch via Send.
    graph.add_conditional_edges(
        "screen", route_after_screen, ["relax", "extract_batch", "merge_skills"]
    )
    graph.add_edge("relax", "fetch")
    graph.add_edge("extract_batch", "merge_skills")
    graph.add_edge("merge_skills", "aggregate")
    graph.add_edge("aggregate", "write_brief")
    graph.add_edge("write_brief", "run_checks")
    # Redraft once if the text contains a number that is not in the data.
    graph.add_conditional_edges(
        "run_checks", route_after_checks, {"write_brief": "write_brief", "finalise": "finalise"}
    )
    graph.add_edge("finalise", END)

    return graph.compile(checkpointer=checkpointer, store=store)


if __name__ == "__main__":  # uv run python -m scout.graph  -> the graph as Mermaid text
    print(build_graph().get_graph().draw_mermaid())
