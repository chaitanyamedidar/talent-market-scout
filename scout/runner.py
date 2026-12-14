"""Runs the graph and handles the pauses. Shared by the CLI and the web UI.

A run is identified by its ``thread_id``. Checkpoints are written to SQLite
after every node, so a paused run - or one whose process died - can be picked
up again on the same thread.

A run can pause twice at most:
  "clarify"  up to three questions about the request (only when it is unclear)
  "plan"     the drafted search plan, for approval or edits (only when the agent
             had to assume something, or ``review_plan=True`` forces it)

Long-term memory (the preferred salary currency) is kept in a LangGraph Store
in the same SQLite file, keyed by ``user_id``.
"""

from __future__ import annotations

import sqlite3
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore
from langgraph.types import Command

from scout.config import settings
from scout.graph import build_graph
from scout.nodes.preferences import PREFERENCE_KEY
from scout.observability import run_config

# Called once per finished node with (node name, what the node returned).
StepCallback = Callable[[str, dict], None]


@dataclass
class RunResult:
    thread_id: str
    status: str  # "paused" (waiting for the user) or "done"
    questions: list[dict] = field(default_factory=list)
    state: dict[str, Any] = field(default_factory=dict)
    pause: str = ""  # "clarify" or "plan" when paused
    plan: dict = field(default_factory=dict)  # the drafted plan, at a "plan" pause
    plan_reasons: list = field(default_factory=list)  # what the agent assumed, at a "plan" pause


class Runner:
    def __init__(self, checkpointer=None, store=None, user_id: str = "default"):
        if checkpointer is None:
            connection = sqlite3.connect(settings.db_path, check_same_thread=False)
            checkpointer = SqliteSaver(connection)
            if store is None:
                store = SqliteStore(
                    sqlite3.connect(settings.db_path, check_same_thread=False, isolation_level=None)
                )
                store.setup()
        self.store = store if store is not None else InMemoryStore()
        self.user_id = user_id
        self.graph = build_graph(checkpointer, self.store)

    def start(
        self,
        raw_request: str,
        thread_id: Optional[str] = None,
        review_plan: bool = False,
        on_step: Optional[StepCallback] = None,
    ) -> RunResult:
        thread_id = thread_id or uuid.uuid4().hex
        return self._run({"raw_request": raw_request, "review_plan": review_plan}, thread_id, on_step)

    def resume(self, thread_id: str, answers: dict, on_step: Optional[StepCallback] = None) -> RunResult:
        """Continue a run paused on questions, with the user's answers."""
        return self._run(Command(resume={"answers": answers or {}}), thread_id, on_step)

    def approve_plan(
        self, thread_id: str, edits: Optional[dict] = None, on_step: Optional[StepCallback] = None
    ) -> RunResult:
        """Continue a run paused on the search plan, with any edits to it."""
        return self._run(Command(resume={"approved": True, "edits": edits or {}}), thread_id, on_step)

    def recover(self, thread_id: str, on_step: Optional[StepCallback] = None) -> RunResult:
        """Continue a run that stopped mid-way (crash), from its last checkpoint."""
        return self._run(None, thread_id, on_step)

    def status(self, thread_id: str) -> RunResult:
        """Where a run stands, without running anything."""
        return self._result(thread_id)

    def remembered_currency(self) -> Optional[str]:
        item = self.store.get(("preferences", self.user_id), PREFERENCE_KEY)
        return (item.value or {}).get("value") if item else None

    def forget_currency(self) -> None:
        self.store.delete(("preferences", self.user_id), PREFERENCE_KEY)

    def _run(self, graph_input, thread_id: str, on_step: Optional[StepCallback]) -> RunResult:
        config = run_config(thread_id, self.user_id)
        if on_step is None:
            self.graph.invoke(graph_input, config)
        else:
            for update in self.graph.stream(graph_input, config, stream_mode="updates"):
                for node, returned in update.items():
                    if not node.startswith("__"):  # skip the interrupt marker
                        on_step(node, returned if isinstance(returned, dict) else {})
        return self._result(thread_id)

    def _result(self, thread_id: str) -> RunResult:
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        pending = [i for task in snapshot.tasks for i in task.interrupts]
        values = dict(snapshot.values)
        if not pending:
            return RunResult(thread_id, "done", [], values)
        payload = pending[0].value if isinstance(pending[0].value, dict) else {}
        return RunResult(
            thread_id,
            "paused",
            payload.get("questions", []),
            values,
            pause=payload.get("type", "clarify"),
            plan=payload.get("plan", {}),
            plan_reasons=payload.get("reasons", []),
        )
