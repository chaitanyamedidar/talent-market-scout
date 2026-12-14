"""Where the time goes: per-step latency, read from the run checkpoints.

    uv run python evals/latency.py              # every finished run in the checkpoint file
    uv run python evals/latency.py --last 10    # only the 10 most recent

LangGraph writes a timestamped checkpoint after every step, so the time a step
took is the gap between its checkpoint and the one before it. Nothing has to be
added to the graph to measure it. Time spent waiting for the user at a pause is
left out. Steps that run in parallel (the extract batches) count as one step.
"""

from __future__ import annotations

import argparse
import sqlite3
import statistics
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.sqlite import SqliteSaver  # noqa: E402

from scout.config import settings  # noqa: E402
from scout.graph import build_graph  # noqa: E402

PAUSES = {"clarify", "approve_plan"}  # human thinking time, not agent latency


def percentile(values: list[float], pct: float) -> float:
    """Linear-interpolated percentile (pct in 0..100)."""
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (rank - low)


def run_timings(graph, thread_id: str) -> tuple[dict[str, float], dict] | None:
    """Seconds per step for one run, or None if the run did not finish with a brief."""
    history = list(graph.get_state_history({"configurable": {"thread_id": thread_id}}))
    if not history or not history[0].values.get("brief"):
        return None
    history.reverse()  # oldest first
    per_step: dict[str, float] = defaultdict(float)
    for before, after in zip(history, history[1:]):
        steps = [name for name in before.next if name not in PAUSES]
        if not steps or len(steps) != len(before.next):
            continue  # a pause: the gap is the user's time
        gap = (datetime.fromisoformat(after.created_at) - datetime.fromisoformat(before.created_at)).total_seconds()
        per_step[steps[0] if len(set(steps)) == 1 else "+".join(sorted(set(steps)))] += gap
    return dict(per_step), history[-1].values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--last", type=int, default=0, help="only the N most recent runs")
    parser.add_argument("--threads", nargs="*", help="only these run ids")
    args = parser.parse_args()

    connection = sqlite3.connect(settings.db_path, check_same_thread=False)
    graph = build_graph(SqliteSaver(connection))
    threads = args.threads or [
        row[0] for row in connection.execute(
            "SELECT thread_id FROM checkpoints GROUP BY thread_id ORDER BY MAX(checkpoint_id)"
        )
    ]

    runs = []
    for thread_id in threads:
        timed = run_timings(graph, thread_id)
        if timed:
            runs.append((thread_id, *timed))
    if args.last:
        runs = runs[-args.last:]
    if not runs:
        print("No finished runs found.")
        return 1

    by_step: dict[str, list[float]] = defaultdict(list)
    totals, before_pause, after_pause = [], [], []
    for _thread, steps, values in runs:
        for name, seconds in steps.items():
            by_step[name].append(seconds)
        totals.append(sum(steps.values()))
        first_leg = sum(steps.get(n, 0) for n in ("parse_request", "recall_preferences", "probe", "detect_gaps", "write_questions"))
        if values.get("questions"):
            before_pause.append(first_leg)
            after_pause.append(sum(steps.values()) - first_leg)

    def row(label: str, values: list[float]) -> str:
        return (f"{label:<34}{len(values):>4}{percentile(values, 50):>9.1f}{percentile(values, 95):>9.1f}"
                f"{statistics.mean(values):>9.1f}{max(values):>9.1f}")

    print(f"{len(runs)} finished runs. Seconds per run; pauses excluded.\n")
    print(f"{'step':<34}{'n':>4}{'p50':>9}{'p95':>9}{'mean':>9}{'max':>9}")
    order = sorted(by_step, key=lambda name: -percentile(by_step[name], 50))
    for name in order:
        print(row(name, by_step[name]))
    print("-" * 74)
    print(row("whole run (agent time)", totals))
    if before_pause:
        print(row("request -> questions shown", before_pause))
        print(row("answers -> brief", after_pause))
    return 0


if __name__ == "__main__":
    sys.exit(main())
