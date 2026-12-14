"""Command-line entry point.

    uv run python cli.py "Data Analyst, Bangalore"
    uv run python cli.py "Engineer, Texas"
    uv run python cli.py "Engineer, Texas" --save samples/ambiguous
    uv run python cli.py "Engineer, Texas" --approve-plan   # always pause on the search plan
    uv run python cli.py --recover <thread_id>      # continue a crashed run
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from scout import pdf
from scout.runner import Runner, RunResult
from scout.schemas import MarketBrief


def parse_answer(question: dict, raw: str) -> dict:
    """Turn typed input into the answer shape: option numbers and/or free text."""
    raw = raw.strip()
    options = question["options"]
    if not options or not raw:
        return {"selected": [], "text": raw}
    selected: list[str] = []
    leftover: list[str] = []
    for token in (t.strip() for t in raw.split(",")):
        if token.isdigit() and 1 <= int(token) <= len(options):
            value = options[int(token) - 1]["value"]
            if value not in selected:
                selected.append(value)
        elif token:
            leftover.append(token)
    limit = question.get("max_select") or 1
    return {"selected": selected[:limit], "text": ", ".join(leftover)}


def ask(questions: list[dict]) -> dict:
    print(f"\nBefore searching, {len(questions)} quick question(s):\n")
    answers = {}
    for number, question in enumerate(questions, 1):
        print(f"{number}. {question['text']}")
        if question.get("reason"):
            print(f"   ({question['reason']})")
        for index, option in enumerate(question["options"], 1):
            mark = "  <- suggested" if option["value"] == question.get("recommended") else ""
            print(f"     [{index}] {option['label']}{mark}")
        if question["options"]:
            many = question["answer_type"] == "multi"
            hint = f"numbers, up to {question['max_select']}, comma separated" if many else "a number"
            prompt = f"   Your answer ({hint}, or type your own; Enter to skip): "
        else:
            prompt = "   Your answer (Enter to skip): "
        answers[question["slot"]] = parse_answer(question, input(prompt))
        print()
    return answers


def review_plan(plan: dict, reasons: list | None = None) -> dict:
    """Show the drafted plan; return the user's edits (empty = approve as drafted)."""
    if reasons:
        print("\nPlease check the plan before the search runs: " + "; ".join(reasons) + ".")
    print("\nSearch plan:")
    print(f"  Job titles : {', '.join(plan['title_variants'])}")
    print(f"  Keywords   : {', '.join(plan.get('keywords') or []) or '(none)'}")
    print(f"  Location   : {plan['location']} ({plan['country_code'].upper()})")
    print(f"  Date range : last {plan['max_days_old']} days")
    print(f"  Sources    : {', '.join(plan['sources'])}")
    print("\nPress Enter to keep a line as it is.")
    edits: dict = {}
    titles = input("  Job titles (comma separated): ").strip()
    if titles:
        edits["title_variants"] = [t.strip() for t in titles.split(",") if t.strip()]
    keywords = input("  Keywords (comma separated, '-' for none): ").strip()
    if keywords:
        edits["keywords"] = [] if keywords == "-" else [k.strip() for k in keywords.split(",") if k.strip()]
    days = input("  Days back to search: ").strip()
    if days.isdigit():
        edits["max_days_old"] = int(days)
    return edits


def show(result: RunResult) -> None:
    state = result.state
    print("\n" + "=" * 70)
    if state.get("fatal"):
        print(state.get("interpretation", ""))
        print(f"\nStopped: {state['fatal']}")
    elif state.get("brief_markdown"):
        print(state["brief_markdown"])
    else:
        print("The run ended without a brief. Use --recover with the thread id to continue it.")
    print(f"Thread id: {result.thread_id}")


def save(result: RunResult, folder: str) -> None:
    """Write the brief (JSON and Markdown) and the questions asked into ``folder``."""
    state = result.state
    if not state.get("brief"):
        return
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.json").write_text(json.dumps(state["brief"], indent=2, ensure_ascii=False), encoding="utf-8")
    (out / "brief.md").write_text(state["brief_markdown"], encoding="utf-8")
    questions = {
        "request": state.get("raw_request"),
        "questions_shown": state.get("questions") or [],
        "answers": state.get("qa_log") or [],
    }
    (out / "questions.json").write_text(json.dumps(questions, indent=2, ensure_ascii=False), encoding="utf-8")
    if pdf.available():
        document = pdf.brief_to_pdf(MarketBrief.model_validate(state["brief"]), state["request"], state["plan"])
        (out / "brief.pdf").write_bytes(document)
    print(f"Saved to {out}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("request", nargs="?", help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--recover", metavar="THREAD_ID", help="continue a run from its last checkpoint")
    parser.add_argument("--approve-plan", action="store_true", help="always pause on the search plan (by default only when the agent assumed something)")
    parser.add_argument("--save", metavar="FOLDER", help="write brief.json, brief.md and questions.json here")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):  # Windows consoles default to a legacy encoding
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING)

    runner = Runner()
    if args.recover:
        result = runner.recover(args.recover)
    else:
        request = args.request or input("Hiring request (role, location, any details): ").strip()
        if not request:
            print("A hiring request is required.")
            return 1
        result = runner.start(request, review_plan=args.approve_plan)

    while result.status == "paused":  # at most two pauses: questions, then the plan if something was assumed
        if result.pause == "plan":
            result = runner.approve_plan(result.thread_id, review_plan(result.plan, result.plan_reasons))
        else:
            result = runner.resume(result.thread_id, ask(result.questions))
    show(result)
    if args.save:
        save(result, args.save)
    return 0


if __name__ == "__main__":
    sys.exit(main())
