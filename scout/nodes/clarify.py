"""Node: the human-in-the-loop pause.

``interrupt()`` is the first statement on purpose. When the run is resumed,
LangGraph re-executes this node from the top and ``interrupt()`` then returns
the user's answers instead of pausing. Anything placed before it would run
twice, so nothing is.

Resume value shape (built by the runner from clicks or typed input):
    {"answers": {slot: {"selected": [option values], "text": "free text"}}}
The wrapper keeps the resume value non-empty even when every question is skipped.
"""

from __future__ import annotations

from langgraph.types import interrupt

from scout.state import ScoutState


def clarify(state: ScoutState) -> dict:
    resumed = interrupt({"type": "clarify", "questions": state["questions"]})
    answers = (resumed or {}).get("answers") if isinstance(resumed, dict) else None
    answers = answers if isinstance(answers, dict) else {}

    qa_log = []
    for question in state["questions"]:
        answer = answers.get(question["slot"]) or {}
        labels = {o["value"]: o["label"] for o in question["options"]}
        parts = [labels.get(v, v) for v in answer.get("selected") or []]
        if (answer.get("text") or "").strip():
            parts.append(answer["text"].strip())
        qa_log.append(
            {
                "slot": question["slot"],
                "question": question["text"],
                "answer": ", ".join(parts) if parts else "(no answer)",
            }
        )
    return {"answers": answers, "qa_log": qa_log}
