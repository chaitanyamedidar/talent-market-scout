"""Score relevance screening and skill extraction against the hand-labelled set.

    uv run python evals/run_eval.py            # calls the real fast model (a few cents)

Reports, with the sample size:
  - screening: precision / recall / F1 of the model against the labels, next
    to the baseline (keyword match on the title, the same code the agent falls
    back to when the model fails), and how often repeated runs agree
  - skill extraction: precision / recall of extracted skills against the labels
Each run appends one line to evals/results.jsonl, so changes can be compared.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scout.analysis.skills import canonical  # noqa: E402
from scout.config import settings  # noqa: E402
from scout.nodes import extract, screen  # noqa: E402
from scout.prompts.texts import PROMPT_VERSION  # noqa: E402

REPEATS = 3


def prf(predicted: list[bool], actual: list[bool]) -> dict:
    tp = sum(p and a for p, a in zip(predicted, actual))
    fp = sum(p and not a for p, a in zip(predicted, actual))
    fn = sum(a and not p for p, a in zip(predicted, actual))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(p == a for p, a in zip(predicted, actual)) / len(actual)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3),
            "accuracy": round(accuracy, 3), "n": len(actual)}


def names(skills: list[str]) -> set[str]:
    return {canonical(s, {}).lower() for s in skills if s.strip()}


def main() -> None:
    settings.verdict_cache = False  # measure the model, not the cache
    data = json.loads((ROOT / "evals" / "labelled_postings.json").read_text(encoding="utf-8"))
    postings = [{**p, "key": str(p["id"]), "skills_label": p["skills"], "skills": []} for p in data["postings"]]
    started = time.perf_counter()

    runs: list[dict[str, bool]] = []      # per repeat: posting key -> judged relevant
    baseline: dict[str, bool] = {}
    for repeat in range(REPEATS):
        judged: dict[str, bool] = {}
        for set_id, spec in data["sets"].items():
            batch = [p for p in postings if p["set"] == set_id]
            state = {"request": spec["request"], "criteria": spec["criteria"],
                     "plan": {"title_variants": spec["title_variants"]}}
            verdicts, used_model = screen._screen_batch(batch, state)
            if not used_model:
                sys.exit("The model did not return valid output; nothing to score.")
            for p in batch:
                judged[p["key"]] = screen.is_relevant(p, verdicts[p["key"]], spec["criteria"], [])
            if repeat == 0:
                for key, verdict in screen._keyword_fallback(batch, state).items():
                    baseline[key] = verdict["role_match"]
        runs.append(judged)

    labels = [p["relevant"] for p in postings]
    clear = [p for p in postings if not p["borderline"]]
    first = runs[0]
    unstable = [p for p in postings if len({run[p["key"]] for run in runs}) > 1]
    wrong = [p for p in postings if first[p["key"]] != p["relevant"]]

    tp = fp = fn = 0
    update = extract.extract_batch({"batch": postings})
    found = {e["key"]: names(e["skills"]) for e in update.get("extractions", [])}
    skill_errors = []
    for p in postings:
        want, got = names(p["skills_label"]), found.get(p["key"], set())
        tp += len(want & got); fp += len(got - want); fn += len(want - got)
        if want != got:
            skill_errors.append({"title": p["title"], "missed": sorted(want - got), "extra": sorted(got - want)})

    result = {
        "at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_version": PROMPT_VERSION, "model": settings.fast_model, "data": "synthetic, hand-labelled",
        "screening_model": prf([first[p["key"]] for p in postings], labels),
        "screening_baseline_keyword": prf([baseline[p["key"]] for p in postings], labels),
        "screening_model_clear_cases_only": prf([first[p["key"]] for p in clear], [p["relevant"] for p in clear]),
        "screening_repeatability": {"runs": REPEATS, "postings_with_changing_verdict": len(unstable), "n": len(postings)},
        "skills": {"precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
                   "recall": round(tp / (tp + fn), 3) if tp + fn else 0.0, "labelled_skills": tp + fn, "n": len(postings)},
        "seconds": round(time.perf_counter() - started, 1),
    }
    with (ROOT / "evals" / "results.jsonl").open("a", encoding="utf-8") as out:
        out.write(json.dumps(result) + "\n")

    print(json.dumps(result, indent=1))
    print("\nScreening errors (run 1):")
    for p in wrong:
        print(f"  judged {'relevant' if first[p['key']] else 'not relevant'}, labelled the opposite"
              f"{' (borderline)' if p['borderline'] else ''}: {p['title']}")
    print("Verdict changed between runs:", [p["title"] for p in unstable] or "none")
    print("Skill differences:")
    for error in skill_errors:
        print(" ", error)


if __name__ == "__main__":
    main()
