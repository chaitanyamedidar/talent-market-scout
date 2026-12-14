"""Score request parsing and the decision to pause, on hand-labelled requests.

    uv run python evals/parse_check.py              # the reasoning model (a few cents)
    uv run python evals/parse_check.py fast         # the fast model, for comparison

For each request the labels say: is the discipline known, is the location
ambiguous, is the title an umbrella title, which country, is there a location
at all, and should the agent pause to ask. A label of None means "either answer
is defensible", and is not scored. The pause decision is the real one: the
parsed request is passed to detect_gaps.find_gaps (with no market probe).

The labels are the author's, and the set is small: read the result as a
regression check on the parsing prompt, not as an accuracy estimate.
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scout import llm  # noqa: E402
from scout.nodes.detect_gaps import find_gaps  # noqa: E402
from scout.prompts.texts import PARSE_REQUEST_SYSTEM, PROMPT_VERSION  # noqa: E402
from scout.schemas import HiringRequest  # noqa: E402

SPOKEN = ("um so yeah I'm looking to hire like a senior back end engineer, somewhere in Bengaluru I guess, should be "
          "good with python and post gress and cabernet ease, and uh show me the pay in dollars")
# (request, discipline known, location ambiguous, umbrella title, country, has a location, should pause)
CASES = [
    ("Data Analyst, Bangalore", True, False, False, "in", True, False),
    ("Engineer, Texas", False, True, True, "us", True, True),
    ("Developer, California", None, True, True, "us", True, True),
    ("Manager, India", False, True, True, "in", True, True),
    ("Senior Backend Engineer, London, Python, in GBP", True, False, False, "gb", True, False),
    (SPOKEN, True, False, False, "in", True, False),
    ("Nurse, Springfield", True, True, None, "skip", True, True),
    ("Accountant, Chicago", True, False, False, "us", True, False),
    ("Analyst, UK", False, True, True, "gb", True, True),
    ("Software Engineer, Austin", True, False, True, "us", True, True),
    ("Registered Nurse", True, None, False, None, False, True),
    ("Consultant, Florida", False, True, True, "us", True, True),
    ("Product Manager, London", True, False, None, "gb", True, None),
    ("Data Scientist, Cambridge", True, False, None, "gb", True, None),
    ("Marketing Manager, Paris", True, False, None, "fr", True, None),
    ("Civil Engineer, Hyderabad", True, False, False, "in", True, False),
]


def parse(tier: str, case: tuple) -> tuple[HiringRequest, float]:
    started = time.perf_counter()
    request = llm.structured(tier, HiringRequest, PARSE_REQUEST_SYSTEM, f"Hiring request:\n<request>\n{case[0]}\n</request>")
    return request, time.perf_counter() - started


def score(r: HiringRequest, case: tuple) -> tuple[int, list[str]]:
    _, family, ambiguous, umbrella, country, has_location, pause = case
    checks = [
        (family, r.role_family is not None, f"discipline={r.role_family}"),
        (ambiguous, r.location_is_ambiguous, f"location_is_ambiguous={r.location_is_ambiguous}"),
        (umbrella, r.is_umbrella_title, f"is_umbrella_title={r.is_umbrella_title}"),
        (has_location, bool(r.location), f"location={r.location}"),
        (pause, bool(find_gaps(r.model_dump())), f"pause={bool(find_gaps(r.model_dump()))}"),
    ]
    if country != "skip":
        checks.append((country or "", (r.country_code or "").lower(), f"country={r.country_code}"))
    scored = [(want, got, note) for want, got, note in checks if want is not None]
    return len(scored), [note for want, got, note in scored if want != got]


def main() -> None:
    for tier in sys.argv[1:] or ["reasoning"]:
        with ThreadPoolExecutor(3) as pool:
            parsed = list(pool.map(lambda case: parse(tier, case), CASES))
        total = wrong = fully_right = pause_total = pause_right = 0
        errors = {}
        for (request, _), case in zip(parsed, CASES):
            n, bad = score(request, case)
            total, wrong, fully_right = total + n, wrong + len(bad), fully_right + (not bad)
            if case[6] is not None:
                pause_total += 1
                pause_right += not any(b.startswith("pause=") for b in bad)
            if bad:
                errors[case[0][:50]] = bad
        result = {
            "at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "kind": "parse_check", "tier": tier,
            "prompt_version": PROMPT_VERSION, "requests": len(CASES), "requests_fully_right": fully_right,
            "fields_checked": total, "fields_right": total - wrong,
            "pause_decisions": pause_total, "pause_decisions_right": pause_right,
            "p50_seconds": round(statistics.median(seconds for _, seconds in parsed), 1), "errors": errors,
        }
        with (ROOT / "evals" / "results.jsonl").open("a", encoding="utf-8") as out:
            out.write(json.dumps(result) + "\n")
        print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
