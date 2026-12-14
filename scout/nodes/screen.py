"""Node + router: decide which fetched postings are relevant (fast model, batched).

The model gives a verdict per posting and per preference. Code then decides
relevance from those verdicts:

  dropped  - not the role, or the wrong employment type (hard criteria), or a
             clear mismatch on a preference that is still active
  kept     - everything else; "unknown" never counts against a posting

Verdicts are stored per posting, so after a broadened fetch only the new
postings are screened, and relaxing a preference needs no new model call.

Model verdicts are also remembered on disk, keyed by the posting's content and
the criteria. The model is not perfectly repeatable: in testing, two runs over
the same 107 postings kept 82 and then 86. With the cache, a posting judged
once keeps its verdict, so a re-run of the same request gives the same counts.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

from langgraph.types import Send

from scout import llm
from scout.config import settings
from scout.prompts.texts import PROMPT_VERSION, SCREEN_SYSTEM
from scout.schemas import ScreenBatch
from scout.state import ScoutState

log = logging.getLogger("scout.screen")

# Preference slot -> field on the verdict.
SOFT_FIELDS = {
    "specialisation": "specialisation",
    "seniority": "seniority",
    "must_have_skills": "skills",
    "domain": "domain",
    "work_mode": "work_mode",
}
WORD = re.compile(r"[a-z0-9+#]+")
VERDICT_DIR = Path(".cache") / "verdicts"


def _criteria_id(state: ScoutState) -> str:
    """Identifies what postings are being judged against (not the search plan, which varies)."""
    request, criteria = state["request"], state.get("criteria") or {}
    parts = [PROMPT_VERSION, settings.fast_model, request["role_title"].strip().lower()]
    parts += [f"{slot}={sorted(v.lower() for v in _values(criteria, slot))}" for slot in ("role_family", *SOFT_FIELDS)]
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:20]


def _posting_id(posting: dict) -> str:
    text = "|".join([posting["title"], posting.get("company") or "", (posting.get("description") or "")[:400]])
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def _load_verdicts(criteria_id: str) -> dict[str, dict]:
    if not settings.verdict_cache:
        return {}
    try:
        return json.loads((VERDICT_DIR / f"{criteria_id}.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _save_verdicts(criteria_id: str, verdicts: dict[str, dict]) -> None:
    if not settings.verdict_cache:
        return
    try:
        VERDICT_DIR.mkdir(parents=True, exist_ok=True)
        (VERDICT_DIR / f"{criteria_id}.json").write_text(json.dumps(verdicts), encoding="utf-8")
    except OSError:
        log.warning("could not write the verdict cache")


def _values(criteria: dict, slot: str) -> list[str]:
    return (criteria.get(slot) or {}).get("values") or []


def _role_brief(state: ScoutState) -> str:
    request, criteria = state["request"], state.get("criteria") or {}
    lines = [
        f"Role being hired: {request['role_title']}",
        f"Discipline: {', '.join(_values(criteria, 'role_family')) or 'not specified'}",
        f"Also advertised as: {', '.join(state['plan']['title_variants'])}",
    ]
    for slot, label in (
        ("specialisation", "Specialisation preference"),
        ("seniority", "Seniority preference"),
        ("must_have_skills", "Skills preference"),
        ("domain", "Domain preference"),
        ("work_mode", "Work mode preference"),
    ):
        lines.append(f"{label}: {', '.join(_values(criteria, slot)) or 'none given'}")
    return "\n".join(lines)


def _keyword_fallback(batch: list[dict], state: ScoutState) -> dict[str, dict]:
    """Used when the model fails on a batch: match on words shared with the titles searched."""
    wanted: set[str] = set()
    for title in [state["request"]["role_title"], *state["plan"]["title_variants"]]:
        wanted.update(w for w in WORD.findall(title.lower()) if len(w) > 2)
    generic = {"senior", "junior", "lead", "principal", "staff", "associate", "the", "and"}
    wanted -= generic
    verdicts = {}
    for posting in batch:
        words = set(WORD.findall(posting["title"].lower()))
        verdicts[posting["key"]] = {
            "role_match": bool(wanted & words),
            "specialisation": "unknown", "seniority": "unknown", "skills": "unknown", "domain": "unknown",
            "work_mode": "unknown",
            "by": "keyword",
        }
    return verdicts


def _screen_batch(batch: list[dict], state: ScoutState) -> tuple[dict[str, dict], bool]:
    """Return (verdicts by posting key, whether the model was used)."""
    listing = [
        {"id": i, "title": p["title"], "employer": p.get("company"), "snippet": (p.get("description") or "")[:400]}
        for i, p in enumerate(batch)
    ]
    try:
        result = llm.structured(
            "fast", ScreenBatch, SCREEN_SYSTEM, f"{_role_brief(state)}\n\nPostings:\n{json.dumps(listing)}"
        )
    except llm.StructuredOutputError:
        return _keyword_fallback(batch, state), False

    verdicts = {}
    for verdict in result.verdicts:
        if 0 <= verdict.id < len(batch):
            verdicts[batch[verdict.id]["key"]] = {**verdict.model_dump(exclude={"id"}), "by": "model"}
    missing = [p for p in batch if p["key"] not in verdicts]  # the model skipped some ids
    verdicts.update(_keyword_fallback(missing, state))
    return verdicts, True


def is_relevant(posting: dict, verdict: dict, criteria: dict, relaxed: list[str]) -> bool:
    if not verdict.get("role_match"):
        return False
    wanted_type = _values(criteria, "employment_type")
    if wanted_type and posting.get("employment_type") and posting["employment_type"] not in wanted_type:
        return False
    for slot, field in SOFT_FIELDS.items():
        if slot in criteria and slot not in relaxed and verdict.get(field) == "mismatch":
            return False
    return True


def match_score(verdict: dict, criteria: dict) -> int:
    return sum(1 for slot, field in SOFT_FIELDS.items() if slot in criteria and verdict.get(field) == "match")


def select_relevant(postings: dict, verdicts: dict, criteria: dict, relaxed: list[str]) -> list[str]:
    """Relevant posting keys, best match first then newest, capped at max_analysed."""
    keys = [
        key for key, posting in postings.items()
        if key in verdicts and is_relevant(posting, verdicts[key], criteria, relaxed)
    ]
    keys.sort(
        key=lambda k: (match_score(verdicts[k], criteria), postings[k].get("posted_at") or ""),
        reverse=True,
    )
    return keys[: settings.max_analysed]


def screen(state: ScoutState) -> dict:
    postings = state.get("postings") or {}
    known = state.get("screened") or {}
    criteria_id = _criteria_id(state)
    remembered = _load_verdicts(criteria_id)

    new_verdicts: dict[str, dict] = {}
    todo = []
    for key, posting in postings.items():
        if key in known:
            continue
        if _posting_id(posting) in remembered:
            new_verdicts[key] = remembered[_posting_id(posting)]
        else:
            todo.append(posting)
    size = settings.screen_batch_size
    batches = [todo[i : i + size] for i in range(0, len(todo), size)]

    fallback_batches = 0
    if batches:
        with ThreadPoolExecutor(max_workers=min(8, len(batches))) as pool:
            for verdicts, used_model in pool.map(lambda b: _screen_batch(b, state), batches):
                new_verdicts.update(verdicts)
                fallback_batches += 0 if used_model else 1
        # Only the model's own verdicts are remembered, never the keyword fallback.
        fresh = {_posting_id(p): new_verdicts[p["key"]] for p in todo if new_verdicts.get(p["key"], {}).get("by") == "model"}
        if fresh:
            _save_verdicts(criteria_id, {**remembered, **fresh})

    update: dict = {
        "screened": new_verdicts,
        "relevant_keys": select_relevant(
            postings, {**known, **new_verdicts}, state.get("criteria") or {}, state.get("relaxed") or []
        ),
    }
    if fallback_batches:
        update["issues"] = [
            f"Relevance screening fell back to keyword matching for {fallback_batches} batch(es) "
            "because the model did not return valid output."
        ]
    return update


def route_after_screen(state: ScoutState):
    """Routing decision 2: enough relevant postings, or broaden and fetch again?

    When there are enough (or the two retries are used up), fan out one
    extract_batch task per batch with Send, so batches run in parallel.
    """
    relevant = state.get("relevant_keys") or []
    enough = len(relevant) >= state["plan"]["min_relevant"]
    if not enough and state.get("fetch_attempts", 0) < settings.max_fetch_retries:
        return "relax"
    if not relevant:
        return "merge_skills"  # nothing to extract; still produce a brief that says so
    postings = state["postings"]
    size = settings.extract_batch_size
    return [
        Send("extract_batch", {"batch": [postings[k] for k in relevant[i : i + size]]})
        for i in range(0, len(relevant), size)
    ]
