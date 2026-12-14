# Talent Market Scout Agent: write-up

## Architecture

![Architecture of the agent](docs/architecture.png)

The agent is one LangGraph `StateGraph` over a typed state ([node-by-node diagram](docs/graph.md)).
The design rule is a split of duties: **the model drafts, code decides, code counts.**

- **The model drafts.** Claude Sonnet reads the request into a schema, words the questions, picks title variants and drives the search tools. Claude Haiku judges each posting for relevance and extracts skills, in batches that run in parallel through `Send`. Every model output is a Pydantic schema.
- **Code decides.** Routing is small functions on conditional edges. "Ask or not" checks named slots against the parsed request and the size of the market. "Enough or broaden" counts relevant postings against a threshold and allows two retries.
- **Code counts.** Medians, shares, confidence tags, the salary band and the outlook label are computed in Python. The model only writes sentences around them, and a check compares every number in its text with the facts; a mismatch forces one redraft.

The state is one `TypedDict` grouped by stage (request, criteria, plan, postings, verdicts, statistics, brief). Fields that several steps or parallel branches write (postings, verdicts, extracted skills, assumptions) have reducers, so results merge instead of overwriting each other.

Postings come from three sources (Adzuna, JobDataLake, Jooble), each a `@tool` mapped to one `Posting` shape and de-duplicated by a state reducer. The fetch loop is bounded at 8 tool calls per attempt.

## Human in the loop

The run pauses with `interrupt()` and continues with `Command(resume=...)`. State is checkpointed to SQLite, so a paused or crashed run resumes in a new process.

- **One pause for questions, three at most, never a follow-up.** A clear request skips it. Options come from a first sample of real postings, "Any / not sure" is always offered, and a vague answer becomes a stated assumption.
- **A second pause shows the search plan**, only when the search would run on a guess the user never confirmed. Otherwise it is skipped, because every pause costs the user time.
- One preference, the salary currency, is remembered between runs in a LangGraph Store.

## Failure modes

- **Variation between runs.** The sources return different postings minutes apart, which can be the difference between a salary band and none.
- **Thin pay data.** Outside the United States few postings state pay, so compensation is often "not enough data": honest, but not useful.
- **Relevance errors on borderline titles.** On 32 hand-labelled postings screening scored F1 0.90 against 0.65 for a keyword baseline, every error on a borderline title. The set is synthetic and small, so the real error rate is likely higher.
- **Missed duplicates.** Matching is on title, company and city; a job reposted under another title is counted twice. Not measured.
- **Uneven evidence.** JobDataLake returns structured skills but no description; the others return short snippets.
- **Outlook thresholds are judgement calls**, not calibrated against time-to-fill data.
- **A request with no usable location ends without a brief.**

## What I would do next

1. **Score the finished brief** with a rubric, by a person and a model judge; today only its parts are evaluated ([docs/evaluation.md](docs/evaluation.md)).
2. **Pin the search for repeatability**, so two runs of one request see the same postings.
3. **Label real postings** to measure screening, level and work-mode verdicts, and duplicate detection.
4. **Fetch full descriptions** for relevant postings only, to improve skills and pay coverage.
5. **Measure cost per run**; latency is measured (about 40 seconds), cost is not.
