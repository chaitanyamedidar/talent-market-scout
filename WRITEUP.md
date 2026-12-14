# Talent Market Scout Agent: write-up

## Architecture

The agent is one LangGraph `StateGraph` over a typed state ([diagram](docs/graph.md)).
The rule behind the design is a split of duties: **the model drafts, code decides, code counts.**

- **The model drafts.** Claude Sonnet reads the request into a schema, words the questions, chooses title variants and drives the search tools. Claude Haiku does the bulk work: judging each posting for relevance and extracting skills, in batches that run in parallel through `Send`. Every model output is a Pydantic schema.
- **Code decides.** Both routing decisions are small functions on conditional edges. "Ask or not" checks seven named slots (discipline, location, specialisation, level, skills, contract type, industry) against the parsed request and the size of the market. "Enough or broaden" counts relevant postings against a threshold and allows two retries.
- **Code counts.** Medians, shares, the confidence tags and the outlook label are computed in Python. The model receives those facts and writes sentences. A check then compares every number in its text with the facts; a mismatch triggers one redraft, and a figure that still cannot be matched is flagged in the run notes. The salary band, the top skills and the outlook label never pass through the model; the recommended job title is its pick, restricted to titles seen in the plan or the postings.

Postings come from three sources (Adzuna, JobDataLake, Jooble), each an adapter plus a `@tool` that maps to one common `Posting` shape. A reducer on the state merges duplicates and keeps the richer copy. The only free-running part is the fetch loop, and it is bounded at 8 tool calls per attempt.

## Human in the loop

The run pauses with `interrupt()` and continues with `Command(resume=...)`; state is checkpointed to SQLite after every node, so a paused or crashed run resumes in a new process from the same point.

- **One pause for questions, three at most, never a follow-up.** A hiring manager who is asked twice stops answering. Gaps are ranked, and only "blocking" ones (an unknown discipline, a location too broad to search) always earn a question.
- **Questions are built to get usable answers.** Options are drawn from a first sample of real postings, each carries a one-line reason, "Any / not sure" is always offered, and free text is accepted. Clicked options carry machine values, so no answer needs interpreting. A vague answer becomes a stated assumption in the run notes.
- **A second pause** shows the search plan for approval or edits. The agent triggers it only when the search would run on a guess the user never confirmed (a discipline or location answered with "not sure"); otherwise it is skipped, because every pause costs the user time.
- The agent also remembers one preference between runs, the salary currency, in a LangGraph Store.

## Failure modes

- **Variation between runs.** The sources return different postings minutes apart. Two Bangalore runs gave 6 and then 4 postings with stated pay, which is the difference between a salary band and none.
- **Thin pay data.** Outside the United States few postings state pay, so the compensation section is often "not enough data". That is honest but not useful.
- **Relevance errors on borderline titles.** On 32 hand-labelled postings screening scored F1 0.93 against 0.65 for a keyword baseline, with both errors on borderline cases ("Clinical Data Analyst", "Product Analyst"). The set is synthetic and small, so the real error rate is likely higher.
- **Missed duplicates.** Matching is on title, company and city; a job reposted under a different title is counted twice. Not measured.
- **Uneven evidence per posting.** JobDataLake returns structured skills but no description; Adzuna and Jooble return short snippets. Skill counts therefore lean toward what each source exposes.
- **Outlook thresholds are judgement calls**, not calibrated against time-to-fill data.
- **A request with no usable location ends without a brief.**

## What I would do next

1. **Pin the search for repeatability**: fixed pages per title per source, so two runs of the same request see the same postings.
2. **Label real postings** (about 150, stored as ids, not text) to measure screening and duplicate detection on real data.
3. **Fetch full descriptions** for the relevant postings only, to improve skills and pay coverage where it matters.
4. **Add prompt caching and per-node cost and latency** to the traces; a run takes about a minute and has not been profiled.
5. **Calibrate the outlook** against a labelled set of roles with known hiring difficulty.
