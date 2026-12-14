# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request such as
"Data Analyst, Bangalore" into a talent market brief built from live job
postings: how much demand there is, what the role pays, which skills employers
ask for, and how hard the hire is likely to be.

Every number in the brief is computed in Python from the postings that were
fetched. The model writes the sentences around the numbers and is checked
against them; it never produces a figure itself.

## What it does

1. **Reads the request** into a typed schema (role, location, and anything else given: level, work mode, skills, currency). The web UI also offers level, work mode and currency as optional pickers; a stated work mode leaves out only postings that clearly say otherwise.
2. **Decides whether to ask.** Python code, not the model, checks what is unclear. If something is, the run pauses once with at most three questions, whose options come from a first sample of real postings. A clear request is not interrupted.
3. **Plans and gathers.** A search plan (title variants, keywords, date range) is drafted, optionally shown for approval, then run against up to three job sources through tool calls. Postings are de-duplicated across sources.
4. **Screens and broadens.** Each posting is judged for relevance. If too few are relevant the search is widened, at most twice, and the brief says so.
5. **Analyses.** Skills are extracted in parallel batches, name variants are merged, and the statistics are computed: counts, recency, top employers, median pay and the middle 50%, share of postings that state pay.
6. **Writes the brief** as JSON and Markdown: summary, insights with a confidence tag and posting count, recommendations (job title, salary band, top skills), a hiring outlook, and run notes. The Markdown opens with an at-a-glance block and gives every insight a bold headline built in code, so it can be skimmed. A PDF copy is written as well when `fpdf2` is installed (it comes with the `ui` extra).

Example output: [clear request](samples/clear_data_analyst_bangalore/brief.md) and
[ambiguous request](samples/ambiguous_engineer_texas/brief.md). Each sample folder
holds `brief.json`, `brief.md`, `brief.pdf` and `questions.json` (the questions asked and the answers given).

## The graph

The graph diagram, with notes on each node and edge, is in [docs/graph.md](docs/graph.md)
([image](docs/graph.png)). Where each requirement lives in the code:

| Requirement | Where |
|---|---|
| `StateGraph` with typed state | [scout/graph.py](scout/graph.py), [scout/state.py](scout/state.py) |
| `interrupt()` and `Command(resume=...)` | [scout/nodes/clarify.py](scout/nodes/clarify.py), [scout/nodes/approve_plan.py](scout/nodes/approve_plan.py), [scout/runner.py](scout/runner.py) |
| Checkpointer | SQLite, in [scout/runner.py](scout/runner.py) |
| Conditional edges for both routing decisions | "ask or not" after `detect_gaps`; "enough or broaden" after `screen` |
| Jobs APIs as `@tool`, bound to the model | [scout/tools/](scout/tools), used in [scout/nodes/fetch.py](scout/nodes/fetch.py) |
| Brief via Pydantic structured output | [scout/schemas.py](scout/schemas.py), [scout/nodes/brief.py](scout/nodes/brief.py) |
| Web UI that handles the pause | [app.py](app.py) |
| Second pause to approve or edit the plan, shown only when the agent had to assume something | [scout/nodes/approve_plan.py](scout/nodes/approve_plan.py) |
| Parallel batch analysis with `Send` | `route_after_screen` in [scout/nodes/screen.py](scout/nodes/screen.py) |
| Retries and a fallback model on malformed output | [scout/llm.py](scout/llm.py) |
| Memory in a LangGraph Store | preferred currency, [scout/nodes/preferences.py](scout/nodes/preferences.py) |

## Setup

Needs Python 3.11 or newer and [uv](https://docs.astral.sh/uv/).

```
git clone https://github.com/chaitanyamedidar/talent-market-scout.git
cd talent-market-scout
uv sync
cp .env.example .env
```

Then fill in `.env`:

| Key | Needed | Where to get it |
|---|---|---|
| `ANTHROPIC_API_KEY` | Yes | console.anthropic.com |
| `ADZUNA_APP_ID`, `ADZUNA_APP_KEY` | Yes | developer.adzuna.com (free) |
| `JOBDATALAKE_API_KEY` | Optional second source | jobdatalake.com |
| `JOOBLE_API_KEY` | Optional third source, United States only | jooble.org/api/about |
| `LANGFUSE_*` | Optional tracing | cloud.langfuse.com |

The standard install includes the web UI, PDF export and a local Whisper model so the
request can be spoken. Optional: `uv sync --extra observability` adds Langfuse tracing.

## Run

Web UI:

```
uv run streamlit run app.py
```

Command line:

```
uv run python cli.py "Data Analyst, Bangalore"
uv run python cli.py "Engineer, Texas"
uv run python cli.py "Engineer, Texas" --approve-plan          # always pause on the search plan
uv run python cli.py "Engineer, Texas" --save samples/my_run   # write brief.json, brief.md, brief.pdf, questions.json
uv run python cli.py --recover <run id>                        # continue a run that crashed
```

A run takes about 40 seconds of agent time (measured: median 40.5 s, 95th percentile 66 s over 10 runs). At a question, type an option number, your own
words, or press Enter to skip.

Tests (offline, with a fake model and fake job sources) and the evaluation (live, uses the model):

```
uv run pytest -q
uv run python evals/run_eval.py
```

## Design choices

- **Code decides, the model drafts.** Whether to ask, whether there are enough postings, the confidence tags and the outlook label are all plain Python with named thresholds in [scout/config.py](scout/config.py). The model is used where judgement or language is needed: reading the request, wording questions, choosing title variants, judging relevance, extracting skills, writing prose.
- **One pause, three questions at most, never a follow-up.** A vague or skipped answer becomes a recorded assumption instead of another question.
- **Two model tiers.** Claude Sonnet for the steps that need reasoning, Claude Haiku for bulk screening and extraction. A failed structured output is retried once on the same tier; a Haiku call that fails twice is then tried once on Sonnet. If that also fails the node degrades (for example, keyword screening) and records the issue in the run notes.
- **The tool loop is bounded.** The fetch step may make 8 tool calls per attempt. A source that fails twice in a run (or once on a rate limit, quota or key error) is switched off for the rest of that run and the others carry on.
- **Confidence tags** count the postings behind each insight: High from 50, Medium from 15, Low below that. Below 15, one large employer can swing a share or a median. For pay insights the count is postings that state pay.
- **Hiring outlook** is a points score over four signals (how many postings the largest search reported, how many employers are hiring, how long postings stay open, whether the search had to be narrowed and retried). The thresholds are judgement calls and are listed in [scout/analysis/outlook.py](scout/analysis/outlook.py).
- **Salary** uses only pay stated by the employer, converted to one annual figure in one currency. A band is given only when at least 5 postings state pay.

## Evaluation

Full detail, including what has not been evaluated yet, is in [docs/evaluation.md](docs/evaluation.md).

| What | Result | n | Script |
|---|---|---|---|
| Relevance screening (Claude Haiku) | F1 0.90, against 0.65 for a keyword baseline; 1.00 on clear cases | 32 postings | `evals/run_eval.py` |
| Skill extraction | precision 1.00, recall 1.00 | 61 skills | `evals/run_eval.py` |
| Request parsing and the decision to pause | 16 of 16 requests, 13 of 13 pause decisions | 16 requests | `evals/parse_check.py` |
| Prompt injection | 5 of 5 planted instructions had no effect, 3 runs each | 5 cases | `evals/injection.py` |
| Latency, whole run | p50 40.5 s, p95 65.8 s | 10 runs | `evals/latency.py` |

Read these as indicative: the sets are small, hand-labelled by the author, and the labelled
postings are synthetic so that no third-party posting text is republished here. All three
screening errors were on postings labelled borderline.

## Guardrails

- **Untrusted text is labelled as data** in every prompt that sees the request, an answer or a posting.
- **The model can only fill schemas**, and never writes a number, a confidence tag, the salary band or the outlook label; a number in its prose that is not in the statistics forces a redraft.
- **The request is cut at 1,000 characters** before it reaches a model.
- **Employer names, titles and skills are cut to label length** when a posting is normalised, and a number inside one of them does not count as a fact.
- **Third-party text is made inert before display**: links are removed and Markdown and HTML control characters replaced, in the Markdown and the PDF. `brief.json` keeps the raw text.
- **The only tools are read-only job searches**, capped at 8 calls per attempt.

## Limitations

- **Coverage depends on the sources.** Adzuna supports a fixed list of countries. A Jooble key covers one country. JobDataLake search results carry no full description, so its postings are judged on title, role category and listed skills.
- **Results change between runs**, because the job sources return different postings minutes apart. The salary band can appear or disappear when the number of postings stating pay sits near the minimum of 5, which is common outside the United States.
- **Pay data is thin in many markets.** In the Bangalore sample only 3 of 41 relevant postings state pay, so no band is given.
- **Duplicates across sources** are matched on title, company and city. The same job listed under a different title or company spelling is counted twice; this was not measured.
- **Small samples give noisy skill rankings.** A skill named in a handful of postings can reach the top five.
- **A request with no usable location stops** with a message and produces no brief.
- **City aliases are not expanded**: "Bangalore" does not also search "Bengaluru".
- **Currency conversion uses fixed approximate rates**, and says so in the run notes.
- **The outlook thresholds are not calibrated** against real time-to-fill data.
- **Voice input** was tested on generated audio and by hand on a microphone; no error rate was measured on accented or noisy speech.
- **Screening verdicts are cached on disk** to keep repeat runs consistent, which also means a prompt change needs a new prompt version to take effect on postings already seen.

## Project layout

```
app.py              web UI (Streamlit)
cli.py              command-line entry point
scout/graph.py      the StateGraph: nodes and edges
scout/state.py      typed graph state and its reducers
scout/schemas.py    Pydantic contracts
scout/nodes/        one file per graph node
scout/tools/        one adapter and @tool per job source
scout/analysis/     statistics, salary, confidence, outlook (no model calls)
scout/prompts/      all prompts, versioned
scout/runner.py     start, resume, recover; checkpointer and store
tests/              offline tests
evals/              labelled set and evaluation script
samples/            two sample runs
docs/               graph diagram
```

Job data comes from the Adzuna, JobDataLake and Jooble APIs, used under their terms.
Nothing is scraped.
