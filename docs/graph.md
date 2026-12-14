# The graph

Solid arrows always happen. Dashed arrows are conditional edges: a small Python
function decides which way to go. The two orange nodes are the pauses.

```mermaid
flowchart TD
    START([Hiring request]) --> parse[parse_request<br/>Sonnet: fill the request schema]
    parse --> recall[recall_preferences<br/>Store: remembered currency]
    recall --> probe[probe<br/>one search to size the market]
    probe --> gaps{detect_gaps<br/>code: what is unclear?}

    gaps -. clear .-> criteria
    gaps -. up to 3 gaps .-> questions[write_questions<br/>Sonnet: options from real postings]
    questions --> clarify[/clarify<br/>PAUSE 1: interrupt/]
    clarify --> criteria[build_criteria<br/>answers become search criteria]

    criteria -. no usable location .-> STOP([Stop with a message])
    criteria -. ok .-> plan[plan<br/>Sonnet: title variants and keywords]

    plan -. something was assumed .-> approve[/approve_plan<br/>PAUSE 2, only if needed: interrupt/]
    plan -. default .-> fetch
    approve --> fetch

    fetch[fetch<br/>Sonnet with job tools bound] -. tool call .-> tools[run_tools<br/>Adzuna, JobDataLake, Jooble<br/>dedupe, circuit breaker]
    tools -. budget left .-> fetch
    fetch -. done .-> screen
    tools -. budget used .-> screen

    screen{screen<br/>Haiku: is each posting relevant?}
    screen -. too few, retries left .-> relax[relax<br/>widen area, dates, criteria]
    relax --> fetch
    screen -. enough, or 2 retries used .-> extract[extract_batch x N<br/>Haiku, parallel via Send]
    screen -. nothing relevant .-> merge

    extract --> merge[merge_skills<br/>Haiku: merge name variants]
    merge --> aggregate[aggregate<br/>code: every number]
    aggregate --> write[write_brief<br/>Sonnet: prose only]
    write --> checks{run_checks<br/>code: every number in the data?}
    checks -. a number is not in the data, first draft .-> write
    checks -. passed, or second draft .-> finalise[finalise<br/>JSON + Markdown]
    finalise --> END([Brief])

    classDef pause fill:#ffe2c2,stroke:#c46a00,color:#000
    class clarify,approve pause
```

To print the graph exactly as LangGraph compiled it:

```
uv run python -m scout.graph
```
