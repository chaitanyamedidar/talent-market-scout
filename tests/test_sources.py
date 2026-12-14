"""Multiple job sources: adapters, salary text, cross-source dedupe, failure isolation."""

from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from conftest import raw_posting
from scout.analysis.salary import annual_salary
from scout.analysis.salary_text import parse_salary_text
from scout.config import settings
from scout.runner import Runner
from scout.state import merge_postings
from scout.tools import jooble, registry
from scout.tools.http import SourceError


def test_salary_text_parsing():
    assert parse_salary_text("$50,000 - $70,000") == {
        "salary_min": 50000, "salary_max": 70000, "salary_currency": "USD", "salary_period": "year"}
    assert parse_salary_text("$25 - $30 per hour")["salary_period"] == "hour"
    assert parse_salary_text("$28")["salary_period"] == "hour"  # too small to be annual
    assert parse_salary_text("£45k a year") == {
        "salary_min": 45000, "salary_max": 45000, "salary_currency": "GBP", "salary_period": "year"}
    assert parse_salary_text("₹50,000 per month")["salary_period"] == "month"
    assert parse_salary_text("INR 8,00,000 - 12,00,000 per annum")["salary_max"] == 1200000
    assert parse_salary_text("17,600 UAH")["salary_currency"] == "UAH"
    assert parse_salary_text("Competitive") is None and parse_salary_text("") is None
    assert parse_salary_text("60000", "USD")["salary_currency"] == "USD"  # falls back to the country's currency


def test_parsed_hourly_salary_is_annualised():
    posting = {**parse_salary_text("$25 - $35 per hour"), "salary_is_predicted": False}
    assert annual_salary(posting, "USD") == (30 * 2080, "stated")


def jooble_job(i, updated=None, **overrides):
    updated = updated or (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
    base = {"id": 9000 + i, "title": "<b>Data</b> Analyst", "location": "Austin, TX", "snippet": "Uses&nbsp;<b>SQL</b> daily.",
            "salary": "$70,000 - $90,000", "source": "x", "type": "Full-time", "link": f"https://j.test/{i}",
            "company": f"Company {i}", "updated": updated}
    return {**base, **overrides}


def test_jooble_adapter_maps_fields_and_drops_old_postings(monkeypatch):
    monkeypatch.setattr(settings, "jooble_keys", {"us": "secret-key"})
    seen = {}
    def fake_post(source, url, body, cache_id):
        seen.update(url=url, body=body, cache_id=cache_id)
        old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
        return {"totalCount": 77, "jobs": [jooble_job(1), jooble_job(2, updated=old), {"id": 3}]}
    monkeypatch.setattr(jooble, "post_json", fake_post)

    result = jooble.search_jooble.invoke({"title": "Data Analyst", "location": "Austin", "country_code": "US", "keywords": "sql"})
    assert result["ok"] and result["total_available"] == 77
    assert seen["url"] == "https://jooble.org/api/secret-key" and "secret-key" not in seen["cache_id"]
    assert seen["body"] == {"keywords": "Data Analyst sql", "location": "Austin", "page": 1, "ResultOnPage": 50}
    [posting] = result["postings"]  # the 200-day-old one and the empty one are dropped
    assert posting["title"] == "Data Analyst" and posting["description"] == "Uses SQL daily."
    assert (posting["city"], posting["region"]) == ("Austin", "TX")
    assert (posting["salary_min"], posting["salary_max"], posting["salary_currency"]) == (70000, 90000, "USD")
    assert posting["source"] == "jooble" and posting["salary_is_predicted"] is False


def test_jooble_is_only_offered_where_a_key_exists(monkeypatch):
    monkeypatch.setattr(settings, "adzuna_app_id", "id"); monkeypatch.setattr(settings, "adzuna_app_key", "key")
    monkeypatch.setattr(settings, "jooble_keys", {"us": "k"})
    monkeypatch.setattr(settings, "jobdatalake_api_key", "")
    assert registry.available_sources("us") == ["adzuna", "jooble"]
    assert registry.available_sources("in") == ["adzuna"]   # no Jooble key for India
    assert registry.available_sources("jp") == []           # neither source covers Japan
    result = jooble.search_jooble.invoke({"title": "x", "location": "Pune", "country_code": "in"})
    assert result["error_kind"] == "unsupported_country"


def test_the_same_job_from_two_sources_is_merged_into_the_richer_record():
    adzuna = {"key": "data analyst|acme|austin", "source": "adzuna", "title": "Data Analyst", "description": "Short.",
              "salary_min": 80000, "salary_max": 90000, "salary_is_predicted": True, "url": None}
    jooble_copy = {"key": "data analyst|acme|austin", "source": "jooble", "title": "Data Analyst",
                   "description": "A much longer description of the job.", "salary_min": 70000, "salary_max": 95000,
                   "salary_currency": "USD", "salary_period": "year", "salary_is_predicted": False, "url": "https://j.test/1"}
    merged = merge_postings({adzuna["key"]: adzuna}, {jooble_copy["key"]: jooble_copy})
    assert len(merged) == 1
    record = merged["data analyst|acme|austin"]
    assert record["description"].startswith("A much longer")       # longer description wins
    assert (record["salary_min"], record["salary_is_predicted"]) == (70000, False)  # stated pay beats an estimate
    assert record["url"] == "https://j.test/1" and record["source"] == "adzuna"     # gaps filled, origin kept


class TwoSourceModel:
    """Calls both sources in one turn, then stops."""
    def __init__(self): self.turn = 0
    def invoke(self, messages):
        self.turn += 1
        if self.turn > 1:
            return AIMessage(content="Done.")
        args = {"title": "Data Analyst", "location": "Bangalore", "country_code": "in"}
        return AIMessage(content="", tool_calls=[
            {"name": "search_adzuna", "id": "a1", "args": args}, {"name": "search_jooble", "id": "j1", "args": args},
            {"name": "search_jooble", "id": "j2", "args": {**args, "page": 2}}])


def test_one_source_failing_does_not_stop_the_other(fakes, monkeypatch):
    monkeypatch.setattr(settings, "jooble_keys", {"in": "k"})
    def jooble_down(source, url, body, cache_id):
        raise SourceError(source, "rate_limited", "jooble rate limit reached")
    monkeypatch.setattr(jooble, "post_json", jooble_down)
    fakes["http"] = lambda source, url, params: {"count": 40, "results": [raw_posting(i) for i in range(8)]}
    fakes["tool_model"] = TwoSourceModel()

    state = Runner(MemorySaver()).start("Data Analyst, Bangalore").state
    assert state["plan"]["sources"] == ["adzuna", "jooble"]
    assert state["source_status"]["jooble"]["open"] is True and "adzuna" not in state["source_status"]
    report = state["source_report"]
    assert report["adzuna"] == {"calls": 1, "postings": 8, "errors": []}
    # Calls requested in the same turn run side by side, so both Jooble calls went out
    # and failed; the breaker then keeps Jooble out of every later turn.
    assert report["jooble"] == {"calls": 2, "postings": 0, "errors": ["rate_limited", "rate_limited"]}
    notes = state["brief"]["run_notes"]
    assert notes["postings_relevant"] == 8 and any("jooble became unavailable" in i for i in notes["issues"])


# --- JobDataLake -----------------------------------------------------------

from scout.nodes import extract
from scout.tools import jobdatalake


def lake_job(i, **overrides):
    base = {"title": "Senior Backend Engineer", "company_name": f"Company {i}", "domain_name": "c.test",
            "posted_at": 1775520869, "locations": ["Remote", "Austin, TX"], "countries": ["US"],
            "remote_type": "hybrid", "job_function": "eng", "seniority": ["Senior"],
            "salary_min_usd": 180, "salary_max_usd": 250, "required_skills": ["Python", "AWS"],
            "employment_type": "full_time", "url": f"https://c.test/{i}", "job_handle": f"c-{i}"}
    return {**base, **overrides}


def test_jobdatalake_adapter_maps_fields(monkeypatch):
    monkeypatch.setattr(settings, "jobdatalake_api_key", "secret-key")
    seen = {}
    def fake_request(source, method, url, params=None, headers=None, **_):
        seen.update(method=method, url=url, params=params, headers=headers)
        return {"found": 3800, "page": 1, "per_page": 100, "jobs": [
            lake_job(1), lake_job(2, salary_min_usd=None, salary_max_usd=None, required_skills=[], locations=[]), {"title": ""}]}
    monkeypatch.setattr(jobdatalake, "request_json", fake_request)

    result = jobdatalake.search_jobdatalake.invoke(
        {"title": "Backend Engineer", "location": "Austin, Texas", "country_code": "us", "employment_type": "permanent"})
    assert result["ok"] and result["total_available"] == 3800 and len(result["postings"]) == 2
    assert seen["headers"] == {"X-API-Key": "secret-key"} and "secret-key" not in str(seen["params"])
    params = seen["params"]
    assert (params["q"], params["countries"], params["location"], params["per_page"]) == ("Backend Engineer", "US", "Austin", 100)
    assert params["employment_type"] == "full_time" and params["posted_after"] > 1e12  # milliseconds

    full, bare = result["postings"]
    assert (full["city"], full["region"]) == ("Austin", "TX")           # the searched place, not "Remote"
    assert (full["salary_min"], full["salary_max"], full["salary_currency"], full["salary_period"]) == (180000, 250000, "USD", "year")
    assert full["skills"] == ["Python", "AWS"] and "Required skills: Python, AWS." in full["description"]
    assert full["posted_at"].startswith("2026-04-0") and full["employment_type"] == "permanent"
    assert jobdatalake._pick_location(["Austin Domain 11 - HomeAway, United States"], "Austin, Texas", "us") == ("Austin", None)
    assert jobdatalake._pick_location(["Bangalore, IN"], "Bangalore", "in") == ("Bangalore", None)
    assert jobdatalake._pick_location(["Pune, IN"], "", "in") == ("Pune", None)
    assert bare["salary_min"] is None and bare["salary_currency"] is None and bare["skills"] == [] and bare["city"] is None


def test_jobdatalake_out_of_credits_is_a_clean_error(monkeypatch):
    monkeypatch.setattr(settings, "jobdatalake_api_key", "k")
    def no_credits(source, method, url, **_):
        raise SourceError(source, "quota", "jobdatalake account is out of credits (HTTP 402)")
    monkeypatch.setattr(jobdatalake, "request_json", no_credits)
    result = jobdatalake.search_jobdatalake.invoke({"title": "x", "location": "", "country_code": "us"})
    assert (result["ok"], result["error_kind"], result["postings"]) == (False, "quota", [])
    monkeypatch.setattr(settings, "jobdatalake_api_key", "")
    assert jobdatalake.search_jobdatalake.invoke({"title": "x", "location": "", "country_code": "us"})["error_kind"] == "auth"


def test_jobdatalake_is_offered_for_any_country_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "adzuna_app_id", "id"); monkeypatch.setattr(settings, "adzuna_app_key", "key")
    monkeypatch.setattr(settings, "jooble_keys", {})
    monkeypatch.setattr(settings, "jobdatalake_api_key", "k")
    assert registry.available_sources("in") == ["adzuna", "jobdatalake"]
    assert registry.available_sources("jp") == ["jobdatalake"]
    assert [t.name for t in registry.tools_for(["adzuna", "jobdatalake"])] == ["search_adzuna", "search_jobdatalake"]


def test_source_skills_are_kept_even_when_the_model_fails(monkeypatch):
    batch = [{"key": "a", "title": "Engineer", "description": "", "skills": ["Python", "AWS"]},
             {"key": "b", "title": "Engineer", "description": "Some text.", "skills": []}]
    def broken(*args, **kwargs):
        raise extract.llm.StructuredOutputError("bad output")
    monkeypatch.setattr(extract.llm, "structured", broken)
    update = extract.extract_batch({"batch": batch})
    assert [(e["key"], e["skills"]) for e in update["extractions"]] == [("a", ["Python", "AWS"])]
    assert len(update["issues"]) == 1


def test_source_skills_survive_a_cross_source_merge():
    adzuna = {"key": "k", "source": "adzuna", "description": "A long Adzuna snippet about the job.", "skills": []}
    lake = {"key": "k", "source": "jobdatalake", "description": "Required skills: SQL.", "skills": ["SQL"]}
    assert merge_postings({"k": adzuna}, {"k": lake})["k"]["skills"] == ["SQL"]
    assert merge_postings({"k": lake}, {"k": adzuna})["k"]["skills"] == ["SQL"]
