"""The numbers in a brief come from this code, so it is tested directly."""

from datetime import datetime, timezone

from scout.analysis import confidence, salary
from scout.analysis.outlook import hiring_outlook
from scout.analysis.skills import count_skills
from scout.analysis.stats import compute_stats

NOW = datetime(2026, 12, 12, tzinfo=timezone.utc)


def posting(i, **overrides):
    base = {"key": f"k{i}", "title": "Data Analyst", "company": f"Co {i % 3}",
            "posted_at": "2026-12-10T00:00:00Z", "salary_min": 90_000, "salary_max": 110_000,
            "salary_currency": "USD", "salary_period": "year", "salary_is_predicted": False}
    return {**base, **overrides}


def test_salary_is_annualised_and_midpointed():
    assert salary.annual_salary(posting(1), "USD") == (100_000, "stated")
    hourly = posting(2, salary_min=40, salary_max=60, salary_period="hour")
    assert salary.annual_salary(hourly, "USD") == (50 * 2080, "stated")
    monthly = posting(3, salary_min=5_000, salary_max=None, salary_period="month")
    assert salary.annual_salary(monthly, "USD") == (60_000, "stated")


def test_predicted_missing_and_implausible_salaries_are_excluded():
    assert salary.annual_salary(posting(1, salary_is_predicted=True), "USD") == (None, "predicted")
    assert salary.annual_salary(posting(1, salary_min=None, salary_max=None), "USD") == (None, "missing")
    # an hourly rate mislabelled as annual
    assert salary.annual_salary(posting(1, salary_min=45, salary_max=55), "USD") == (None, "implausible")


def test_other_currencies_are_converted():
    value, status = salary.annual_salary(posting(1, salary_currency="GBP"), "USD")
    assert status == "stated" and round(value) == 127_000


def test_percentiles():
    values = [10.0, 20.0, 30.0, 40.0, 50.0]
    assert salary.percentile(values, 0.5) == 30 and salary.percentile(values, 0.25) == 20


def test_skills_count_once_per_posting_and_merge_variants():
    extractions = [
        {"key": "a", "skills": ["Postgres", "PostgreSQL", "sql"]},  # two spellings, one posting
        {"key": "b", "skills": ["postgresql", "Tableu"]},
    ]
    counts = count_skills(extractions, {"tableu": "Tableau"})
    assert counts["PostgreSQL"] == 2 and counts["SQL"] == 1 and counts["Tableau"] == 1


def test_confidence_thresholds():
    assert confidence.tag(50)[0] == "High"
    assert confidence.tag(50, consistent=False, mixed_reason="the pay range is wide")[0] == "Medium"
    assert confidence.tag(49)[0] == "Medium" and confidence.tag(15)[0] == "Medium"
    assert confidence.tag(14)[0] == "Low" and confidence.tag(0)[0] == "Low"


def test_outlook_labels():
    quiet = hiring_outlook(20, None, 8, 5, 0, False)
    busy = hiring_outlook(100, 300, 45, 6, 0, False)
    scarce = hiring_outlook(100, 900, 60, 25, 1, True)
    assert (quiet["label"], busy["label"], scarce["label"]) == ("Favourable", "Competitive", "Hard to fill")


def stats_for(postings, extractions=None, **kw):
    args = dict(fetched=len(postings) + 5, market_total=None, currency="USD", specified_skills=[],
                retries_used=0, narrowed=False, now=NOW)
    return compute_stats(postings, extractions or [], {}, **{**args, **kw})


def test_stats_demand_and_pay():
    postings = [posting(i, salary_min=80_000 + i * 10_000, salary_max=80_000 + i * 10_000) for i in range(9)]
    postings.append(posting(9, salary_is_predicted=True))
    postings.append(posting(10, posted_at="2026-11-20T00:00:00Z", salary_min=None, salary_max=None))
    stats = stats_for(postings)
    assert stats["counts"] == {"fetched": 16, "relevant": 11, "analysed": 0}
    demand = stats["demand"]
    assert demand["posted_last_7_days_pct"] == 91 and demand["median_age_days"] == 2
    assert demand["distinct_employers"] == 3 and demand["top_employers"][0]["postings"] == 4
    pay = stats["compensation"]
    assert pay["postings_with_stated_pay"] == 9 and pay["stated_pay_share_pct"] == 82
    assert pay["postings_with_estimated_pay_only"] == 1 and pay["postings_without_pay"] == 1
    assert (pay["median"], pay["middle_50_low"], pay["middle_50_high"]) == (120_000, 100_000, 140_000)


def test_too_few_salaries_gives_no_range():
    pay = stats_for([posting(i) for i in range(4)])["compensation"]
    assert pay["enough_data_for_a_range"] is False and pay["median"] is None


def test_user_specified_skills_are_kept_out_of_the_ranking():
    postings = [posting(i) for i in range(3)]
    extractions = [{"key": f"k{i}", "skills": ["Java", "AWS"], "seniority": "mid", "work_mode": "unknown"} for i in range(3)]
    extractions.append(extractions[0])  # a re-run batch must not double count
    skills = stats_for(postings, extractions, specified_skills=["java"])["skills"]
    assert skills["top_skills"] == [{"skill": "AWS", "postings": 3, "share_pct": 100}]
    assert skills["specified_by_user"] == ["Java"]


def test_empty_market_does_not_crash():
    stats = stats_for([])
    assert stats["counts"]["relevant"] == 0 and stats["outlook"]["label"] == "Favourable"
