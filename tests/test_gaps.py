"""Gap detection is plain code, so the pause decision is tested without a model."""

from scout.nodes.detect_gaps import find_gaps


def request(**overrides):
    base = dict(role_title="Data Analyst", role_family="data analysis", is_umbrella_title=False,
                location="Bangalore", country_code="in", location_is_ambiguous=False,
                specialisation=None, seniority=None, must_have_skills=[], employment_type=None, domain=None)
    return {**base, **overrides}


def test_clear_request_never_pauses():
    assert find_gaps(request()) == []
    assert find_gaps(request(), probe_count=5000) == []


def test_ambiguous_role_and_location_are_blocking():
    gaps = find_gaps(request(role_title="Engineer", role_family=None, is_umbrella_title=True,
                             location="Texas", country_code="us", location_is_ambiguous=True))
    assert gaps == ["role_family", "location_scope", "specialisation"]


def test_missing_location_is_blocking_even_for_a_specific_title():
    assert find_gaps(request(location=None, country_code=None)) == ["location_scope"]


def test_umbrella_title_asks_refining_questions_by_market_size():
    umbrella = request(role_title="Software Engineer", role_family="software engineering", is_umbrella_title=True)
    assert find_gaps(umbrella) == ["specialisation", "seniority"]  # unknown size = moderate
    assert find_gaps(umbrella, probe_count=2000) == ["specialisation", "seniority", "must_have_skills"]
    assert find_gaps(umbrella, probe_count=20) == []  # tiny market: do not narrow


def test_one_liner_that_fills_the_slots_removes_the_pause():
    filled = request(role_title="Software Engineer", role_family="software engineering", is_umbrella_title=True,
                     specialisation="backend", seniority="senior")
    assert find_gaps(filled) == []


def test_never_more_than_three_questions():
    worst = request(role_title="Engineer", role_family=None, is_umbrella_title=True,
                    location=None, country_code=None, location_is_ambiguous=True)
    assert len(find_gaps(worst, probe_count=9999)) == 3
