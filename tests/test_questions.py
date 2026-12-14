"""Code, not the model, guarantees that every question shown is well formed."""

from cli import parse_answer
from scout.nodes.write_questions import finalise_questions
from scout.schemas import ANY_VALUE


def good(slot="seniority", **overrides):
    base = {"slot": slot, "text": "What level?", "answer_type": "single", "max_select": 1,
            "options": [{"label": "Mid", "value": "mid"}, {"label": "Senior", "value": "senior"}],
            "recommended": "mid", "reason": "Pay differs."}
    return {**base, **overrides}


def test_any_option_is_always_added_and_recommendation_kept_for_refining():
    [question] = finalise_questions([good()], ["seniority"])
    assert question["options"][-1]["value"] == ANY_VALUE
    assert question["recommended"] == "mid"


def test_no_recommendation_on_blocking_questions():
    [question] = finalise_questions([good(slot="role_family")], ["role_family"])
    assert question["recommended"] is None


def test_invalid_or_missing_questions_fall_back_to_fixed_ones():
    too_few = good(options=[{"label": "Only", "value": "only"}])
    wrong_slot = good(slot="domain")
    final = finalise_questions([too_few, wrong_slot], ["seniority", "employment_type"])
    assert [q["slot"] for q in final] == ["seniority", "employment_type"]
    assert final[0]["text"] == "What experience level are you hiring for?"  # the fixed fallback
    assert all(q["options"][-1]["value"] == ANY_VALUE for q in final)


def test_extra_and_duplicate_questions_are_dropped():
    final = finalise_questions([good(), good(text="Again?"), good(slot="domain")], ["seniority"])
    assert len(final) == 1 and final[0]["text"] == "What level?"


def test_specialisation_becomes_free_text_when_discipline_is_unknown():
    final = finalise_questions([good(slot="specialisation", answer_type="multi")], ["role_family", "specialisation"])
    assert final[1]["answer_type"] == "text" and final[1]["options"] == []


def test_cli_answer_parsing():
    question = finalise_questions([good(slot="must_have_skills", answer_type="multi")], ["must_have_skills"])[0]
    assert parse_answer(question, "1, 2") == {"selected": ["mid", "senior"], "text": ""}
    assert parse_answer(question, "2, kubernetes") == {"selected": ["senior"], "text": "kubernetes"}
    assert parse_answer(question, "") == {"selected": [], "text": ""}
