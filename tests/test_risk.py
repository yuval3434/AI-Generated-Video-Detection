"""The rule that combines the checks into one level."""

from itertools import permutations
from pathlib import Path

import pytest
import yaml

from checks.risk import combine

RULE_A = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))["risk"]
RULE_B = RULE_A | {"face": {"unclear_from": 0.4, "medium_from": 0.6, "high_from": 0.7}}
NOTE = "The face check was not conclusive."


def item(name, value):
    """value: a score, "failed" or "not_applicable"."""
    if isinstance(value, str):
        return {"name": name, "status": value, "score": None, "reason": f"{name} {value}"}
    return {"name": name, "status": "ok", "score": value, "reason": f"{name} reason"}


def run(limits=RULE_A, **values):
    return combine([item(name, value) for name, value in values.items()], limits)


@pytest.mark.parametrize("values, level", [
    ({"face": 0.1, "content": 0.2}, "Low"),
    ({"face": 0.399, "content": 0.399}, "Low"),
    ({"face": 0.4, "content": 0.1}, "Medium"),
    ({"face": 0.1, "content": 0.4}, "Medium"),
    ({"face": 0.699, "content": 0.699}, "Medium"),
    ({"face": 0.7, "content": 0.1}, "High"),
    ({"face": 0.0, "content": 0.7}, "High"),
    ({"face": 0.5, "content": 0.9}, "High"),
    ({"face": 0.1, "voice": 0.1, "content": 0.1}, "Low"),
    ({"face": 0.1, "voice": 0.4, "content": 0.1}, "Medium"),
    ({"face": 0.1, "voice": 0.7, "content": 0.1}, "High"),
    ({"face": "not_applicable", "content": 0.1}, "Low"),
    ({"face": "not_applicable", "content": 0.7}, "High"),
    ({"face": 0.5, "content": "not_applicable"}, "Medium"),
    ({"face": 0.1, "content": "failed"}, None),
    ({"face": 0.4, "content": "failed"}, "Medium"),
    ({"face": "failed", "content": 0.7}, "High"),
    ({"face": 0.1, "voice": 0.1, "content": "failed"}, None),
    ({"face": "not_applicable", "voice": "failed", "content": 0.1}, None),
    ({"face": "not_applicable", "content": "not_applicable"}, None),
    ({"face": "failed", "content": "failed"}, None),
    ({"face": "failed", "voice": "failed", "content": "failed"}, None),
    ({}, None),
])
def test_level_in_any_order(values, level):
    checks = [item(name, value) for name, value in values.items()]
    results = [combine(list(order), RULE_A) for order in permutations(checks)]
    assert results[0]["level"] == level
    assert all(result == results[0] for result in results)


def test_order_does_not_matter_for_equal_scores():
    checks = [item(name, 0.8) for name in ("face", "voice", "content")]
    assert len({str(combine(list(order), RULE_A)) for order in permutations(checks)}) == 1


def test_medium_and_high_give_only_the_reasons_that_raised_the_level():
    assert run(face=0.1, voice=0.5, content=0.9)["reasons"] == ["content reason", "voice reason"]


def test_low_and_no_level_give_all_the_reasons():
    assert run(face=0.1, content=0.2)["reasons"] == ["content reason", "face reason"]
    assert run(face=0.1, content="failed")["reasons"] == ["face reason"]


def test_missing_says_what_and_why():
    result = run(face="not_applicable", content="failed")
    assert result["missing"] == ["Content check: content failed", "Face check: face not_applicable"]
    assert run(face=0.1, content=0.1)["missing"] == []  # the voice check is absent, that is not a failure


@pytest.mark.parametrize("score", [None, float("nan"), -0.1, 1.1])
def test_ok_without_a_valid_score_is_never_low(score):
    broken = item("content", 0.1) | {"score": score}
    result = combine([item("face", 0.1), broken], RULE_A)
    assert result["level"] is None and result["missing"]


@pytest.mark.parametrize("face, level, notes", [
    (0.399, "Low", []), (0.4, "Low", [NOTE]), (0.599, "Low", [NOTE]), (0.6, "Medium", []), (0.7, "High", [])])
def test_unclear_face(face, level, notes):
    result = run(RULE_B, face=face, content=0.1)
    assert (result["level"], result["notes"]) == (level, notes)
    assert ("face reason" in result["reasons"]) == (not notes)


def test_unclear_face_with_other_checks():
    result = run(RULE_B, face=0.5, content=0.9)
    assert (result["level"], result["reasons"], result["notes"]) == ("High", ["content reason"], [NOTE])
    assert run(RULE_B, face=0.5, content="failed")["level"] is None
    assert run(RULE_B, face=0.1, content=0.4)["level"] == "Medium"  # only the face limit is different


def test_input_is_not_changed_and_no_state_is_kept():
    checks = [item("face", 0.1), item("content", "failed")]
    before = [dict(check) for check in checks]
    first = combine(checks, RULE_A)
    assert combine([item("face", 0.9)], RULE_A)["level"] == "High"
    assert checks == before and combine(checks, RULE_A) == first
