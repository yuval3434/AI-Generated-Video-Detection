"""The rule that combines the checks into one level."""

from itertools import permutations, product
from pathlib import Path

import pytest
import yaml

from checks.risk import CLEAR, NOT_AVAILABLE, NOT_CHECKED, SIGNS, UNCLEAR, combine, points

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "config.yaml").read_text(encoding="utf-8"))
LIMITS = CONFIG["risk"] | {"fake_from": CONFIG["thresholds"]["fake_above"]}


def item(name, value):
    """value: a score, "failed" or "not_applicable"."""
    if isinstance(value, str):
        return {"name": name, "status": value, "score": None, "reason": f"{name} {value}"}
    return {"name": name, "status": "ok", "score": value, "reason": f"{name} reason"}


def run(**values):
    return combine([item(name, value) for name, value in values.items()], **LIMITS)


def test_limits_are_the_ones_of_the_content_check():
    """Or the page could show "Scam risk: High" under a combined Medium."""
    assert CONFIG["risk"] == {"medium_from": 0.4, "high_from": 0.7}
    assert CONFIG["risk"] == {name: CONFIG["content_check"][name] for name in CONFIG["risk"]}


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
    results = [combine(list(order), **LIMITS) for order in permutations(checks)]
    assert results[0]["level"] == level
    assert all(result == results[0] for result in results)


def test_order_does_not_matter_for_equal_scores():
    checks = [item(name, 0.8) for name in ("face", "voice", "content")]
    assert len({str(combine(list(order), **LIMITS)) for order in permutations(checks)}) == 1


def test_reasons_of_every_check_with_a_score_highest_first():
    assert run(face=0.1, voice=0.5, content=0.9)["reasons"] == ["content reason", "voice reason", "face reason"]
    assert run(face=0.1, content="failed")["reasons"] == ["face reason"]


FAKE_ANSWERS = {0.1: CLEAR, 0.399: CLEAR, 0.4: UNCLEAR, 0.599: UNCLEAR, 0.6: SIGNS, 0.7: SIGNS, "failed": NOT_CHECKED,
                "not_applicable": NOT_CHECKED}
SCAM_ANSWERS = {0.1: CLEAR, 0.399: CLEAR, 0.4: UNCLEAR, 0.699: UNCLEAR, 0.7: SIGNS, "failed": NOT_CHECKED,
                "not_applicable": NOT_CHECKED}


@pytest.mark.parametrize("face, content", list(product(FAKE_ANSWERS, SCAM_ANSWERS)))
def test_the_two_answers_do_not_affect_each_other(face, content):
    result = run(face=face, content=content)
    assert (result["fake"], result["scam"]) == (FAKE_ANSWERS[face], SCAM_ANSWERS[content])
    answers = {result["fake"], result["scam"]}
    assert (result["level"] in ("Medium", "High")) == bool(answers & {SIGNS, UNCLEAR})
    if result["level"] == "Low":
        assert CLEAR in answers


@pytest.mark.parametrize("face, voice, fake", [
    (0.1, 0.1, CLEAR), (0.1, 0.5, UNCLEAR), (0.5, 0.1, UNCLEAR), (0.1, 0.6, SIGNS), (0.9, 0.1, SIGNS),
    (0.9, "failed", SIGNS), ("failed", 0.9, SIGNS), (0.5, "failed", UNCLEAR),
    (0.1, "failed", UNCLEAR), ("failed", 0.1, UNCLEAR),  # half an answer is not "no clear signs"
    (0.1, "not_applicable", CLEAR), ("not_applicable", 0.1, CLEAR),
    ("failed", "failed", NOT_CHECKED), ("not_applicable", "failed", NOT_CHECKED), ("not_applicable", "not_applicable", NOT_CHECKED),
])
def test_is_it_fake_comes_from_face_and_voice(face, voice, fake):
    for content in SCAM_ANSWERS:
        result = run(face=face, voice=voice, content=content)
        assert (result["fake"], result["scam"]) == (fake, SCAM_ANSWERS[content])


FAKE, SCAM = "The person may be fake.", "The speech has scam signs."
FAKE_UNCLEAR, SCAM_UNCLEAR = "It's not clear if the person is fake.", "It's not clear if the speech is a scam."
NO_FAKE, NO_SCAM = "No clear signs that the person is fake.", "No clear scam signs in the speech."
FAKE_MISSING, SCAM_MISSING = "We couldn't check if the person is fake.", "We couldn't check the speech for scam signs."


@pytest.mark.parametrize("face, content, headline", [
    (0.9, 0.9, "The person may be fake, and the speech has scam signs."),
    (0.9, 0.5, f"{FAKE} {SCAM_UNCLEAR}"),
    (0.9, 0.1, f"{FAKE} {NO_SCAM}"),
    (0.9, "failed", f"{FAKE} {SCAM_MISSING}"),
    (0.5, 0.9, f"{SCAM} {FAKE_UNCLEAR}"),
    (0.5, 0.5, f"{FAKE_UNCLEAR} {SCAM_UNCLEAR}"),
    (0.5, 0.1, f"{FAKE_UNCLEAR} {NO_SCAM}"),
    (0.5, "failed", f"{FAKE_UNCLEAR} {SCAM_MISSING}"),
    (0.1, 0.9, f"{SCAM} {NO_FAKE}"),
    (0.1, 0.5, f"{SCAM_UNCLEAR} {NO_FAKE}"),
    (0.1, 0.1, f"{NO_FAKE} {NO_SCAM}"),
    (0.1, "failed", f"{NO_FAKE} {SCAM_MISSING}"),
    ("failed", 0.9, f"{SCAM} {FAKE_MISSING}"),
    ("failed", 0.5, f"{SCAM_UNCLEAR} {FAKE_MISSING}"),
    ("failed", 0.1, f"{NO_SCAM} {FAKE_MISSING}"),
    ("failed", "failed", "We couldn't check the person or the speech."),
])
def test_headline_of_every_combination(face, content, headline):
    assert run(face=face, content=content)["headline"] == headline
    assert run(voice=face, content=content)["headline"] == headline
    if "failed" in (face, content):  # the headline is the same for a check that had nothing to check
        values = {"face": face, "content": content}
        skipped = {name: "not_applicable" if value == "failed" else value for name, value in values.items()}
        assert run(**skipped)["headline"] == headline


def test_an_empty_list_has_no_answers():
    result = run()
    assert (result["fake"], result["scam"]) == (NOT_CHECKED, NOT_CHECKED)


def rows(result):
    assert [row["name"] for row in result["rows"]] == ["Face", "Voice", "Content"]
    return [(row["score"], row["text"]) for row in result["rows"]]


def test_one_row_per_check():
    assert rows(run(face=0.5, voice=0.65, content=0.1)) == [(50, UNCLEAR), (65, SIGNS), (10, CLEAR)]
    assert rows(run(content=0.65, face=0.6)) == [(60, SIGNS), (None, NOT_AVAILABLE), (65, UNCLEAR)]


def test_a_row_without_a_score_has_the_reason_and_never_zero():
    assert rows(run(face="not_applicable", voice="failed", content="failed")) == [
        (None, "face not_applicable"), (None, "voice failed"), (None, "content failed")]
    assert rows(run(face=0.0, content=0.0))[0] == (0, CLEAR)  # a real 0 is still a score
    result = run(face=0.1, content=0.1)
    assert rows(result)[1] == (None, NOT_AVAILABLE) and result["level"] == "Low"  # the absent voice check is not a failure


@pytest.mark.parametrize("values, level, score", [
    ({"face": 0.1, "content": 0.95}, "High", 95), ({"face": 0.91, "voice": 0.3, "content": 0.05}, "High", 91),
    ({"face": 0.696, "content": 0.1}, "Medium", 69), ({"face": 0.7, "content": 0.1}, "High", 70),
    ({"face": 0.3999, "content": 0.1}, "Low", 39), ({"face": 0.4, "content": 0.1}, "Medium", 40),
    ({"face": 0.8, "content": "failed"}, "High", 80), ({"face": "not_applicable", "content": 0.2}, "Low", 20),
    ({"face": 0.1, "content": "failed"}, None, None), ({"face": "failed", "content": "failed"}, None, None), ({}, None, None),
])
def test_final_score_is_the_highest_one_rounded_down(values, level, score):
    result = run(**values)
    assert (result["level"], result["score"]) == (level, score)


def test_points():
    assert [points(i / 100) for i in range(101)] == list(range(101))  # 0.29 * 100 is 28.999999999999996
    assert [points(s) for s in (0.696, 0.6999999999999999, 0.999, 1e-7, 1.0)] == [69, 69, 99, 0, 100]


def test_the_number_never_contradicts_the_level():
    for i in range(10001):
        result = run(face=i / 10000)
        assert result["level"] == ("High" if result["score"] >= 70 else "Medium" if result["score"] >= 40 else "Low")


@pytest.mark.parametrize("score", [None, float("nan"), -0.1, 1.1])
def test_ok_without_a_valid_score_is_never_low(score):
    broken = item("content", 0.1) | {"score": score}
    result = combine([item("face", 0.1), broken], **LIMITS)
    assert result["level"] is None and result["score"] is None and result["rows"][2]["score"] is None


def test_input_is_not_changed_and_no_state_is_kept():
    checks = [item("face", 0.1), item("content", "failed")]
    before = [dict(check) for check in checks]
    first = combine(checks, **LIMITS)
    assert combine([item("face", 0.9)], **LIMITS)["level"] == "High"
    assert checks == before and combine(checks, **LIMITS) == first
