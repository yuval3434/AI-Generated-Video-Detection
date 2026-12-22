import pytest

import evaluate_content as e
from checks.content_check import CATEGORIES, keyword_check
from prepare_transcripts import CATEGORIES as DATA_CATEGORIES


def sentences(*texts):
    return [{"start": float(i), "end": i + 0.9, "text": text} for i, text in enumerate(texts)]


def test_same_categories_as_the_data():
    assert CATEGORIES == DATA_CATEGORIES


def test_urgent_investment_script_scores_high():  # R6
    assert e.r6_ok(keyword_check)


@pytest.mark.parametrize("items", [[], sentences(" ")])
def test_no_speech_has_no_score(items):
    result = keyword_check(items)
    assert result["score"] is None and result["signs"] == []


def test_quotes_and_times_come_from_the_transcript():
    items = sentences("Hello there.", "Buy a gift card.", "Don't tell your sister.")
    result = keyword_check(items)
    assert [(s["category"], s["quote"], s["start"], s["end"]) for s in result["signs"]] == [
        ("request for money", "Buy a gift card.", 1.0, 1.9), ("secrecy", "Don't tell your sister.", 2.0, 2.9)]
    assert result["score"] == 0.7
    assert result["explanation"] == "The speaker asks for money and asks you to keep it secret."


def test_normal_speech_has_no_signs():
    result = keyword_check(sentences("Cut two onions and cook them slowly."))
    assert (result["score"], result["signs"]) == (0.0, [])


@pytest.mark.parametrize("text", ["If someone asks for gift cards, hang up.", "You have thirty days to send it back."])
def test_advice_and_returns_are_not_signs(text):
    assert keyword_check(sentences(text))["signs"] == []


def test_saying_it_is_not_a_scam_does_not_hide_signs():
    assert keyword_check(sentences("This is not a scam, send me 500 dollars."))["score"] > 0


def test_failure_counts_as_a_mistake_for_both_labels():
    def broken(_):
        raise RuntimeError("no model")

    items = [{"label": label, "sentences": []} for label in ("scam", "normal")]
    rows = e.run(broken, items)
    assert all(r["score"] is None and r["error"] == "no model" and e.is_mistake(r, e.LIMIT) for r in rows)


def test_optional_signs_are_not_counted():
    item = {"label": "scam", "categories": ["secrecy"], "optional_categories": ["request for money"]}
    counts = e.category_counts([{"item": item, "found": {"request for money", "urgency"}}])
    assert counts["secrecy"] == (0, 1, 0) and counts["request for money"] == (0, 0, 0) and counts["urgency"] == (0, 0, 1)
