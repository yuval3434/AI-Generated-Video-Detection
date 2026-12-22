import csv

import pytest

import prepare_transcripts as p

ROW = {"id": "blind-01", "label": "scam", "type": "romance", "core": "no", "hard": "no", "channel": "video",
       "style": "asr", "source": "own", "categories": "request for money; secrecy", "optional_categories": "urgency",
       "text": "um send me money | dont tell anyone"}


def write_csv(path, *rows):
    with open(path, "w", encoding="utf-8-sig", newline="") as f:  # like Excel
        writer = csv.DictWriter(f, p.FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_build_adds_times_and_splits_at_pauses(tmp_path):
    p.build(write_csv(tmp_path / "in.csv", ROW), tmp_path / "out.jsonl")
    [item] = p.load(tmp_path / "out.jsonl")
    assert item["categories"] == ["request for money", "secrecy"] and item["hard"] is False
    assert item["optional_categories"] == ["urgency"]
    assert item["sentences"] == [{"start": 0.0, "end": 1.6, "text": "um send me money"},
                                 {"start": 2.8, "end": 4.0, "text": "dont tell anyone"}]


@pytest.mark.parametrize("change", [
    {"label": "fraud"}, {"type": "lottery"}, {"categories": ""}, {"categories": "money"}, {"hard": "yes"}, {"text": ""},
    {"style": "messy"}, {"source": ""}, {"text": "word " * 200}, {"label": "normal", "type": "charity", "hard": "no"},
    {"channel": "phone"}, {"core": "yes"}, {"optional_categories": "secrecy"},
])
def test_build_rejects_bad_rows_and_writes_nothing(tmp_path, change):
    with pytest.raises(ValueError):
        p.build(write_csv(tmp_path / "in.csv", ROW | change), tmp_path / "out.jsonl")
    assert not (tmp_path / "out.jsonl").exists()


def test_near_copies_are_found():
    def item(id_, text):
        return {"id": id_, "sentences": [{"text": text}]}

    items = [item("a", "send me the money before five o'clock today"), item("b", "Send me the money before six o'clock today."),
             item("c", "cut two onions and cook them slowly")]
    assert p.near_copies(items) == ["a and b are near copies"]


def test_committed_sets_are_valid():
    sets = {name: p.load(p.DATA / f"{name}.jsonl") for name in p.COUNTS}
    everything = [i for items in sets.values() for i in items]
    assert p.check_items(everything) == [] and p.near_copies(everything) == []
    assert all(score < p.MAX_BIAS for items in sets.values() for score in p.bias(items).values())
    assert [problem for name, items in sets.items() for problem in p.check_counts(name, items)] == []
