import evaluate_signs as e


def test_table_counts_before_and_after():
    items = {"a": {"label": "scam", "categories": ["urgency"], "optional_categories": ["secrecy"]},
             "b": {"label": "normal", "categories": None, "optional_categories": None}}
    signs = [{"id": "a", "category": "urgency", "supports": True, "kept": True}, {"id": "a", "category": "urgency", "supports": False, "kept": False},
             {"id": "a", "category": "secrecy", "supports": True, "kept": False}, {"id": "b", "category": "urgency", "supports": False, "kept": True}]
    lines = [line.split() for line in e.table(signs, items).splitlines()]
    assert lines[3] == ["urgency", "before", "1/3", "33%", "1/1", "100%", "1/1", "100%", "1/1", "100%"]
    assert lines[4] == ["after", "1/2", "50%", "1/1", "100%", "1/1", "100%", "1/1", "100%"]
    assert lines[6] == ["after", "0/0", "0/1", "0%", "0/0", "0/0"]


def test_labels_match_the_dev_sets():
    items = {i["id"] for name in ("dev", "dev_hard") for i in e.load(e.DATA / f"{name}.jsonl")}
    labels = e.load(e.DATA / "sign_labels.jsonl")
    assert {s["id"] for s in labels} <= items and {s["category"] for s in labels} <= set(e.CATEGORIES)
