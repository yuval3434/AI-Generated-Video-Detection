import csv

import pytest

import evaluate

#           label, prob   (thresholds fixed below: real < 0.4, fake > 0.6, binary 0.5)
ROWS = [(0, 0.1), (0, 0.3), (0, 0.5), (0, 0.9),      # real: real, real, uncertain, false alarm
        (1, 0.95), (1, 0.7), (1, 0.45), (1, 0.2),    # fake: fake, fake, uncertain, missed
        (1, None)]                                   # no face


@pytest.fixture
def fake_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate, "REAL_BELOW", 0.4)
    monkeypatch.setattr(evaluate, "FAKE_ABOVE", 0.6)
    monkeypatch.setattr(evaluate, "THRESHOLD", 0.5)
    path = tmp_path / "results.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, ["file", "label", "prob", "frames_checked", "frames_with_face", "time_sec", "per_frame"])
        writer.writeheader()
        for i, (label, prob) in enumerate(ROWS):
            writer.writerow({"file": f"v{i}.mp4", "label": label, "prob": "" if prob is None else prob,
                             "frames_checked": 4, "frames_with_face": 0 if prob is None else 4,
                             "time_sec": 1.0, "per_frame": "[]" if prob is None else f"[{prob}]"})
    return path


def test_metrics_on_fake_csv(fake_csv):
    m = evaluate.compute_metrics(evaluate.read_csv(fake_csv))
    assert (m["videos"], m["real"], m["fake"], m["no_face"]) == (9, 4, 4, 1)
    assert m["auroc"] == pytest.approx(10 / 16)            # 10 of 16 (fake, real) pairs ranked right
    assert m["accuracy"] == pytest.approx(4 / 8)           # @ 0.5
    assert m["decided"] == 6 and m["dashboard_accuracy"] == pytest.approx(4 / 6)
    assert (m["uncertain_real"], m["uncertain_fake"]) == (1, 1)
    assert (m["real_as_fake"], m["fake_as_real"]) == (1, 1)
    assert m["avg_time_sec"] == pytest.approx(1.0)


def test_dashboard_label_matches_app_rule(fake_csv):
    assert [evaluate.dashboard_label(p) for p in (0.39, 0.4, 0.6, 0.61)] == [0, None, None, 1]
