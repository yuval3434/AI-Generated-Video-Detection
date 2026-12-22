from pathlib import Path

import pytest
from evaluate_voice import compute_metrics, language_of


def test_language_from_file_name():
    assert language_of(Path("own_doran_he_01.wav")) == "Hebrew"
    assert language_of(Path("itw_123_en.wav")) == "English"
    assert language_of(Path("other.wav")) == "unknown"


def test_metrics():
    rows = [{"label": y, "prob": p} for y, p in [(0, 0.1), (0, 0.6), (1, 0.4), (1, 0.9), (1, None)]]
    m = compute_metrics(rows)
    assert m["auroc"] == pytest.approx(0.75)  # 3 of the 4 real/fake pairs are in the right order
    assert m["accuracy"] == 0.5
    assert (m["false_alarms"], m["missed_fakes"], m["no_speech"]) == (1, 1, 1)


def test_real_only_has_no_auroc():
    assert compute_metrics([{"label": 0, "prob": 0.1}])["auroc"] is None
