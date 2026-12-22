import numpy as np
import pytest

from analyze_false_alarms import METRICS, head_angles, overlap, summarize


def test_head_angles():
    straight = np.array([[0, 0], [10, 0], [5, 6], [2, 10], [8, 10]], dtype=float)
    assert head_angles(straight) == pytest.approx((0, 0))
    turned = straight.copy()
    turned[2] = [8, 6]
    assert head_angles(turned) == pytest.approx((0, 0.3))
    tilted = straight.copy()
    tilted[1] = [10, 10]
    assert head_angles(tilted)[0] == pytest.approx(45)


def test_overlap():
    assert overlap([3, 4], [1, 2]) == 1
    assert overlap([1, 2], [3, 4]) == 0
    assert overlap([1, 2], [1, 2]) == 0.5


def test_summarize_uses_median_and_max_faces():
    face = {k: 1.0 for k in METRICS if not k.startswith("score")}
    row = summarize([{**face, "face_width": w, "n_faces": n} for w, n in ((10, 1), (20, 3), (90, 1))], [0.1, 0.5, 0.3])
    assert row["face_width"] == 20 and row["n_faces"] == 3
    assert row["score_range"] == pytest.approx(0.4)
    assert set(row) == set(METRICS)
