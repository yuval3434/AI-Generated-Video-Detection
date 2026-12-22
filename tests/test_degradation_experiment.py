import pytest

from degradation_experiment import control_shift, median_interval, rule_fake, rule_real


def test_rule_real():
    assert rule_real((0.10, 0.01, 0.3), above=0)
    assert not rule_real((0.30, -0.01, 0.5), above=5)  # interval includes 0
    assert not rule_real((0.09, 0.05, 0.2), above=5)   # change too small
    assert rule_real((0.0, -0.1, 0.1), above=6)


def test_rule_fake():
    assert rule_fake((-0.10, -0.3, -0.01), below=0)
    assert not rule_fake((-0.30, -0.5, 0.01), below=3)
    assert not rule_fake((-0.09, -0.2, -0.05), below=3)
    assert rule_fake((0.0, -0.1, 0.1), below=4)


def test_median_interval():
    assert median_interval([0.2] * 20) == pytest.approx((0.2, 0.2, 0.2))
    mid, low, high = median_interval([i / 20 for i in range(20)])
    assert low < mid < high


def test_control_shift():
    rows = [{"version": "control", "label": y, "prob": p, "original_prob": o} for y, p, o in ((0, 0.2, 0.1), (1, 0.8, 0.9))]
    rows.append({"version": "compressed", "label": 0, "prob": 1.0, "original_prob": 0.1})
    assert control_shift(rows) == pytest.approx({0: 0.1, 1: -0.1})
