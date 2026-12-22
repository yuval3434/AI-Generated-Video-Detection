import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from cadet_trial import auroc_interval, futility, spearman_interval


def test_auroc_interval_direction():
    real, ai = np.arange(20.0), np.arange(20.0) + 100
    assert auroc_interval(real, ai) == (1.0, 1.0, 1.0)
    assert auroc_interval(ai, real)[0] == 0.0  # higher score must mean AI


def test_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(1)
    real, ai = rng.integers(0, 10, 40), rng.integers(3, 13, 30)
    expected = roc_auc_score([0] * 40 + [1] * 30, np.concatenate([real, ai]))
    assert auroc_interval(real, ai)[0] == pytest.approx(expected)


def test_spearman_interval():
    x = np.arange(30.0)
    assert spearman_interval(x, -x)[0] == pytest.approx(-1)


def test_futility_stops_on_either_variant():
    assert futility({"original": 0.75, "messenger": 0.60}) == []
    assert futility({"original": 0.749, "messenger": 0.9}) == ["original"]
    assert futility({"original": 0.9, "messenger": 0.599}) == ["messenger"]
