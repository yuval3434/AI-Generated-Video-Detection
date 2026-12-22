import numpy as np
import pytest

from compare_ensemble import bootstrap, combine, join, latest_csv, matched_false_alarms


def rows(probs, labels=(0, 0, 1, 1)):
    return [{"file": f"v{i}.mp4", "label": y, "prob": p} for i, (y, p) in enumerate(zip(labels, probs))]


def test_join_matches_by_file_not_by_order():
    labels, probs = join({"PE": rows([0.1, 0.2, 0.8, 0.9]), "CLIP": rows([0.3, 0.4, 0.6, 0.7])[::-1]})
    assert labels.tolist() == [0, 0, 1, 1]
    assert probs["CLIP"].tolist() == [0.3, 0.4, 0.6, 0.7]
    assert combine(probs, {"PE": 0.7, "CLIP": 0.3}) == pytest.approx([0.16, 0.26, 0.74, 0.84])


@pytest.mark.parametrize("other", [
    rows([0.1, 0.2, 0.3]),                       # missing video
    rows([0.1] * 4, labels=(1, 0, 1, 1)),        # different label
    rows([0.1, 0.2, 0.3, None]),                 # no face
])
def test_join_rejects_mismatched_results(other):
    with pytest.raises(ValueError):
        join({"PE": rows([0.1, 0.2, 0.8, 0.9]), "CLIP": other})


def test_matched_false_alarms():
    labels = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.5, 0.7, 0.4, 0.6, 0.9])
    assert matched_false_alarms(labels, scores, min_caught=2) == (0.6, 1)
    assert matched_false_alarms(labels, scores, min_caught=3) == (0.4, 2)


def test_bootstrap_is_paired():
    labels = np.array([0] * 53 + [1] * 53)
    scores = np.random.default_rng(1).random(106)
    for values in bootstrap(labels, scores, scores, n=20, seed=0).values():
        assert (values[:, 0] == values[:, 1]).all()


def test_latest_csv_uses_the_date(tmp_path):
    for day in ("2026-12-22", "2026-12-12"):
        (tmp_path / f"gend_GenD_PE_L_{day}.csv").touch()
    assert latest_csv(tmp_path, "GenD_PE_L").name == "gend_GenD_PE_L_2026-12-22.csv"
