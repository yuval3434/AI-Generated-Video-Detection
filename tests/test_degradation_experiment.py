import pytest

from degradation_experiment import (auroc_difference, combine_rows, control_shift, median_interval, rule_combination,
                                    rule_fake, rule_real)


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


def test_auroc_difference_needs_complete_pairs():
    def rows(real, fake):
        return ([{"file": f"real/sdfvd_v{i}.mp4", "label": 0, "prob": p} for i, p in enumerate(real)]
                + [{"file": f"fake/sdfvd_vs{i}.mp4", "label": 1, "prob": p} for i, p in enumerate(fake)])

    good, bad = rows([0.1, 0.2, 0.3], [0.7, 0.8, 0.9]), rows([0.7, 0.8, 0.9], [0.1, 0.2, 0.3])
    assert auroc_difference(good, bad, n=20) == pytest.approx((1, 1, 1))
    assert auroc_difference(good, good[::-1], n=20) == pytest.approx((0, 0, 0))  # matched by file, not by order
    with pytest.raises(ValueError):
        auroc_difference(good[:-1], bad[:-1])


def test_combine_rows_matches_by_version_and_file():
    pe = [{"version": v, "file": "a.mp4", "prob": p} for v, p in (("control", 0.0), ("moderate", 1.0))]
    clip = [{"version": v, "file": "a.mp4", "prob": p} for v, p in (("moderate", 0.5), ("control", 0.5))]
    assert [r["prob"] for r in combine_rows(pe, clip, 0.7)] == pytest.approx([0.15, 0.85])


def test_rule_combination_needs_both_parts():
    assert rule_combination((-0.01, -0.029, 0.01), (0.1, 0.01, 0.2))
    assert not rule_combination((-0.01, -0.03, 0.01), (0.1, 0.01, 0.2))
    assert not rule_combination((0.0, -0.01, 0.01), (0.1, 0.0, 0.2))
