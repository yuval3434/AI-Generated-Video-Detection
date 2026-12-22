"""Compare single GenD models with weighted averages of their scores, without rerunning any model.

Reads the latest results/gend_<model>_<date>.csv of each model (written by scripts/evaluate.py) and joins them by file.
Prints AUROC, errors at the dashboard thresholds, and false alarms at a matched catch rate, then bootstraps
the paired difference between the best combination and GenD_PE_L.

Usage (from the repository root):
    python scripts/compare_ensemble.py
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

from evaluate import FAKE_ABOVE, ROOT, compute_metrics, read_csv

MODELS = {"CLIP": "GenD_CLIP_L_14", "PE": "GenD_PE_L", "DINOv3": "GenD_DINOv3_L"}
BASELINE = "PE"
COMBINATIONS = {
    "mean PE+CLIP": {"PE": 0.5, "CLIP": 0.5},
    "mean of all three": {"PE": 1 / 3, "CLIP": 1 / 3, "DINOv3": 1 / 3},
    "0.7*PE + 0.3*CLIP": {"PE": 0.7, "CLIP": 0.3},
}
MIN_CAUGHT = 50  # matched catch rate: every option must catch at least this many fakes


def latest_csv(results_dir, model):
    files = sorted(Path(results_dir).glob(f"gend_{model}_*.csv"))  # the name ends with the ISO date
    if not files:
        sys.exit(f"No results for {model} in {results_dir}. "
                 f"Run scripts/evaluate.py --detector gend --model yermandy/{model}")
    return files[-1]


def join(rows_by_model):
    """Return (labels, {model: probs}) in the same file order. Every model must have scored the same videos."""
    tables = {m: {r["file"]: r for r in rows} for m, rows in rows_by_model.items()}
    first = next(iter(tables.values()))
    for m, table in tables.items():
        if {f: r["label"] for f, r in table.items()} != {f: r["label"] for f, r in first.items()}:
            raise ValueError(f"{m}: files or labels differ from the other CSVs")
        if any(r["prob"] is None for r in table.values()):
            raise ValueError(f"{m}: some videos have no prob (no face found)")
    files = sorted(first)
    labels = np.array([first[f]["label"] for f in files])
    return labels, {m: np.array([table[f]["prob"] for f in files]) for m, table in tables.items()}


def combine(probs, weights):
    return sum(w * probs[m] for m, w in weights.items())


def matched_false_alarms(labels, scores, min_caught=MIN_CAUGHT):
    """Highest threshold that still catches min_caught fakes (score >= threshold), and the real videos it flags."""
    threshold = np.sort(scores[labels == 1])[-min_caught]
    return threshold, int((scores[labels == 0] >= threshold).sum())


def bootstrap(labels, a, b, n, seed):
    """Resample real and fake videos separately, using the same videos for both options. Returns n pairs per metric."""
    rng = np.random.default_rng(seed)
    real, fake = np.flatnonzero(labels == 0), np.flatnonzero(labels == 1)
    out = {"AUROC": [], "real flagged, matched": [], f"real > {FAKE_ABOVE}": []}
    for _ in range(n):
        i = np.concatenate([rng.choice(real, len(real)), rng.choice(fake, len(fake))])
        y, pair = labels[i], (a[i], b[i])
        out["AUROC"].append([roc_auc_score(y, s) for s in pair])
        out["real flagged, matched"].append([matched_false_alarms(y, s)[1] for s in pair])
        out[f"real > {FAKE_ABOVE}"].append([(s[y == 0] > FAKE_ABOVE).sum() for s in pair])
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default=ROOT / "results", help="folder with the CSVs")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    paths = {m: latest_csv(args.results, name) for m, name in MODELS.items()}
    for m, path in paths.items():
        print(f"{m:8s} {path.name}")
    labels, probs = join({m: read_csv(path) for m, path in paths.items()})
    n_fake = int(labels.sum())
    print(f"Videos: {len(labels)} ({len(labels) - n_fake} real, {n_fake} fake)\n")

    options = {**probs, **{name: combine(probs, w) for name, w in COMBINATIONS.items()}}
    print(f"{'':18s} {'AUROC':>6s} {f'real>{FAKE_ABOVE}':>9s} {'missed':>7s} {'threshold':>10s} {'real flagged':>13s}")
    auroc = {}
    for name, scores in options.items():
        m = compute_metrics([{"label": int(y), "prob": float(p), "time_sec": 0} for y, p in zip(labels, scores)])
        threshold, flagged = matched_false_alarms(labels, scores)
        auroc[name] = m["auroc"]
        print(f"{name:18s} {m['auroc']:6.3f} {m['real_as_fake']:9d} {m['fake_as_real']:7d} {threshold:10.3f} {flagged:13d}")
    print(f"\nreal>{FAKE_ABOVE}: real videos labelled Likely fake. missed: fakes labelled Likely real.")
    print(f"threshold: the highest one that catches at least {MIN_CAUGHT} of {n_fake} fakes. "
          "real flagged: real videos at or above it.")

    best = max(COMBINATIONS, key=auroc.get)
    print(f"\nBest combination by AUROC: {best} ({auroc[best] - auroc[BASELINE]:+.4f} vs {BASELINE})")
    print(f"Paired bootstrap, {args.bootstrap} resamples, 95% intervals:")
    for metric, v in bootstrap(labels, options[BASELINE], options[best], args.bootstrap, args.seed).items():
        columns = {BASELINE: v[:, 0], "combination": v[:, 1], "difference": v[:, 1] - v[:, 0]}
        text = "   ".join("{} [{:.3f}, {:.3f}]".format(k, *np.percentile(c, [2.5, 97.5])) for k, c in columns.items())
        print(f"  {metric:22s} {text}")


if __name__ == "__main__":
    main()
