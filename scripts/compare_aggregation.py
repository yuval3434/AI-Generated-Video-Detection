"""Compare ways to turn per-frame scores into one video score, without rerunning the model.

Reads the CSV written by scripts/evaluate.py (needs the per_frame column) and prints AUROC for each method.

Usage (from the repository root):
    python scripts/compare_aggregation.py results/gend_2026-12-12.csv
"""

import argparse
import csv
import json
import statistics
import sys

from sklearn.metrics import roc_auc_score


def trimmed_mean(scores, cut=0.1):
    """Mean after dropping the top and bottom 10% of frames (nothing is dropped with fewer than 10 frames)."""
    k = int(len(scores) * cut)
    s = sorted(scores)
    return statistics.mean(s[k:len(s) - k])


METHODS = {
    "mean": statistics.mean,
    "median": statistics.median,
    "trimmed mean 10%": trimmed_mean,
    "max": max,
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", help="CSV from scripts/evaluate.py")
    args = parser.parse_args()

    with open(args.csv, newline="") as f:
        rows = list(csv.DictReader(f))
    if rows and "per_frame" not in rows[0]:
        sys.exit("This CSV has no per_frame column. Rerun scripts/evaluate.py to create a new one.")

    videos = [(int(r["label"]), json.loads(r["per_frame"])) for r in rows]
    scored = [(label, frames) for label, frames in videos if frames]  # videos with no face have no frames
    labels = [label for label, _ in scored]
    if len(set(labels)) < 2:
        sys.exit("Need both real and fake videos with a face to compute AUROC.")

    frame_counts = [len(frames) for _, frames in scored]
    print(f"Videos: {len(scored)} with a face ({labels.count(0)} real, {labels.count(1)} fake), "
          f"{len(videos) - len(scored)} with no face (left out)")
    print(f"Frames with a face per video: min {min(frame_counts)}, median {statistics.median(frame_counts):g}, "
          f"max {max(frame_counts)}\n")
    print(f"{'method':18s} AUROC")
    for name, aggregate in METHODS.items():
        print(f"{name:18s} {roc_auc_score(labels, [aggregate(frames) for _, frames in scored]):.3f}")


if __name__ == "__main__":
    main()
