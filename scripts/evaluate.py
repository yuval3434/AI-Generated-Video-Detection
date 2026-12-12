"""Run a detector on the test set (data/real, data/fake) and report the results.

Usage (from the repository root):
    python scripts/evaluate.py --detector dummy
"""

import argparse
import csv
import importlib
import json
import sys
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save to file, no window
import matplotlib.pyplot as plt
import yaml
from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# Detector name -> "module:ClassName". Add new detectors here.
DETECTORS = {
    "dummy": "detectors.dummy_detector:DummyDetector",
    "gend": "detectors.gend_detector:GenDDetector",
}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

# Thresholds are shared with the dashboard (app.py) through config.yaml
_THRESHOLDS = yaml.safe_load((ROOT / "config.yaml").read_text())["thresholds"]
THRESHOLD = _THRESHOLDS["binary"]
REAL_BELOW = _THRESHOLDS["real_below"]
FAKE_ABOVE = _THRESHOLDS["fake_above"]


def dashboard_label(prob):
    """Same rule as verdict() in app.py: 0 = Likely real, 1 = Likely fake, None = Uncertain."""
    if prob < REAL_BELOW:
        return 0
    if prob > FAKE_ABOVE:
        return 1
    return None


def load_detector(name):
    module_name, class_name = DETECTORS[name].split(":")
    return getattr(importlib.import_module(module_name), class_name)()


def list_videos(data_dir):
    """Return (path, label) pairs. Label 1 = fake, 0 = real."""
    videos = []
    for folder, label in [("real", 0), ("fake", 1)]:
        for path in sorted((data_dir / folder).iterdir()):
            if path.suffix.lower() in VIDEO_EXTENSIONS:
                videos.append((path, label))
    return videos


def save_histogram(rows, path, title):
    real = [r["prob"] for r in rows if r["label"] == 0 and r["prob"] is not None]
    fake = [r["prob"] for r in rows if r["label"] == 1 and r["prob"] is not None]
    bins = [i / 20 for i in range(21)]
    plt.figure(figsize=(7, 4))
    plt.hist(real, bins=bins, alpha=0.6, label=f"real (n={len(real)})")
    plt.hist(fake, bins=bins, alpha=0.6, label=f"fake (n={len(fake)})")
    plt.axvline(THRESHOLD, color="gray", linestyle="--", label=f"threshold {THRESHOLD}")
    plt.axvspan(REAL_BELOW, FAKE_ABOVE, color="gray", alpha=0.12, label=f"dashboard Uncertain {REAL_BELOW}-{FAKE_ABOVE}")
    plt.xlabel("fake probability")
    plt.ylabel("videos")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", required=True, choices=DETECTORS)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    videos = list_videos(args.data)
    if not videos:
        sys.exit(f"No videos found in {args.data}/real or {args.data}/fake")

    detector = load_detector(args.detector)
    rows = []
    for i, (path, label) in enumerate(videos, 1):
        result = detector.predict(str(path))
        rows.append({
            "file": f"{path.parent.name}/{path.name}",
            "label": label,
            "prob": None if result["prob"] is None else round(result["prob"], 4),
            "frames_checked": result["frames_checked"],
            "frames_with_face": result["frames_with_face"],
            "time_sec": round(result["time_sec"], 3),
            "per_frame": json.dumps([round(p, 4) for p in result["per_frame"]]),  # for compare_aggregation.py
        })
        prob = "no face" if result["prob"] is None else f"{result['prob']:.3f}"
        print(f"[{i}/{len(videos)}] {rows[-1]['file']}: {prob}")

    # Save CSV and histogram
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.detector}_{date.today().isoformat()}"
    csv_path = args.out / f"{name}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    png_path = args.out / f"{name}.png"
    save_histogram(rows, png_path, f"{args.detector}: fake probability, real vs fake")

    # Metrics: videos with no face have no prob, so they are left out and counted separately.
    scored = [r for r in rows if r["prob"] is not None]
    labels = [r["label"] for r in scored]
    probs = [r["prob"] for r in scored]
    no_face = len(rows) - len(scored)

    print()
    print(f"Detector:          {args.detector}")
    print(f"Videos:            {len(rows)} ({labels.count(0)} real, {labels.count(1)} fake with a face)")
    if len(set(labels)) == 2:
        print(f"AUROC:             {roc_auc_score(labels, probs):.3f}")
    else:
        print("AUROC:             n/a (needs both real and fake videos with a face)")
    if scored:
        preds = [int(p >= THRESHOLD) for p in probs]
        print(f"Accuracy @ {THRESHOLD}:    {accuracy_score(labels, preds):.3f}")

        # Dashboard labels: accuracy only over videos it decides on; Uncertain is counted separately
        decided = [(y, dashboard_label(p)) for y, p in zip(labels, probs) if dashboard_label(p) is not None]
        uncertain = [y for y, p in zip(labels, probs) if dashboard_label(p) is None]
        band = f"{REAL_BELOW}/{FAKE_ABOVE}"
        if decided:
            acc = accuracy_score([y for y, _ in decided], [d for _, d in decided])
            print(f"Accuracy @ {band}:  {acc:.3f} on {len(decided)} decided videos")
        else:
            print(f"Accuracy @ {band}:  n/a (every video is Uncertain)")
        print(f"Uncertain:         {len(uncertain)} of {len(scored)} ({uncertain.count(0)} real, {uncertain.count(1)} fake)")
    print(f"No face found:     {no_face} of {len(rows)}")
    print(f"Avg time / video:  {sum(r['time_sec'] for r in rows) / len(rows):.2f} s")
    print(f"Saved:             {csv_path}\n                   {png_path}")


if __name__ == "__main__":
    main()
