"""Run a detector on the test set (data/real, data/fake) and report the results.

Usage (from the repository root):
    python scripts/evaluate.py --detector dummy
    python scripts/evaluate.py --detector gend --model yermandy/GenD_PE_L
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


def load_detector(name, model=None):
    """Create the detector. `model` (e.g. a Hugging Face id for GenD) is passed as model_id if given."""
    module_name, class_name = DETECTORS[name].split(":")
    cls = getattr(importlib.import_module(module_name), class_name)
    return cls(model_id=model) if model else cls()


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


def read_csv(path):
    """Read a results CSV back into rows with the same types evaluate.py writes."""
    with open(path, newline="") as f:
        return [{**r, "label": int(r["label"]), "prob": float(r["prob"]) if r["prob"] else None,
                 "time_sec": float(r["time_sec"])} for r in csv.DictReader(f)]


def compute_metrics(rows):
    """Metrics for a list of result rows. Videos with no face have no prob: left out and counted separately."""
    scored = [r for r in rows if r["prob"] is not None]
    labels = [r["label"] for r in scored]
    probs = [r["prob"] for r in scored]
    dash = [dashboard_label(p) for p in probs]
    decided = [(y, d) for y, d in zip(labels, dash) if d is not None]
    return {
        "videos": len(rows),
        "real": labels.count(0),
        "fake": labels.count(1),
        "no_face": len(rows) - len(scored),
        "auroc": roc_auc_score(labels, probs) if len(set(labels)) == 2 else None,
        "accuracy": accuracy_score(labels, [int(p >= THRESHOLD) for p in probs]) if scored else None,
        # Dashboard labels: accuracy only over videos it decides on; Uncertain is counted separately
        "dashboard_accuracy": accuracy_score(*zip(*decided)) if decided else None,
        "decided": len(decided),
        "uncertain_real": sum(1 for y, d in zip(labels, dash) if d is None and y == 0),
        "uncertain_fake": sum(1 for y, d in zip(labels, dash) if d is None and y == 1),
        "real_as_fake": sum(1 for y, d in zip(labels, dash) if y == 0 and d == 1),  # false alarms
        "fake_as_real": sum(1 for y, d in zip(labels, dash) if y == 1 and d == 0),  # missed fakes
        "avg_time_sec": sum(r["time_sec"] for r in rows) / len(rows) if rows else None,
    }


def print_metrics(m, title):
    fmt = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    band = f"{REAL_BELOW}/{FAKE_ABOVE}"
    print(f"\nDetector:          {title}")
    print(f"Videos:            {m['videos']} ({m['real']} real, {m['fake']} fake with a face)")
    print(f"AUROC:             {fmt(m['auroc'])}")
    print(f"Accuracy @ {THRESHOLD}:    {fmt(m['accuracy'])}")
    print(f"Accuracy @ {band}:  {fmt(m['dashboard_accuracy'])} on {m['decided']} decided videos")
    print(f"Uncertain:         {m['uncertain_real'] + m['uncertain_fake']} "
          f"({m['uncertain_real']} real, {m['uncertain_fake']} fake)")
    print(f"Real -> Likely fake: {m['real_as_fake']} of {m['real']}   Fake -> Likely real: {m['fake_as_real']} of {m['fake']}")
    print(f"No face found:     {m['no_face']} of {m['videos']}")
    print(f"Avg time / video:  {fmt(m['avg_time_sec'])} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--detector", required=True, choices=DETECTORS)
    parser.add_argument("--model", help="model id passed to the detector, e.g. yermandy/GenD_PE_L (default: the detector's own)")
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    videos = list_videos(args.data)
    if not videos:
        sys.exit(f"No videos found in {args.data}/real or {args.data}/fake")

    detector = load_detector(args.detector, args.model)
    model = args.model or getattr(detector, "model_id", None)  # e.g. the GenD default from config.yaml
    title = f"{args.detector} ({model})" if model else args.detector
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
    model_tag = f"_{model.split('/')[-1]}" if model else ""  # e.g. gend_GenD_PE_L_2026-12-12.csv
    name = f"{args.detector}{model_tag}_{date.today().isoformat()}"
    csv_path = args.out / f"{name}.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    png_path = args.out / f"{name}.png"
    save_histogram(rows, png_path, f"{title}: fake probability, real vs fake")

    print_metrics(compute_metrics(rows), title)
    print(f"Saved:             {csv_path}\n                   {png_path}")


if __name__ == "__main__":
    main()
