"""Run a voice model on data/audio/real and data/audio/fake and report the results, also per language.

    python scripts/evaluate_voice.py --model MelodyMachine/Deepfake-audio-detection-V2

The language is read from the file name: <source>_<id>_<en|he>[_<number>].wav, e.g. own_doran_he_01.wav
"""

import argparse
import csv
import json
import sys
from datetime import date
from pathlib import Path

from sklearn.metrics import accuracy_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detectors.voice_detector import DEFAULT_MODEL, MODELS, VoiceDetector  # noqa: E402

EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".mp4", ".mov", ".webm"}
LANGUAGES = {"en": "English", "he": "Hebrew"}
THRESHOLD = 0.5


def language_of(path):
    found = [LANGUAGES[part] for part in path.stem.lower().split("_") if part in LANGUAGES]
    return found[-1] if found else "unknown"


def list_audio(data_dir):
    """Return (path, label) pairs. Label 1 = fake, 0 = real."""
    return [(path, label) for folder, label in [("real", 0), ("fake", 1)]
            for path in sorted((data_dir / folder).glob("*")) if path.suffix.lower() in EXTENSIONS]


def compute_metrics(rows):
    """Files with no speech have no prob: left out of the scores and counted separately."""
    scored = [r for r in rows if r["prob"] is not None]
    labels = [r["label"] for r in scored]
    preds = [int(r["prob"] >= THRESHOLD) for r in scored]
    return {
        "real": labels.count(0),
        "fake": labels.count(1),
        "no_speech": len(rows) - len(scored),
        "auroc": roc_auc_score(labels, [r["prob"] for r in scored]) if len(set(labels)) == 2 else None,
        "accuracy": accuracy_score(labels, preds) if scored else None,
        "false_alarms": sum(p == 1 and y == 0 for y, p in zip(labels, preds)),  # real called fake
        "missed_fakes": sum(p == 0 and y == 1 for y, p in zip(labels, preds)),  # fake called real
    }


def print_metrics(name, m):
    def fmt(value):
        return " n/a " if value is None else f"{value:.3f}"
    print(f"{name:<8} | AUROC {fmt(m['auroc'])} | accuracy @ {THRESHOLD} {fmt(m['accuracy'])} | "
          f"false alarms {m['false_alarms']} of {m['real']} real | "
          f"missed {m['missed_fakes']} of {m['fake']} fake | no speech {m['no_speech']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=DEFAULT_MODEL, choices=MODELS)
    parser.add_argument("--chunk-sec", type=float, help="default: the best length for the model")
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "audio")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()

    files = list_audio(args.data)
    if not files:
        sys.exit(f"No audio in {args.data}/real or {args.data}/fake. See data/audio/README.md")

    detector = VoiceDetector(args.model, args.chunk_sec)
    rows = []
    for path, label in files:
        result = detector.predict(str(path))
        rows.append({
            "file": f"{path.parent.name}/{path.name}", "label": label, "language": language_of(path),
            "prob": result["prob"], "per_chunk": json.dumps([round(p, 4) for p in result["per_chunk"]]),
            "time_sec": result["time_sec"],
        })

    args.out.mkdir(parents=True, exist_ok=True)
    name = f"voice_{args.model.split('/')[-1]}_{detector.chunk_sec:.3g}s_{date.today().isoformat()}.csv"
    with open(args.out / name, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{args.model}, {detector.chunk_sec:.3g} s chunks, {detector.device}, {len(rows)} files")
    print_metrics("All", compute_metrics(rows))
    for language in sorted({r["language"] for r in rows}):
        print_metrics(language, compute_metrics([r for r in rows if r["language"] == language]))
    print(f"Avg time / file: {sum(r['time_sec'] for r in rows) / len(rows):.2f} s\nSaved: {args.out / name}")


if __name__ == "__main__":
    main()
