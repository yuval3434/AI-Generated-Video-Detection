"""Look for what real videos wrongly labelled Likely fake have in common.

Compares the real videos GenD_PE_L scores above the dashboard threshold with the same number of lowest-scoring real
videos, and the faces of false alarms, other real videos and fakes. Scores come from the latest evaluation CSV: GenD is not run, only the face detector, with the same steps and
settings as GenDDetector. Writes contact sheets and a per-video table to results/false_alarms/ (not in git).

Usage (from the repository root):
    python scripts/analyze_false_alarms.py
"""

import argparse
import csv
import json
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from compare_ensemble import latest_csv  # noqa: E402
from evaluate import FAKE_ABOVE, read_csv  # noqa: E402

METRICS = {
    "face_width": "Face width (px)",
    "face_height": "Face height (px)",
    "blur_crop": "Sharpness, original crop (Laplacian variance)",
    "blur_224": "Sharpness, crop resized to 224x224",
    "brightness": "Brightness of the face crop (0-255)",
    "roll": "Head tilt (degrees)",
    "yaw": "Head turn (nose offset / eye distance)",
    "outside": "Part of the crop outside the frame (%)",
    "n_faces": "Number of faces (max in a frame)",
    "score_range": "Score range between frames",
    "score_std": "Score standard deviation between frames",
}


def head_angles(kps):
    """Tilt in degrees and a relative turn (0 = nose centred between the eyes) from the 5 landmarks."""
    left, right, nose = kps[0], kps[1], kps[2]
    axis = right - left
    dist = np.linalg.norm(axis)
    tilt = abs(np.degrees(np.arctan2(axis[1], axis[0])))
    turn = abs(np.dot(nose - (left + right) / 2, axis / dist)) / dist
    return float(tilt), float(turn)


def sharpness(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def analyze_frame(frame, face_detector, align_face, scale=1.3):
    """Largest face in an RGB frame: crop, box and measurements. None if there is no face."""
    boxes, landmarks = face_detector.detect(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    if len(boxes) == 0:
        return None
    k = np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))
    box, kps = boxes[k][:4], landmarks[k]
    crop, _ = align_face(frame, kps, target_size=None, scale=scale)
    inside, _ = align_face(np.full_like(frame, 255), kps, target_size=None, scale=scale)
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    tilt, turn = head_angles(kps)
    return {
        "crop": crop, "box": box,
        "face_width": float(box[2] - box[0]), "face_height": float(box[3] - box[1]),
        "blur_crop": sharpness(gray),
        "blur_224": sharpness(cv2.resize(gray, (224, 224), interpolation=cv2.INTER_AREA)),
        "brightness": float(gray.mean()), "roll": tilt, "yaw": turn,
        "outside": 100 * float((inside[..., 0] < 128).mean()), "n_faces": len(boxes),
    }


def summarize(faces, scores):
    """One row per video: median over frames, except the number of faces (max) and the score spread."""
    row = {k: statistics.median(f[k] for f in faces) for k in METRICS if k in faces[0] and k != "n_faces"}
    row["n_faces"] = max(f["n_faces"] for f in faces)
    row["score_range"] = max(scores) - min(scores)
    row["score_std"] = float(np.std(scores))
    return row


def overlap(a, b):
    """Chance that a random value from a is above one from b. 0.5 = same, 0 or 1 = fully separated."""
    a, b = np.array(a)[:, None], np.array(b)[None, :]
    return float((a > b).mean() + 0.5 * (a == b).mean())


def contact_sheet(path, title, frames, faces, scores):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, len(frames), figsize=(3.6 * len(frames), 5.6), squeeze=False)
    scores = iter(scores)
    for i, (frame, face) in enumerate(zip(frames, faces)):
        shown = frame.copy()
        if face:
            x1, y1, x2, y2 = (int(v) for v in face["box"])
            cv2.rectangle(shown, (x1, y1), (x2, y2), (0, 255, 0), max(2, frame.shape[1] // 300))
            axes[1, i].imshow(face["crop"])
            axes[1, i].set_title(f"score {next(scores):.3f}  ({face['crop'].shape[0]} px)", fontsize=10)
        else:
            axes[1, i].text(0.5, 0.5, "no face", ha="center", va="center")
        axes[0, i].imshow(shown)
        axes[0, i].set_title(f"frame {i + 1}", fontsize=10)
    for ax in axes.flat:
        ax.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    from detectors.gend_detector import align_face, load_face_detector
    from utils.video import sample_frames

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", help="evaluation CSV (default: the latest GenD_PE_L one in results/)")
    parser.add_argument("--data", default=ROOT / "data", type=Path)
    parser.add_argument("--out", default=ROOT / "results" / "false_alarms", type=Path)
    args = parser.parse_args()

    path = args.csv or latest_csv(ROOT / "results", "GenD_PE_L")
    rows = sorted((r for r in read_csv(path) if r["prob"] is not None), key=lambda r: -r["prob"])
    real = [r for r in rows if r["label"] == 0]
    n = sum(r["prob"] > FAKE_ABOVE for r in real)
    if not 0 < n <= len(real) // 2:
        sys.exit(f"{n} of {len(real)} real videos are above {FAKE_ABOVE}: no two groups to compare.")
    for r in rows:
        r["group"] = ""
    for r in real[:n]:
        r["group"] = "false alarm"
    for r in real[-n:]:
        r["group"] = "lowest"

    args.out.mkdir(parents=True, exist_ok=True)
    face_detector = load_face_detector()
    table = []
    with ThreadPoolExecutor(4) as pool:  # decode ahead of the face detector
        decoded = pool.map(lambda r: sample_frames(str(args.data / r["file"])), rows)
        measured = [(r, frames, [analyze_frame(f, face_detector, align_face) for f in frames])
                    for r, frames in zip(rows, decoded)]
    for r, frames, faces in measured:
        found = [f for f in faces if f]
        scores = json.loads(r["per_frame"])
        if len(found) != len(scores):
            sys.exit(f"{r['file']}: {len(found)} frames with a face now, {len(scores)} scores in the CSV.")
        table.append({"file": r["file"], "label": r["label"], "group": r["group"], "prob": r["prob"], "per_frame": r["per_frame"],
                      **summarize(found, scores)})
        if r["group"]:
            name = f"{r['group'].replace(' ', '_')}_{r['prob']:.3f}_{Path(r['file']).stem}.png"
            contact_sheet(args.out / name, f"{r['file']}  prob {r['prob']:.3f}  ({r['group']})", frames, faces, scores)

    with open(args.out / "videos.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=table[0].keys())
        writer.writeheader()
        writer.writerows(table)

    high, low = ([t for t in table if t["group"] == g] for g in ("false alarm", "lowest"))
    print(f"{Path(path).name}: {len(real)} real videos, {n} above {FAKE_ABOVE}\n")
    for t in high:
        print(f"  {t['file']:24s} {t['prob']:.3f}  {t['per_frame']}")
    real_rows = [t for t in table if t["label"] == 0]
    lines = [f"| Measure | False alarms ({n}): median (min to max) | Lowest scores ({n}): median (min to max) | Overlap* "
             f"| Correlation with prob, all {len(real)}** |", "|---|---|---|---|---|"]
    for key, label in METRICS.items():
        a, b = [t[key] for t in high], [t[key] for t in low]
        cells = [f"{statistics.median(v):.3g} ({min(v):.3g} to {max(v):.3g})" for v in (a, b)]
        rho = spearmanr([t[key] for t in real_rows], [t["prob"] for t in real_rows]).statistic
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {overlap(a, b):.2f} | {rho:+.2f} |")
    lines += ["", "\\* Chance that a false alarm has a higher value than a low-scoring video. 0.5 = no difference, 0 or 1 = no overlap.",
              "\\** Spearman rank correlation."]
    groups = {"False alarms": high, "Other real videos": [t for t in real_rows if t["group"] != "false alarm"],
              "Fakes": [t for t in table if t["label"] == 1]}
    lines += ["", "| Median (middle half) | " + " | ".join(f"{g} ({len(v)})" for g, v in groups.items()) + " |",
              "|---|---|---|---|"]
    for key in ("face_height", "face_width", "blur_crop", "blur_224", "brightness"):
        cells = ["{1:.3g} ({0:.3g} to {2:.3g})".format(*np.percentile([t[key] for t in v], [25, 50, 75])) for v in groups.values()]
        lines.append(f"| {METRICS[key]} | " + " | ".join(cells) + " |")
    report = "\n".join(lines)
    (args.out / "comparison.md").write_text(report + "\n", encoding="utf-8")
    print("\n" + report + f"\n\nSaved: {args.out}")


if __name__ == "__main__":
    main()
