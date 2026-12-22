"""Test whether small faces and compression change GenD_PE_L scores, on re-encoded versions of the same videos.

Takes every SDFVD video with a median face height above 300 px, writes five versions of it, scores them with
GenDDetector as it is, and checks the rules written in docs/results.md. Needs results/false_alarms/videos.csv
(scripts/analyze_false_alarms.py). Everything is written to results/degradation/ (not in git).

Usage (from the repository root):
    python scripts/degradation_experiment.py            encode, score and report
    python scripts/degradation_experiment.py --report   only report again from the saved scores
"""

import argparse
import csv
import json
import statistics
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from evaluate import FAKE_ABOVE, REAL_BELOW  # noqa: E402

OUT = ROOT / "results" / "degradation"
MODEL = "yermandy/GenD_PE_L"
MIN_FACE, SMALL_FACE = 300, 150
VERSIONS = {  # name: (downscale, CRF)
    "control": (False, 12),
    "downscaled": (True, 12),
    "compressed": (False, 40),
    "downscaled + compressed": (True, 40),
    "moderate": (True, 30),
}
MAX_CONTROL_SHIFT = 0.05


def select_videos():
    with open(ROOT / "results" / "false_alarms" / "videos.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if float(r["face_height"]) > MIN_FACE]
    return [{"file": r["file"], "label": int(r["label"]), "face_height": float(r["face_height"]),
             "prob": float(r["prob"])} for r in rows]


def version_path(version, file):
    return OUT / version.replace(" + ", "_") / file


def encode(video, version):
    import imageio_ffmpeg

    downscale, crf = VERSIONS[version]
    target = version_path(version, video["file"])
    target.parent.mkdir(parents=True, exist_ok=True)
    factor = SMALL_FACE / video["face_height"] if downscale else 1
    size = f"scale=trunc(iw*{factor:.5f}/2)*2:trunc(ih*{factor:.5f}/2)*2:flags=lanczos"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-threads", "2",
                    "-i", str(ROOT / "data" / video["file"]), "-an", "-vf", size, "-fps_mode", "passthrough",
                    "-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", str(target)], check=True)


def score(videos, version, detector):
    from analyze_false_alarms import analyze_frame
    from detectors.gend_detector import align_face
    from utils.video import sample_frames

    rows = []
    for v in videos:
        path = str(version_path(version, v["file"]))
        result = detector.predict(path)
        faces = [analyze_frame(f, detector.face_detector, align_face) for f in sample_frames(path)]
        faces = [f for f in faces if f]
        rows.append({"version": version, "file": v["file"], "label": v["label"], "original_prob": v["prob"],
                     "prob": result["prob"], "frames_checked": result["frames_checked"],
                     "frames_with_face": result["frames_with_face"],
                     "face_height": statistics.median(f["face_height"] for f in faces) if faces else None,
                     "sharpness_224": statistics.median(f["blur_224"] for f in faces) if faces else None,
                     "per_frame": json.dumps([round(p, 4) for p in result["per_frame"]])})
    return rows


def control_shift(rows):
    """Median control score minus median original score, for real (0) and fake (1)."""
    control = [r for r in rows if r["version"] == "control"]
    return {y: statistics.median(r["prob"] for r in control if r["label"] == y)
            - statistics.median(r["original_prob"] for r in control if r["label"] == y) for y in (0, 1)}


def median_interval(values, n=10000, seed=0):
    """Median and its 95% bootstrap interval."""
    values = np.asarray(values)
    samples = np.median(np.random.default_rng(seed).choice(values, (n, len(values))), axis=1)
    return (float(np.median(values)), *(float(x) for x in np.percentile(samples, [2.5, 97.5])))


def rule_real(change, above):
    return (change[0] >= 0.10 and change[1] > 0) or above >= 6


def rule_fake(change, below):
    return (change[0] <= -0.10 and change[2] < 0) or below >= 4


def report(rows):
    table = {(r["version"], r["file"]): r for r in rows}
    print(f"\n| Version | Median prob real | Median prob fake | AUROC | Real > {FAKE_ABOVE} | Fake < {FAKE_ABOVE} | Fake < {REAL_BELOW} "
          "| Change real (95%) | Change fake (95%) | Face height real / fake | Sharpness at 224 real / fake |")
    print("|" + "---|" * 11)
    rules, correlations = [], []
    for version in VERSIONS:
        group = {y: [r for r in rows if r["version"] == version and r["label"] == y and r["prob"] is not None] for y in (0, 1)}
        probs = {y: [r["prob"] for r in g] for y, g in group.items()}
        med = {(k, y): statistics.median(r[k] for r in g) for y, g in group.items() for k in ("face_height", "sharpness_224")}
        change, cells = {}, []
        for y, g in group.items():
            pairs = [(r, table["control", r["file"]]) for r in g]
            change[y] = median_interval([r["prob"] - c["prob"] for r, c in pairs])
            cells.append("-" if version == "control" else "{:+.3f} ({:+.3f} to {:+.3f})".format(*change[y]))
            if version != "control":
                rho = spearmanr([r["sharpness_224"] - c["sharpness_224"] for r, c in pairs],
                                [r["prob"] - c["prob"] for r, c in pairs])
                correlations.append((version, "fake" if y else "real", len(pairs), rho.statistic, rho.pvalue))
        above = sum(p > FAKE_ABOVE for p in probs[0])
        below = sum(p < FAKE_ABOVE for p in probs[1])
        auroc = roc_auc_score([0] * len(probs[0]) + [1] * len(probs[1]), probs[0] + probs[1])
        print(f"| {version} | {statistics.median(probs[0]):.3f} | {statistics.median(probs[1]):.3f} | {auroc:.3f} "
              f"| {above} of {len(probs[0])} | {below} of {len(probs[1])} | {sum(p < REAL_BELOW for p in probs[1])} of {len(probs[1])} "
              f"| {cells[0]} | {cells[1]} | {med['face_height', 0]:.0f} / {med['face_height', 1]:.0f} "
              f"| {med['sharpness_224', 0]:.0f} / {med['sharpness_224', 1]:.0f} |")
        if version != "control":
            rules.append((version, rule_real(change[0], above), rule_fake(change[1], below)))

    print("\n| Version | Real videos pushed towards fake | Degradation hides fakes |\n|---|---|---|")
    for version, real, fake in rules:
        print(f"| {version} | {'met' if real else 'not met'} | {'met' if fake else 'not met'} |")
    print("\nSpearman, paired change in sharpness at 224 against paired change in prob:")
    print("\n| Version | Group | n | rho | p |\n|---|---|---|---|---|")
    for version, name, n, rho, p in correlations:
        print(f"| {version} | {name} | {n} | {rho:+.2f} | {p:.3f} |")
    lost = [r for r in rows if r["frames_with_face"] != table["control", r["file"]]["frames_with_face"]]
    print(f"\nVideos with a different number of face frames than the control: {[(r['version'], r['file']) for r in lost]}")


def load_scores(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["label"] = int(r["label"])
        for k in ("prob", "original_prob", "face_height", "sharpness_224"):
            r[k] = float(r[k]) if r[k] else None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--report", action="store_true", help="only report again from the saved scores")
    args = parser.parse_args()
    scores = OUT / "scores.csv"

    if not args.report:
        from detectors.gend_detector import GenDDetector

        videos = select_videos()
        print(f"{len(videos)} videos: {sum(v['label'] == 0 for v in videos)} real, {sum(v['label'] for v in videos)} fake", flush=True)
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda job: encode(*job), [(v, name) for name in VERSIONS for v in videos]))
        print("Encoded", flush=True)
        detector = GenDDetector(MODEL)
        rows = []
        for version in VERSIONS:
            rows += score(videos, version, detector)
            print(f"Scored {version}", flush=True)
            if version == "control":
                shift = control_shift(rows)
                print(f"Sanity check, control - original median: real {shift[0]:+.4f}, fake {shift[1]:+.4f}", flush=True)
            with open(scores, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
            if max(abs(x) for x in shift.values()) > MAX_CONTROL_SHIFT:
                sys.exit("Sanity check failed: re-encoding alone changes the scores. Stopped.")
    rows = load_scores(scores)
    shift = control_shift(rows)
    print(f"Sanity check, control - original median: real {shift[0]:+.4f}, fake {shift[1]:+.4f} (limit {MAX_CONTROL_SHIFT})")
    report(rows)


if __name__ == "__main__":
    main()
