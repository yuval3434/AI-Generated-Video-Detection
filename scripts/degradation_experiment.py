"""Test whether small faces and compression change GenD_PE_L scores, on re-encoded versions of the same videos.

Takes every SDFVD video with a median face height above 300 px, writes five versions of it, scores them with
GenDDetector as it is, and checks the rules written in docs/results.md. Needs results/false_alarms/videos.csv
(scripts/analyze_false_alarms.py). Everything is written to results/degradation/ (not in git).

Usage (from the repository root):
    python scripts/degradation_experiment.py             encode, score with GenD_PE_L and report
    python scripts/degradation_experiment.py --report    only report again from the saved scores
    python scripts/degradation_experiment.py --model yermandy/GenD_CLIP_L_14    score the same files with another model
    python scripts/degradation_experiment.py --compare   one table for all models, with AUROC differences to GenD_PE_L
    python scripts/degradation_experiment.py --combine   the same table for averages of GenD_PE_L and GenD_CLIP_L_14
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

from compare_ensemble import latest_csv  # noqa: E402
from evaluate import FAKE_ABOVE, REAL_BELOW, read_csv  # noqa: E402

OUT = ROOT / "results" / "degradation"
MODEL = "yermandy/GenD_PE_L"
MODELS = ["GenD_PE_L", "GenD_CLIP_L_14", "GenD_DINOv3_L"]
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


def pair_id(file):
    """Every SDFVD fake vsN is a face swap of the real clip vN, so both get the same id."""
    return int("".join(c for c in Path(file).stem if c.isdigit()))


def scores_path(model):
    return OUT / f"scores_{model.split('/')[-1]}.csv"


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


def score_model(model):
    """Score the files already encoded and measured for GenD_PE_L with another model."""
    from detectors.gend_detector import GenDDetector

    original = {r["file"]: r["prob"] for r in read_csv(latest_csv(ROOT / "results", model.split("/")[-1]))}
    detector = GenDDetector(model)
    rows = load_scores(scores_path(MODEL))
    for i, r in enumerate(rows, 1):
        result = detector.predict(str(version_path(r["version"], r["file"])))
        if result["frames_with_face"] != int(r["frames_with_face"]):
            sys.exit(f"{r['version']} {r['file']}: different number of face frames than with {MODEL}")
        r.update(original_prob=original[r["file"]], prob=result["prob"],
                 per_frame=json.dumps([round(p, 4) for p in result["per_frame"]]))
        if i % 40 == 0:
            print(f"Scored {i} of {len(rows)}", flush=True)
    save_scores(rows, scores_path(model))


def auroc_difference(rows, baseline, n=1000, seed=0):
    """AUROC(rows) - AUROC(baseline) on the same videos, with a 95% interval that resamples real/fake pairs together."""
    a, b = ({(pair_id(r["file"]), r["label"]): r["prob"] for r in x} for x in (rows, baseline))
    pairs = sorted({p for p, _ in a})
    if set(a) != set(b) or len(a) != 2 * len(pairs):
        raise ValueError("Both models need the real and the fake video of the same pairs")
    scores = [np.array([[m[p, y] for p in pairs] for y in (0, 1)]) for m in (a, b)]  # per model: label x pair
    labels = np.repeat([0, 1], len(pairs))

    def difference(i):
        first, second = (roc_auc_score(labels, m[:, i].ravel()) for m in scores)
        return first - second

    rng = np.random.default_rng(seed)
    samples = [difference(rng.integers(len(pairs), size=len(pairs))) for _ in range(n)]
    return (difference(np.arange(len(pairs))), *np.percentile(samples, [2.5, 97.5]))


def compare_models():
    data = {m: load_scores(scores_path(m)) for m in MODELS}
    print(f"| Version | Model | AUROC | Real > {FAKE_ABOVE} | Fake < {REAL_BELOW} | Median prob real / fake | AUROC - PE (95%) |")
    print("|" + "---|" * 7)
    for version in VERSIONS:
        part = {m: [r for r in rows if r["version"] == version] for m, rows in data.items()}
        for m, rows in part.items():
            real, fake = ([r["prob"] for r in rows if r["label"] == y] for y in (0, 1))
            auroc = roc_auc_score([r["label"] for r in rows], [r["prob"] for r in rows])
            diff = "-" if m == MODELS[0] else "{:+.3f} ({:+.3f} to {:+.3f})".format(*auroc_difference(rows, part[MODELS[0]]))
            print(f"| {version} | {m} | {auroc:.3f} | {sum(p > FAKE_ABOVE for p in real)} of {len(real)} "
                  f"| {sum(p < REAL_BELOW for p in fake)} of {len(fake)} "
                  f"| {statistics.median(real):.3f} / {statistics.median(fake):.3f} | {diff} |")
    print("\nControl - original median prob (real, fake):")
    for m, rows in data.items():
        print(f"  {m}: " + ", ".join(f"{x:+.3f}" for x in control_shift(rows).values()))


COMBINATIONS = {"mean PE+CLIP": 0.5, "0.7*PE + 0.3*CLIP": 0.7}  # weight of PE, the rest is CLIP
MAX_CLEAN_LOSS = -0.03


def combine_rows(pe, clip, weight):
    """PE rows with prob = weight * PE + (1 - weight) * CLIP, matched by version and file."""
    other = {(r.get("version"), r["file"]): r["prob"] for r in clip}
    return [{**r, "prob": weight * r["prob"] + (1 - weight) * other[r.get("version"), r["file"]]} for r in pe]


def rule_combination(clean, moderate):
    """Both arguments are (difference, low, high) of the AUROC difference to PE."""
    return clean[1] > MAX_CLEAN_LOSS and moderate[1] > 0


def compare_combinations():
    pe, clip = (load_scores(scores_path(m)) for m in MODELS[:2])
    clean_pe, clean_clip = (read_csv(latest_csv(ROOT / "results", m)) for m in MODELS[:2])
    sets = {"clean, all videos": (clean_pe, clean_clip)}
    for version in VERSIONS:
        sets[version] = tuple([r for r in rows if r["version"] == version] for rows in (pe, clip))
    print(f"| Videos | Option | AUROC | Real > {FAKE_ABOVE} | Fake < {REAL_BELOW} | AUROC - PE (95%) |")
    print("|" + "---|" * 6)
    differences = {}
    for name, (a, b) in sets.items():
        options = {"PE": a, "CLIP": b, **{c: combine_rows(a, b, w) for c, w in COMBINATIONS.items()}}
        for option, rows in options.items():
            real, fake = ([r["prob"] for r in rows if r["label"] == y] for y in (0, 1))
            auroc = roc_auc_score([r["label"] for r in rows], [r["prob"] for r in rows])
            text = "-"
            if option != "PE":
                differences[name, option] = d = auroc_difference(rows, a)
                text = "{:+.3f} ({:+.3f} to {:+.3f})".format(*d)
            print(f"| {name} | {option} | {auroc:.3f} | {sum(p > FAKE_ABOVE for p in real)} of {len(real)} "
                  f"| {sum(p < REAL_BELOW for p in fake)} of {len(fake)} | {text} |")
    print()
    for c in COMBINATIONS:
        clean, moderate = differences["clean, all videos", c], differences["moderate", c]
        print(f"{c}: a) clean lower end {clean[1]:+.4f} (limit {MAX_CLEAN_LOSS}), b) moderate lower end {moderate[1]:+.4f} (limit 0) "
              f"-> {'candidate' if rule_combination(clean, moderate) else 'not a candidate'}")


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


def save_scores(rows, path):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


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
    parser.add_argument("--model", default=MODEL, help="score the encoded files with this model")
    parser.add_argument("--compare", action="store_true", help="compare all models from their saved scores")
    parser.add_argument("--combine", action="store_true", help="compare averages of PE_L and CLIP from the saved scores")
    args = parser.parse_args()
    if args.combine:
        return compare_combinations()
    if args.compare:
        return compare_models()
    if args.model != MODEL and not args.report:
        return score_model(args.model)
    scores = scores_path(args.model)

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
            save_scores(rows, scores)
            if max(abs(x) for x in shift.values()) > MAX_CONTROL_SHIFT:
                sys.exit("Sanity check failed: re-encoding alone changes the scores. Stopped.")
    rows = load_scores(scores)
    shift = control_shift(rows)
    print(f"Sanity check, control - original median: real {shift[0]:+.4f}, fake {shift[1]:+.4f} (limit {MAX_CONTROL_SHIFT})")
    report(rows)


if __name__ == "__main__":
    main()
