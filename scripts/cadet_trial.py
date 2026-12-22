"""Feasibility test of CaDet (https://github.com/showlab/vae-rhythm) on fully AI-generated video.

Runs in its own environment, not in the project's .venv, because CaDet needs other packages. Default folder: ~/cadet_test with
    venv/        Python environment        vae-rhythm/  official code        weights/  Jack97/CaDet (seed0, seed1, seed2)
    dinov3/      timm DINOv3 ViT-L/16      bench/       frontier-image-video-bench-2026-10 (videos and metadata.csv)

CaDet keeps two DINOv3 models on the GPU (about 3 GB). To fit a 4 GB GPU, this script scores all videos with one path,
frees it, and then loads the other. The preprocessing and the score formula are those of the official detector.py.

Usage (from the repository root, with the Python of cadet_test/venv):
    python scripts/cadet_trial.py sanity    # 2 real + 2 AI videos: split run against the official code, VRAM and time
    python scripts/cadet_trial.py score     # all 402 benchmark files with the official code -> results/cadet/scores_seed0.csv
    python scripts/cadet_trial.py report    # futility check on the saved scores (works in the project's .venv too)
"""

import argparse
import csv
import gc
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "cadet"  # not in git
MB = 1024 ** 2
SCORES = OUT / "scores_seed0.csv"
STOP_BELOW = {"original": 0.75, "messenger": 0.60}  # futility rule in docs/results.md
RESAMPLES = 2000


def setup(home):
    """Make the official package importable and load DINOv3 from the local file instead of downloading it again."""
    sys.path.insert(0, str(home / "vae-rhythm"))
    import timm
    from vae_rhythm.cadet import models

    weights = home / "dinov3" / "model.safetensors"
    models.dinov3 = lambda pretrained=True: timm.create_model(
        models.TIMM_ID, pretrained=pretrained, num_classes=0, pretrained_cfg_overlay={"file": str(weights)})


def read_metadata(bench):
    with open(bench / "metadata.csv", newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["media"] == "video"]


def sanity_rows(rows):
    """First two real originals and the first original of two different generators, by id. Fixed before scoring."""
    originals = sorted((r for r in rows if r["variant"] == "original"), key=lambda r: r["id"])
    real = [r for r in originals if r["label"] == "real"][:2]
    ai = {}
    for r in originals:
        if r["label"] == "ai":
            ai.setdefault(r["generator"], r)
    return real + sorted(ai.values(), key=lambda r: r["id"])[:2]


def free_gpu():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def peak_mb():
    return {"allocated": torch.cuda.max_memory_allocated() / MB, "reserved": torch.cuda.max_memory_reserved() / MB}


def normalise(x):
    from vae_rhythm.cadet.frames import IMNET_MEAN, IMNET_STD

    return (x - torch.tensor(IMNET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMNET_STD).view(1, 3, 1, 1)


def load_path(kind, weights):
    from vae_rhythm.cadet import detector, models

    model = models.ArtifactPath() if kind == "artifact" else models.SemanticPath(device="cuda")
    model = model.to("cuda").eval()
    name = f"{kind}_path"
    detector._load_partial(model, detector._load_tensors(detector._find(str(weights), name)), name)
    return model


@torch.no_grad()
def run_artifact(model, frames):
    """Generic and artifact logits, as in CaDet.score_frames."""
    x = torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2).float() / 255.0
    x = normalise(x[:, :, 16:240, 16:240]).unsqueeze(0).to("cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        a, b = model(x)
    return a.float().item(), b.float().item()


@torch.no_grad()
def run_semantic(model, frames):
    """Video logit of the semantic path, as in CaDet.score_frames."""
    from vae_rhythm.cadet.models import video_logit_from_frames

    x = torch.stack([torch.from_numpy(cv2.resize(f, (224, 224), interpolation=cv2.INTER_CUBIC)).permute(2, 0, 1).float() / 255.0
                     for f in frames])
    return float(video_logit_from_frames(model(normalise(x).to("cuda")), len(frames))[0])


def fuse(a, b, semantic, calibration):
    """The official score: z(semantic) + z(artifact path)."""
    h, fusion = calibration["heads"], calibration["fusion"]
    artifact = (a - h["A_mean"]) / h["A_std"] + (b - h["B_mean"]) / h["B_std"]
    z_semantic = (semantic - fusion["sem"][0]) / fusion["sem"][1]
    z_artifact = (artifact - fusion["art"][0]) / fusion["art"][1]
    return {"score": z_semantic + z_artifact, "z_semantic": z_semantic, "z_artifact": z_artifact}


def score_split(clips, weights):
    """Score every clip with one path at a time. Returns (scores, seconds per clip, peak VRAM per path)."""
    raw, seconds, peaks = {}, np.zeros(len(clips)), {}
    for kind, run in [("artifact", run_artifact), ("semantic", run_semantic)]:
        free_gpu()
        model = load_path(kind, weights)
        run(model, clips[0])  # warm-up, not timed
        raw[kind] = []
        for i, frames in enumerate(clips):
            start = time.perf_counter()
            raw[kind].append(run(model, frames))
            seconds[i] += time.perf_counter() - start
        peaks[kind] = peak_mb()
        del model
        free_gpu()
    calibration = json.loads((weights / "calibration.json").read_text())
    scores = [fuse(a, b, s, calibration) for (a, b), s in zip(raw["artifact"], raw["semantic"])]
    return scores, seconds, peaks


def sanity(home):
    from vae_rhythm.cadet.detector import CaDet
    from vae_rhythm.cadet.frames import FRAME_IDX, clip_frames

    rows = sanity_rows(read_metadata(home / "bench"))
    paths = [home / "bench" / r["file"] for r in rows]
    weights = home / "weights" / "seed0"
    free, total = torch.cuda.mem_get_info()
    print(f"GPU memory before loading: {free / MB:.0f} MB free of {total / MB:.0f} MB")

    clips, decode = [], []
    for path in paths:
        start = time.perf_counter()
        clips.append(clip_frames(str(path))[FRAME_IDX])
        decode.append(time.perf_counter() - start)
    scores, seconds, peaks = score_split(clips, weights)
    for kind, p in peaks.items():
        print(f"Split run, {kind} path: peak {p['allocated']:.0f} MB allocated, {p['reserved']:.0f} MB reserved")

    official = None
    try:
        free_gpu()
        detector = CaDet(str(weights))
        official = [detector.score_video(str(p)) for p in paths]
        p = peak_mb()
        print(f"Official code: peak {p['allocated']:.0f} MB allocated, {p['reserved']:.0f} MB reserved")
    except torch.cuda.OutOfMemoryError:
        print("Official code: out of GPU memory")

    results = []
    for i, (r, s) in enumerate(zip(rows, scores)):
        o = official[i] if official else {}
        results.append({"id": r["id"], "label": r["label"], "generator": r["generator"], **s,
                        **{f"official_{k}": o.get(k) for k in s},
                        "difference": s["score"] - o["score"] if o else None,
                        "decode_sec": decode[i], "model_sec": seconds[i]})
        difference = "n/a" if not o else f"{results[-1]['difference']:+.2e}"
        print(f"{r['id']} {r['label']:4} {r['generator'] or '-':18} score {s['score']:+.3f} (semantic {s['z_semantic']:+.3f}, "
              f"artifact {s['z_artifact']:+.3f}) split - official {difference}  decode {decode[i]:.2f} s, model {seconds[i]:.2f} s")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sanity.json").write_text(json.dumps({"videos": results, "peak_mb": peaks}, indent=1))
    print(f"Saved: {OUT / 'sanity.json'}")


def native_fps(path):
    import av

    with av.open(str(path)) as c:
        return float(c.streams.video[0].average_rate)


def score(home):
    """Score every file with the official model. Decoding runs in threads ahead of the GPU; finished rows are kept on restart."""
    from vae_rhythm.cadet.detector import CaDet
    from vae_rhythm.cadet.frames import FRAME_IDX, clip_frames

    def decode(row):
        path = home / "bench" / row["file"]
        try:
            return row, native_fps(path), clip_frames(str(path))[FRAME_IDX], ""
        except Exception as e:  # a broken file is reported, not hidden
            return row, None, None, f"{type(e).__name__}: {e}"

    OUT.mkdir(parents=True, exist_ok=True)
    done = {r["file"] for r in read_scores()} if SCORES.exists() else set()
    rows = [r for r in read_metadata(home / "bench") if r["file"] not in done]
    fields = ["file", "id", "label", "variant", "generator", "fps", "score", "z_semantic", "z_artifact", "error"]
    detector = CaDet(str(home / "weights" / "seed0"))
    print(f"Model loaded, {len(rows)} files to score", flush=True)
    with open(SCORES, "a", newline="", encoding="utf-8") as f, ThreadPoolExecutor(4) as pool:
        writer = csv.DictWriter(f, fields, extrasaction="ignore")
        if not done:
            writer.writeheader()
        for start in range(0, len(rows), 8):  # at most 8 decoded videos in memory
            for row, fps, frames, error in pool.map(decode, rows[start:start + 8]):
                result = detector.score_frames(frames) if frames is not None else {}  # = score_video(path)
                writer.writerow({**row, "fps": fps, **result, "error": error})
            f.flush()
            if start % 80 == 0:
                print(f"{start + 8}/{len(rows)}", flush=True)
    print(f"Saved: {SCORES}")


def read_scores():
    with open(SCORES, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def auroc_interval(real, ai, seed=0):
    """AUROC and its 95% bootstrap interval. Real and AI videos are resampled separately."""
    wins = (ai[None, :] > real[:, None]) + 0.5 * (ai[None, :] == real[:, None])  # AUROC = share of pairs won by the AI video
    rng = np.random.default_rng(seed)
    samples = [wins[np.ix_(rng.integers(0, len(real), len(real)), rng.integers(0, len(ai), len(ai)))].mean() for _ in range(RESAMPLES)]
    return wins.mean(), *np.percentile(samples, [2.5, 97.5])


def spearman_interval(x, y, seed=0):
    from scipy.stats import rankdata

    def spearman(a, b):
        return np.corrcoef(rankdata(a), rankdata(b))[0, 1]

    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(x), len(x))
        if len(set(x[i])) > 1:
            samples.append(spearman(x[i], y[i]))
    return spearman(x, y), *np.percentile(samples, [2.5, 97.5])


def futility(aurocs):
    """Variants whose AUROC is below the limit. Any of them stops the trial."""
    return [v for v, limit in STOP_BELOW.items() if aurocs[v] < limit]


def report():
    rows = read_scores()
    failed = [r for r in rows if r["error"]]
    print(f"{len(rows)} files, {len(failed)} could not be scored {[(r['file'], r['error']) for r in failed]}")
    aurocs = {}
    for variant in STOP_BELOW:
        part = {}
        for label in ("real", "ai"):
            chosen = [r for r in rows if r["variant"] == variant and r["label"] == label and not r["error"]]
            part[label] = {k: np.array([float(r[k]) for r in chosen]) for k in ("fps", "score", "z_semantic", "z_artifact")}
        real, ai = part["real"], part["ai"]
        print(f"\n== {variant}: {len(real['score'])} real, {len(ai['score'])} AI")
        for key in ("score", "z_semantic", "z_artifact"):
            a, low, high = auroc_interval(real[key], ai[key])
            print(f"AUROC {key:11} {a:.3f} ({low:.3f} to {high:.3f})")
            if key == "score":
                aurocs[variant] = a
        near = {l: p["score"][(p["fps"] > 23.9) & (p["fps"] < 25.1)] for l, p in part.items()}
        print("AUROC 24-25 fps   {:.3f} ({:.3f} to {:.3f})".format(*auroc_interval(near["real"], near["ai"])),
              f"with {len(near['real'])} real, {len(near['ai'])} AI")
        for label, p in part.items():
            q = " ".join(f"{v:+.2f}" for v in np.percentile(p["score"], [5, 25, 50, 75, 95]))
            print(f"{label:4} score, percentiles 5 25 50 75 95: {q}")
            print("     Spearman with fps {:+.3f} ({:+.3f} to {:+.3f})".format(*spearman_interval(p["fps"], p["score"])))
    stop = futility(aurocs)
    print(f"\nFutility rule: {'STOP, below the limit on ' + ', '.join(stop) if stop else 'continue to the fair version'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["sanity", "score", "report"])
    parser.add_argument("--home", type=Path, default=Path.home() / "cadet_test")
    args = parser.parse_args()
    if args.command == "report":
        return report()
    setup(args.home)
    {"sanity": sanity, "score": score}[args.command](args.home)


if __name__ == "__main__":
    main()
