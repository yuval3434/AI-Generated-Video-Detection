"""Match videos downloaded from WhatsApp to the SDFVD originals by their frames, not by file name.

Copies are compared only with originals of the same label. Every SDFVD fake is a face swap of a real clip in the same
set, so the whole frame of a fake and its real twin is almost identical: the face region is also checked against the
twin, to catch a copy that was put in the wrong folder. Any uncertain match stops the script and nothing is saved.

Usage (from the repository root):
    python scripts/match_whatsapp.py --prepare   copy the 40 originals to results/whatsapp_send/real and /fake
    python scripts/match_whatsapp.py --check     test the matching on the files of degradation_experiment.py
    python scripts/match_whatsapp.py             match data/whatsapp/real and /fake, save results/whatsapp_matches.csv
"""

import argparse
import csv
import shutil
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from degradation_experiment import VERSIONS, pair_id, select_videos, version_path  # noqa: E402
from evaluate import VIDEO_EXTENSIONS  # noqa: E402

SEND, COPIES = ROOT / "results" / "whatsapp_send", ROOT / "data" / "whatsapp"
MATCHES = ROOT / "results" / "whatsapp_matches.csv"
POINTS = (0.1, 0.3, 0.5, 0.7, 0.9)  # relative positions in the video, so another frame rate still lines up
MAX_DISTANCE = 8.0  # mean grey level difference (0-255) of the whole frame
MIN_MARGIN = 2.0    # the second best original must be at least this many times further away
MAX_TWIN_RATIO = 0.8  # face distance to the match / face distance to its real or fake twin


def read_points(path):
    """Grey frames at POINTS. Reads the file in order, because seeking is not exact in every codec."""
    cap = cv2.VideoCapture(str(path))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    wanted = [int(count * p) for p in POINTS]
    frames, i = [], 0
    while len(frames) < len(wanted):
        ok, frame = cap.read()
        if not ok:
            break
        if i == wanted[len(frames)]:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        i += 1
    cap.release()
    if len(frames) < len(wanted):
        raise ValueError(f"Could not read {path}")
    return frames


def whole(frames):
    return np.array([cv2.resize(f, (64, 64), interpolation=cv2.INTER_AREA) for f in frames], dtype=float)


def face_region(frames, boxes):
    """The part of each frame inside a relative box (x1, y1, x2, y2 from 0 to 1)."""
    out = []
    for f, (x1, y1, x2, y2) in zip(frames, boxes):
        h, w = f.shape
        part = f[int(y1 * h):max(int(y2 * h), int(y1 * h) + 1), int(x1 * w):max(int(x2 * w), int(x1 * w) + 1)]
        out.append(cv2.resize(part, (64, 64), interpolation=cv2.INTER_AREA))
    return np.array(out, dtype=float)


def distance(a, b):
    return float(np.abs(a - b).mean())


def face_boxes(frames, face_detector):
    """Relative box of the largest face per frame. Frames without a face use the box of another frame."""
    boxes = []
    for f in frames:
        found, _ = face_detector.detect(cv2.cvtColor(f, cv2.COLOR_GRAY2BGR))
        if len(found):
            b = found[np.argmax((found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1]))][:4]
            boxes.append(np.clip(b / np.array([f.shape[1], f.shape[0]] * 2), 0, 1))
        else:
            boxes.append(None)
    known = [b for b in boxes if b is not None]
    if not known:
        raise ValueError("No face found in an original video")
    return [known[0] if b is None else b for b in boxes]


def load_originals():
    from detectors.gend_detector import load_face_detector

    videos = select_videos()
    with ThreadPoolExecutor(4) as pool:
        frames = list(pool.map(lambda v: read_points(ROOT / "data" / v["file"]), videos))
    face_detector = load_face_detector()
    originals = {}
    for v, f in zip(videos, frames):
        boxes = face_boxes(f, face_detector)
        originals[v["file"]] = {"label": v["label"], "whole": whole(f), "boxes": boxes, "face": face_region(f, boxes)}
    return originals


def find_twin(file, originals):
    """The real original of a fake, or the other way round."""
    return next(f for f, o in originals.items() if pair_id(f) == pair_id(file) and o["label"] != originals[file]["label"])


def match(frames, label, originals):
    """Best original of the same label, with the reasons why the match is uncertain (empty = certain)."""
    small = whole(frames)
    ranked = sorted((distance(small, o["whole"]), f) for f, o in originals.items() if o["label"] == label)
    (best, file), second = ranked[0], ranked[1][0]
    own, twin = originals[file], originals[find_twin(file, originals)]
    region = face_region(frames, own["boxes"])
    # The twin is cut with the same box, so both distances compare the same part of the picture
    twin_ratio = distance(region, own["face"]) / max(distance(region, twin["face_in_twin_box"]), 1e-9)
    problems = []
    if best > MAX_DISTANCE:
        problems.append(f"no close original (distance {best:.1f})")
    if second < MIN_MARGIN * best:
        problems.append(f"two originals are close ({best:.1f} and {second:.1f})")
    if twin_ratio > MAX_TWIN_RATIO:
        problems.append(f"the face does not fit the {'fake' if label else 'real'} version (ratio {twin_ratio:.2f}): wrong folder?")
    return {"original": file, "distance": best, "margin": second / max(best, 1e-9), "twin_ratio": twin_ratio, "problems": problems}


def add_twin_faces(originals):
    """Cut every original with the face boxes of its twin."""
    frames = {f: read_points(ROOT / "data" / f) for f in originals}
    for f, o in originals.items():
        o["face_in_twin_box"] = face_region(frames[f], originals[find_twin(f, originals)]["boxes"])
    return originals


def match_all(paths, originals):
    """Match (path, label) pairs. Two copies of one original are both marked as uncertain."""
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(lambda x: match(read_points(x[0]), x[1], originals), paths))
    counts = Counter(r["original"] for r in results)
    for r in results:
        if counts[r["original"]] > 1:
            r["problems"].append(f"{counts[r['original']]} copies match {r['original']}")
    return results


def prepare():
    for v in select_videos():
        target = SEND / v["file"]  # v["file"] starts with real/ or fake/
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / "data" / v["file"], target)
    for name in ("real", "fake"):
        (COPIES / name).mkdir(parents=True, exist_ok=True)
        print(f"{SEND / name}: {len(list((SEND / name).glob('*.mp4')))} videos to send -> download into {COPIES / name}")


def check():
    """Known answers: every re-encoded file must find its original, and must be stopped if its label is wrong."""
    originals = add_twin_faces(load_originals())
    failed = False
    print(f"{'version':24s} correct  wrong  stopped | wrong folder: stopped | max distance  min margin  max twin ratio  min in wrong folder")
    for version in VERSIONS:
        right = [(version_path(version, f), o["label"]) for f, o in originals.items()]
        results = match_all(right, originals)
        swapped = match_all([(p, 1 - y) for p, y in right], originals)
        certain = [(r, f) for r, f in zip(results, originals) if not r["problems"]]
        wrong = sum(r["original"] != f for r, f in certain)
        caught = sum(bool(r["problems"]) for r in swapped)
        failed |= wrong > 0 or len(certain) < len(results) or caught < len(swapped)
        print(f"{version:24s} {len(certain) - wrong:7d} {wrong:6d} {len(results) - len(certain):8d} | {caught:12d} of {len(swapped):3d}    "
              f"| {max(r['distance'] for r in results):12.2f} {min(r['margin'] for r in results):11.2f} "
              f"{max(r['twin_ratio'] for r in results):15.2f} {min(r['twin_ratio'] for r in swapped):20.2f}")
    sys.exit("Check failed" if failed else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prepare", action="store_true", help="copy the originals to results/whatsapp_send/")
    parser.add_argument("--check", action="store_true", help="test the matching on files with known answers")
    args = parser.parse_args()
    if args.prepare:
        return prepare()
    if args.check:
        return check()

    paths = [(p, y) for y, name in enumerate(("real", "fake")) for p in sorted((COPIES / name).glob("*"))
             if p.suffix.lower() in VIDEO_EXTENSIONS]
    if not paths:
        sys.exit(f"No videos in {COPIES / 'real'} or {COPIES / 'fake'}")
    originals = add_twin_faces(load_originals())
    results = match_all(paths, originals)
    bad = [(p, r) for (p, _), r in zip(paths, results) if r["problems"]]
    for p, r in bad:
        print(f"UNCERTAIN {p.parent.name}/{p.name}: " + "; ".join(r["problems"]))
    if bad:
        sys.exit(f"{len(bad)} of {len(paths)} matches are uncertain. Nothing was saved.")
    with open(MATCHES, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["copy", "original", "label", "distance", "margin", "twin_ratio"])
        for (p, y), r in zip(paths, results):
            writer.writerow([p.relative_to(ROOT / "data").as_posix(), r["original"], y,
                             *(round(r[k], 3) for k in ("distance", "margin", "twin_ratio"))])
    missing = sorted(set(originals) - {r["original"] for r in results})
    print(f"Matched {len(paths)} copies, saved {MATCHES}. Originals without a copy: {missing or 'none'}")


if __name__ == "__main__":
    main()
