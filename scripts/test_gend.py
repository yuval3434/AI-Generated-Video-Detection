"""Run GenD on one video.  Usage: python scripts/test_gend.py path/to/video.mp4 [--model yermandy/GenD_PE_L]"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # project root

from detectors.gend_detector import GenDDetector  # noqa: E402


def temp_sample_frames(video_path: str, fps: float = 1, max_frames: int = 60) -> list[np.ndarray]:
    """TEMPORARY stand-in for utils/video.py (same signature), used only until that file exists."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {video_path}")
    step = max(1, round((cap.get(cv2.CAP_PROP_FPS) or 25.0) / fps))
    frames, idx = [], 0
    while len(frames) < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % step == 0:
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        idx += 1
    cap.release()
    return frames


try:
    from utils.video import sample_frames
except ImportError:
    sample_frames = temp_sample_frames
    print("utils/video.py not found - using the temporary sample_frames from this script")

parser = argparse.ArgumentParser()
parser.add_argument("video")
parser.add_argument("--model", help="Hugging Face model id (default: gend.model in config.yaml)")
args = parser.parse_args()

detector = GenDDetector(args.model, sample_frames=sample_frames)
print(f"Model: {detector.model_id} on {detector.device}")
result = detector.predict(args.video)
result.pop("faces", None)  # images, not printable as JSON
result["per_frame"] = [round(p, 4) for p in result["per_frame"]]
print(json.dumps(result, indent=2))
