# TEMPORARY - delete when merging; use Yuval's base.py / Liam's dummy_detector.py
"""Dummy detector that returns random values. Used to test the evaluation script."""

import random
import time
from pathlib import Path

from detectors.base import Detector


class DummyDetector(Detector):
    def predict(self, video_path: str) -> dict:
        start = time.time()
        rng = random.Random(Path(video_path).name)  # same file -> same result
        frames_checked = 16
        frames_with_face = 0 if rng.random() < 0.1 else rng.randint(1, frames_checked)
        per_frame = [rng.random() for _ in range(frames_with_face)]
        prob = sum(per_frame) / len(per_frame) if per_frame else None
        return {
            "prob": prob,
            "frames_checked": frames_checked,
            "frames_with_face": frames_with_face,
            "per_frame": per_frame,
            "time_sec": time.time() - start,
        }
