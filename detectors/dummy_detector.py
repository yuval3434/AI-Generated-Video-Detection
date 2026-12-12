"""Fake detector that returns random results, for building and testing the dashboard."""

import random
import time

from detectors.base import Detector
from utils.video import sample_frames

NO_FACE_CHANCE = 0.2  # about 1 in 5 runs returns "no face"


class DummyDetector(Detector):
    def __init__(self, seed: int | None = None):
        self.rng = random.Random(seed)

    def predict(self, video_path: str) -> dict:
        start = time.time()
        frames = sample_frames(video_path)

        if self.rng.random() < NO_FACE_CHANCE:
            per_frame = []
        else:
            with_face = self.rng.randint(1, len(frames))
            per_frame = [self.rng.random() for _ in range(with_face)]

        return {
            "prob": sum(per_frame) / len(per_frame) if per_frame else None,
            "frames_checked": len(frames),
            "frames_with_face": len(per_frame),
            "per_frame": per_frame,
            "time_sec": time.time() - start,
        }
