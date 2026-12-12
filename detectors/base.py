# TEMPORARY - delete when merging; use Yuval's base.py / Liam's dummy_detector.py
"""Shared detector interface. Agreed by the team: do not change it."""


class Detector:
    def predict(self, video_path: str) -> dict:
        # returns {"prob": float 0-1 (1 = fake) or None if no face found,
        #          "frames_checked": int, "frames_with_face": int,
        #          "per_frame": list[float], "time_sec": float}
        raise NotImplementedError
