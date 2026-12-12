"""Shared detector interface (agreed by the team - do not change)."""


class Detector:
    def predict(self, video_path: str) -> dict:
        """Return {"prob": float 0-1 (1 = fake), "frames_checked": int,
        "frames_with_face": int, "per_frame": list[float], "time_sec": float}."""
        raise NotImplementedError
