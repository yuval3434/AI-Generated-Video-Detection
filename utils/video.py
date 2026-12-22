"""Video helpers shared by the dashboard and the detectors."""

import cv2
import numpy as np

DEFAULT_FPS = 30.0


def _open(video_path: str) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video file: {video_path}")
    return cap


def _native_fps(cap: cv2.VideoCapture) -> float:
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and fps > 0 else DEFAULT_FPS


def _sampling_step(cap: cv2.VideoCapture, fps: float) -> int:
    """Take every how-many-th frame to get ~fps frames per second."""
    return max(1, round(_native_fps(cap) / fps))


def sample_frames(video_path: str, fps: float = 1, max_frames: int = 60) -> list[np.ndarray]:
    """Return up to max_frames RGB uint8 frames, shape (H, W, 3), taken at ~fps per second."""
    cap = _open(video_path)
    try:
        step = _sampling_step(cap, fps)
        frames, index = [], 0
        while len(frames) < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if index % step == 0:
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            index += 1
    finally:
        cap.release()

    if not frames:
        raise ValueError(f"No frames could be read from video: {video_path}")
    return frames


def frame_times(video_path: str, n_frames: int, fps: float = 1) -> list[float]:
    """Return the time in seconds of the first n_frames frames that sample_frames picks at the same fps."""
    cap = _open(video_path)
    try:
        step, native_fps = _sampling_step(cap, fps), _native_fps(cap)
    finally:
        cap.release()
    return [i * step / native_fps for i in range(n_frames)]


def video_duration(video_path: str) -> float | None:
    """Return the video length in seconds, or None if it can't be determined."""
    cap = _open(video_path)
    try:
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
    finally:
        cap.release()
    if count and count > 0 and fps and fps > 0:
        return count / fps
    return None
