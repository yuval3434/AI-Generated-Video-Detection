"""Read a video, sample frames, and crop faces."""

from dataclasses import dataclass

import cv2
import numpy as np

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)


@dataclass
class VideoInfo:
    fps: float
    frame_count: int
    duration_sec: float
    width: int
    height: int


def get_video_info(path: str) -> VideoInfo:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError("Could not open the video file.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    cap.release()
    if fps <= 0 or count <= 0:
        raise ValueError("The video has no readable frames.")
    return VideoInfo(fps, count, count / fps, width, height)


def sample_frames(path: str, num_frames: int = 16) -> list[tuple[float, np.ndarray]]:
    """Return (time_in_seconds, BGR frame) for frames spread evenly over the video."""
    info = get_video_info(path)
    indexes = np.linspace(0, info.frame_count - 1, num=min(num_frames, info.frame_count))
    indexes = sorted(set(int(i) for i in indexes))

    cap = cv2.VideoCapture(path)
    frames = []
    for idx in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if ok:
            frames.append((idx / info.fps, frame))
    cap.release()
    return frames


def crop_largest_face(frame: np.ndarray, margin: float = 0.25) -> np.ndarray | None:
    """Find the largest face in the frame and return it as an RGB crop, or None."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    if len(faces) == 0:
        return None

    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    mx, my = int(w * margin), int(h * margin)
    h_img, w_img = frame.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(w_img, x + w + mx), min(h_img, y + h + my)
    crop = frame[y0:y1, x0:x1]
    return cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
