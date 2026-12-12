import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]  # project packages + scripts/evaluate.py

COLORS_BGR = [(0, 0, 255), (0, 255, 0), (255, 0, 0)]  # red, green, blue - one second each


@pytest.fixture
def tiny_video(tmp_path):
    """3-second, 30 fps, 64x48 video: second 0 is red, 1 is green, 2 is blue."""
    path = tmp_path / "tiny.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (64, 48))
    for color in COLORS_BGR:
        for _ in range(30):
            writer.write(np.full((48, 64, 3), color, np.uint8))
    writer.release()
    return str(path)
