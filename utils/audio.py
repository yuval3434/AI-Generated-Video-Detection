"""Audio helper: get the sound out of a video."""

import subprocess

import imageio_ffmpeg
import numpy as np

SAMPLE_RATE = 16000


def extract_audio(video_path: str) -> np.ndarray | None:
    """Return the first audio track as 16 kHz mono float32 samples (-1 to 1), or None if there is no audio track."""
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    info = subprocess.run([ffmpeg, "-hide_banner", "-i", video_path], capture_output=True, timeout=30).stderr
    if b"Audio:" not in info:
        return None
    # 0:a:0 = first audio track. iPhone videos can have a second one in a format ffmpeg may not decode.
    result = subprocess.run(
        [ffmpeg, "-loglevel", "error", "-i", video_path, "-map", "0:a:0",
         "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
        capture_output=True, timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError("Could not read the audio from the video.")
    return np.frombuffer(result.stdout, np.float32)
