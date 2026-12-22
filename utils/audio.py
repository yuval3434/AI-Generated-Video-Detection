"""Audio helper: get the sound out of a video or audio file."""

import os
import subprocess

import imageio_ffmpeg
import numpy as np

SAMPLE_RATE = 16000


def extract_audio(video_path: str) -> np.ndarray | None:
    """Return the first audio track as 16 kHz mono float32 samples (-1 to 1), or None if there is no audio track.

    Raises FileNotFoundError if the file is missing and ValueError if it can't be read.
    """
    if not os.path.isfile(video_path):
        raise FileNotFoundError("The file was not found.")
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()  # bundled ffmpeg, no system install needed
    try:
        info = subprocess.run([ffmpeg, "-hide_banner", "-i", video_path], capture_output=True, timeout=30).stderr
        if b"Stream #" not in info:
            raise ValueError("The file is not a readable video or audio file.")
        if b"Audio:" not in info:
            return None
        # 0:a:0 = first audio track. iPhone videos can have a second one in a format ffmpeg may not decode.
        result = subprocess.run(
            [ffmpeg, "-loglevel", "error", "-i", video_path, "-map", "0:a:0",
             "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le", "-"],
            capture_output=True, timeout=120,
        )
    except subprocess.TimeoutExpired:
        raise ValueError("Reading the audio took too long.") from None
    if result.returncode != 0:
        raise ValueError("Could not read the audio from the file.")
    return np.frombuffer(result.stdout, np.float32)
