"""Audio helpers for the voice check."""

import os
import subprocess
import tempfile
import wave

import imageio_ffmpeg
import numpy as np

SAMPLE_RATE = 16000  # both voice models expect 16 kHz mono


def extract_audio(video_path: str) -> str | None:
    """Save the audio as a temporary 16 kHz mono wav and return its path (the caller deletes it).

    Works on video and audio files. Returns None if the file has no audio track.
    """
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()  # bundled ffmpeg, no system install needed
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"File not found: {video_path}")

    info = subprocess.run([ffmpeg, "-hide_banner", "-i", video_path], capture_output=True).stderr
    if b"Stream #" not in info:
        raise ValueError(f"Not a readable video or audio file: {video_path}")
    if b"Audio:" not in info:
        return None

    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    command = [ffmpeg, "-y", "-i", video_path, "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE),
               "-c:a", "pcm_s16le", wav_path]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        os.remove(wav_path)
        raise ValueError(f"Could not extract audio from: {video_path}")
    return wav_path


def read_wav(wav_path: str) -> np.ndarray:
    """Read a wav made by extract_audio as float32 samples between -1 and 1."""
    with wave.open(wav_path, "rb") as f:
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype=np.int16)
    return samples.astype(np.float32) / 32768
