import subprocess

import imageio_ffmpeg
import numpy as np

from utils.audio import SAMPLE_RATE, extract_audio


def test_audio_is_16khz_mono(tiny_video, tmp_path):
    path = str(tmp_path / "sound.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-i", tiny_video,
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3", "-ac", "2", path], check=True)
    audio = extract_audio(path)
    assert audio.dtype == np.float32 and audio.ndim == 1
    assert abs(len(audio) / SAMPLE_RATE - 3) < 0.2
    assert 0 < np.abs(audio).max() <= 1


def test_no_audio_track_returns_none(tiny_video):
    assert extract_audio(tiny_video) is None
