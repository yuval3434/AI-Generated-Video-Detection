import os
import subprocess
import wave

import imageio_ffmpeg
import pytest

from utils.audio import extract_audio, read_wav


@pytest.fixture
def tiny_video_with_audio(tiny_video, tmp_path):
    """The tiny 3-second video plus a 440 Hz stereo tone at 44.1 kHz."""
    path = tmp_path / "tiny_audio.mp4"
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-i", tiny_video,
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=44100:duration=3",
                    "-ac", "2", "-c:v", "copy", "-c:a", "aac", str(path)], check=True, capture_output=True)
    return str(path)


def test_extracts_mono_16khz(tiny_video_with_audio):
    wav_path = extract_audio(tiny_video_with_audio)
    with wave.open(wav_path) as f:
        assert (f.getnchannels(), f.getframerate()) == (1, 16000)
        assert f.getnframes() / f.getframerate() == pytest.approx(3, abs=0.1)
    assert abs(read_wav(wav_path)).max() > 0.05  # the tone is there, not silence
    os.remove(wav_path)


def test_video_without_audio_returns_none(tiny_video):
    assert extract_audio(tiny_video) is None


def test_missing_and_broken_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        extract_audio(str(tmp_path / "missing.mp4"))
    broken = tmp_path / "broken.mp4"
    broken.write_text("not a video")
    with pytest.raises(ValueError):
        extract_audio(str(broken))
