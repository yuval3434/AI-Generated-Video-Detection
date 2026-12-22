import numpy as np
import pytest

from detectors.voice_detector import AASIST4, AASIST4_WINDOW, VoiceDetector, aasist4_input, split_chunks
from utils.audio import SAMPLE_RATE

TONE = 0.3 * np.sin(np.arange(4 * SAMPLE_RATE) * 0.17).astype(np.float32)  # 4 seconds
SILENCE = np.zeros_like(TONE)


def test_split_chunks_skips_silence_and_short_leftover():
    samples = np.concatenate([TONE, SILENCE, TONE, TONE[:SAMPLE_RATE // 2]])
    assert [len(c) for c in split_chunks(samples, 4)] == [4 * SAMPLE_RATE] * 2


def test_quiet_recording_is_not_silence():
    assert len(split_chunks(np.concatenate([TONE, TONE]) * 0.003, 4)) == 2  # like the quiet FLEURS clips


@pytest.fixture
def detector():
    """A VoiceDetector without a model: every chunk gets the next score from the list."""
    d = VoiceDetector.__new__(VoiceDetector)
    d.model_id, d.chunk_sec = "test", 4.0
    scores = iter([0.2, 0.8])
    d.fake_prob = lambda chunk: next(scores)
    return d


def test_prob_is_mean_of_chunks(detector, monkeypatch):
    monkeypatch.setattr("detectors.voice_detector.extract_audio", lambda path: np.concatenate([TONE, TONE]))
    result = detector.predict("x.wav")
    assert set(result) == {"prob", "per_chunk", "chunk_sec", "time_sec", "model"}
    assert result["per_chunk"] == [0.2, 0.8]
    assert result["prob"] == pytest.approx(0.5)


def test_silence_gives_none(detector, monkeypatch):
    monkeypatch.setattr("detectors.voice_detector.extract_audio", lambda path: SILENCE)
    assert detector.predict("x.wav")["prob"] is None


def test_no_audio_track_gives_none(detector, tiny_video, monkeypatch):
    monkeypatch.setattr("detectors.voice_detector.extract_audio", lambda path: None)
    assert detector.predict(tiny_video)["prob"] is None


def test_aasist4_input_fills_the_window():
    x = aasist4_input(TONE[:SAMPLE_RATE])
    assert x.shape == (AASIST4_WINDOW,) and x.dtype == np.float32
    assert x[1] == pytest.approx(TONE[1] - 0.97 * TONE[0])
    assert (x[SAMPLE_RATE:2 * SAMPLE_RATE] == x[:SAMPLE_RATE]).all()  # a short chunk is repeated


def test_aasist4_chunk_length_is_fixed():
    with pytest.raises(ValueError):
        VoiceDetector(AASIST4, chunk_sec=8)
