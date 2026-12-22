"""Speech to text with faster-whisper, on CPU."""

from pathlib import Path

import numpy as np
import yaml
from faster_whisper import WhisperModel

CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"
LANGUAGES = {"en": "English", "he": "Hebrew"}  # supported languages
MAX_PAUSE = 1.0  # seconds of silence that also end a sentence


def split_sentences(words) -> list[dict]:
    """Group words (with .start, .end, .word) into sentences, split at . ? ! or a long pause."""
    sentences, current = [], []
    for word in words:
        if current and word.start - current[-1].end > MAX_PAUSE:
            sentences.append(current)
            current = []
        current.append(word)
        if word.word.strip().endswith((".", "?", "!")):
            sentences.append(current)
            current = []
    if current:
        sentences.append(current)
    return [{"start": s[0].start, "end": s[-1].end, "text": "".join(w.word for w in s).strip()} for s in sentences]


class Transcriber:
    def __init__(self, model: str | None = None):
        model = model or yaml.safe_load(CONFIG.read_text())["transcription"]["model"]
        self.model = WhisperModel(model, device="cpu", compute_type="int8")  # int8 saves memory

    def transcribe(self, audio: np.ndarray) -> dict:
        """Return {"language": code like "en" or None if no speech, "sentences": [{"start", "end", "text"}]}.

        Times are in seconds. For a language not in LANGUAGES, sentences is empty."""
        if len(audio) == 0:
            return {"language": None, "sentences": []}
        # vad_filter skips parts without speech, where Whisper can invent text
        segments, info = self.model.transcribe(audio, vad_filter=True, word_timestamps=True)
        if info.duration_after_vad == 0:
            return {"language": None, "sentences": []}
        if info.language not in LANGUAGES:
            return {"language": info.language, "sentences": []}  # segments is lazy, so no time is spent on it
        return {"language": info.language, "sentences": split_sentences(w for s in segments for w in s.words)}
