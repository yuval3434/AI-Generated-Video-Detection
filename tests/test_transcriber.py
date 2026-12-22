from types import SimpleNamespace

import numpy as np

from utils.transcriber import Transcriber, split_sentences


def words(*items):
    return [SimpleNamespace(word=w, start=s, end=e) for w, s, e in items]


def fake_transcriber(language, duration_after_vad=1.0):
    """A Transcriber with a fake model, so the tests don't download anything."""
    t = Transcriber.__new__(Transcriber)
    segments = [SimpleNamespace(words=words((" Hi.", 0, 1)))]
    info = SimpleNamespace(language=language, duration_after_vad=duration_after_vad)
    t.model = SimpleNamespace(transcribe=lambda *a, **k: (segments, info))
    return t


AUDIO = np.zeros(16000, np.float32)


def test_split_at_punctuation_and_pauses():
    result = split_sentences(words((" Hello", 0, 0.5), (" there.", 0.5, 1), (" How", 1.1, 1.3), (" are", 1.3, 1.5),
                                   (" You", 4, 4.5)))
    assert result == [
        {"start": 0, "end": 1, "text": "Hello there."},
        {"start": 1.1, "end": 1.5, "text": "How are"},
        {"start": 4, "end": 4.5, "text": "You"},
    ]


def test_supported_language():
    assert fake_transcriber("he").transcribe(AUDIO) == {
        "language": "he", "sentences": [{"start": 0, "end": 1, "text": "Hi."}]}


def test_unsupported_language_has_no_sentences():
    assert fake_transcriber("fr").transcribe(AUDIO) == {"language": "fr", "sentences": []}


def test_no_speech():
    empty = {"language": None, "sentences": []}
    assert fake_transcriber("en", duration_after_vad=0).transcribe(AUDIO) == empty
    assert fake_transcriber("en").transcribe(AUDIO[:0]) == empty
