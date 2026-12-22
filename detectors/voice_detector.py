"""Voice deepfake detector: is the speech cloned or synthetic?

Standalone for now. To be wrapped by the shared Check interface once that is on main.
"""

import os
import time

import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from utils.audio import SAMPLE_RATE, extract_audio, read_wav

# fake_label comes from each model's config.json. Both models have fake = 0, real = 1 (the opposite of our labels).
# Revisions are pinned so an update on Hugging Face cannot change our results. AIRealNet also runs Python code
# from its repository (trust_remote_code): read the new modeling.py before changing its revision.
MODELS = {
    "Modotte/AIRealNet-Audio": {
        "fake_label": "AIVoice", "revision": "255f89e28a0a2320da4733776b40db669761bc65", "remote_code": True},
    "MelodyMachine/Deepfake-audio-detection-V2": {
        "fake_label": "fake", "revision": "de3cde5a29c449bb5268814e421b46bf6ebdcd72", "remote_code": False},
}
DEFAULT_MODEL = "Modotte/AIRealNet-Audio"
DEFAULT_CHUNK_SEC = 8.0  # 4 s missed more clones, 12 s gave more false alarms (docs/results.md)
# A chunk is silent if it is much quieter than the loudest chunk of the same file (speech can be recorded very
# quietly, so a fixed level alone drops real speech), or below a tiny absolute level (about -70 dBFS).
SILENCE_RATIO = 0.1
SILENCE_RMS = 0.0003
MIN_CHUNK_SEC = 1.0  # a shorter leftover at the end is skipped


def best_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def split_chunks(samples: np.ndarray, chunk_sec: float) -> list[np.ndarray]:
    """Cut the audio into chunks and drop silent ones. This checks loudness only, so music is kept too."""
    size = int(chunk_sec * SAMPLE_RATE)
    chunks = [samples[i:i + size] for i in range(0, len(samples), size)]
    chunks = [c for c in chunks if len(c) >= MIN_CHUNK_SEC * SAMPLE_RATE]
    loudness = [np.sqrt(np.mean(c ** 2)) for c in chunks]
    threshold = max(SILENCE_RMS, SILENCE_RATIO * max(loudness, default=0))
    return [c for c, rms in zip(chunks, loudness) if rms >= threshold]


class VoiceDetector:
    def __init__(self, model_id: str = DEFAULT_MODEL, chunk_sec: float = DEFAULT_CHUNK_SEC, device: str | None = None):
        spec = MODELS[model_id]
        self.model_id, self.chunk_sec = model_id, chunk_sec
        self.device = device or best_device()
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=spec["revision"])
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_id, revision=spec["revision"], trust_remote_code=spec["remote_code"]).eval().to(self.device)
        self.fake_index = {name: int(i) for i, name in self.model.config.id2label.items()}[spec["fake_label"]]

    @torch.no_grad()
    def fake_prob(self, chunk: np.ndarray) -> float:
        inputs = self.extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(self.device)
        return self.model(**inputs).logits.softmax(dim=-1)[0, self.fake_index].item()

    def predict(self, audio_or_video_path: str) -> dict:
        """prob: 0-1 (1 = fake), mean over the chunks. None if there is no audio track or only silence."""
        start = time.perf_counter()
        wav_path = extract_audio(audio_or_video_path)
        per_chunk = []
        if wav_path:
            try:
                per_chunk = [self.fake_prob(c) for c in split_chunks(read_wav(wav_path), self.chunk_sec)]
            finally:
                os.remove(wav_path)
        return {
            "prob": float(np.mean(per_chunk)) if per_chunk else None,
            "per_chunk": per_chunk,
            "chunk_sec": self.chunk_sec,
            "time_sec": round(time.perf_counter() - start, 3),
            "model": self.model_id,
        }
