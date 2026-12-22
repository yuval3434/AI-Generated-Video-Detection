"""Voice deepfake detector: is the speech cloned or synthetic?

Standalone for now. To be wrapped by the shared Check interface once that is on main.
"""

import importlib.util
import time

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

from utils.audio import SAMPLE_RATE, extract_audio

# In all models fake = 0, real = 1 (the opposite of our labels). fake_label comes from the model's config.json.
# Revisions are pinned so an update on Hugging Face cannot change our results. AASIST4 and AIRealNet also run Python
# code from their repositories: read the new model.py / modeling.py before changing a revision.
# chunk_sec: 4 s missed more clones with AIRealNet, 12 s gave more false alarms (docs/results.md).
AASIST4 = "lab260/AASIST4"  # license CC BY-NC 4.0: non-commercial use only
AASIST4_WINDOW = 64600  # samples (about 4 s), fixed by the model
MODELS = {
    AASIST4: {"revision": "6384969251dd481728f815aff38bc26b76b4a545", "chunk_sec": AASIST4_WINDOW / SAMPLE_RATE},
    "Modotte/AIRealNet-Audio": {
        "fake_label": "AIVoice", "revision": "255f89e28a0a2320da4733776b40db669761bc65", "remote_code": True,
        "chunk_sec": 8.0},
    "MelodyMachine/Deepfake-audio-detection-V2": {
        "fake_label": "fake", "revision": "de3cde5a29c449bb5268814e421b46bf6ebdcd72", "remote_code": False,
        "chunk_sec": 8.0},
}
DEFAULT_MODEL = AASIST4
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


def load_aasist4_class():
    """AASIST4 is not part of transformers: its class is in model.py, next to the weights."""
    path = hf_hub_download(AASIST4, "model.py", revision=MODELS[AASIST4]["revision"])
    spec = importlib.util.spec_from_file_location("aasist4_model", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AASIST4


def aasist4_input(chunk: np.ndarray) -> np.ndarray:
    """Pre-emphasis, then repeat a short chunk until it fills the window, like predict() in the model's own code."""
    chunk = np.append(chunk[:1], chunk[1:] - 0.97 * chunk[:-1]).astype(np.float32)
    return np.resize(chunk, AASIST4_WINDOW)


class VoiceDetector:
    def __init__(self, model_id: str = DEFAULT_MODEL, chunk_sec: float | None = None, device: str | None = None):
        spec = MODELS[model_id]
        self.model_id, self.chunk_sec = model_id, chunk_sec or spec["chunk_sec"]
        self.device = device or best_device()
        if model_id == AASIST4:
            if self.chunk_sec != spec["chunk_sec"]:
                raise ValueError("AASIST4 has a fixed chunk length, chunk_sec can't be changed.")
            self.model = load_aasist4_class().from_pretrained(model_id, revision=spec["revision"]).eval().to(self.device)
            return
        self.extractor = AutoFeatureExtractor.from_pretrained(model_id, revision=spec["revision"])
        self.model = AutoModelForAudioClassification.from_pretrained(
            model_id, revision=spec["revision"], trust_remote_code=spec["remote_code"]).eval().to(self.device)
        self.fake_index = {name: int(i) for i, name in self.model.config.id2label.items()}[spec["fake_label"]]

    @torch.no_grad()
    def fake_prob(self, chunk: np.ndarray) -> float:
        if self.model_id == AASIST4:
            batch = torch.from_numpy(aasist4_input(chunk))[None].to(self.device)
            return self.model(batch).float().softmax(dim=-1)[0, 0].item()
        inputs = self.extractor(chunk, sampling_rate=SAMPLE_RATE, return_tensors="pt").to(self.device)
        return self.model(**inputs).logits.softmax(dim=-1)[0, self.fake_index].item()

    def predict(self, audio_or_video_path: str) -> dict:
        """prob: 0-1 (1 = fake), mean over the chunks. None if there is no audio track or only silence."""
        start = time.perf_counter()
        samples = extract_audio(audio_or_video_path)
        per_chunk = [] if samples is None else [self.fake_prob(c) for c in split_chunks(samples, self.chunk_sec)]
        return {
            "prob": float(np.mean(per_chunk)) if per_chunk else None,
            "per_chunk": per_chunk,
            "chunk_sec": self.chunk_sec,
            "time_sec": round(time.perf_counter() - start, 3),
            "model": self.model_id,
        }
