"""Face deepfake detectors.

The real detector uses a pretrained image model from Hugging Face.
The dummy detector is only for tests, so the app can run without downloading a model.
"""

import os

import numpy as np

DEFAULT_MODEL = "prithivMLmods/Deep-Fake-Detector-v2-Model"


class HuggingFaceDetector:
    """Wraps a Hugging Face image-classification model that labels faces as real or fake."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        import torch
        from PIL import Image  # noqa: F401  (checked here so a missing package fails early)
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        self.model_name = model_name
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModelForImageClassification.from_pretrained(model_name).to(self.device)
        self.model.eval()

        # Find which output labels mean "fake" (names differ between models).
        labels = self.model.config.id2label
        self.fake_ids = [i for i, name in labels.items() if "fake" in name.lower()]
        if not self.fake_ids:
            raise ValueError(f"Model {model_name} has no label containing 'fake': {labels}")

    def fake_probabilities(self, faces: list[np.ndarray]) -> list[float]:
        """Return the probability of 'fake' (0 to 1) for each RGB face crop."""
        import torch
        from PIL import Image

        if not faces:
            return []
        images = [Image.fromarray(f) for f in faces]
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        with torch.no_grad():
            probs = self.model(**inputs).logits.softmax(dim=-1).cpu().numpy()
        return [float(sum(p[i] for i in self.fake_ids)) for p in probs]


class DummyDetector:
    """Returns a fixed score. Used in tests only."""

    model_name = "dummy"
    device = "cpu"

    def __init__(self, score: float = 0.5):
        self.score = score

    def fake_probabilities(self, faces: list[np.ndarray]) -> list[float]:
        return [self.score for _ in faces]


def load_detector():
    if os.getenv("DETECTOR", "").lower() == "dummy":
        return DummyDetector()
    return HuggingFaceDetector(os.getenv("MODEL_NAME", DEFAULT_MODEL))
