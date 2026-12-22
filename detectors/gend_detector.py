"""GenD deepfake detector (https://github.com/yermandy/GenD, WACV 2026).

Preprocessing follows GenD's app/run.py (Gradio demo) defaults:
RetinaFace (det_10g, threshold 0.5) -> largest face -> align_face(scale=1.3, original size)
-> RGB PIL image -> model.feature_extractor.preprocess -> softmax(logits)[1] = P(fake).
"""
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime
import torch
import yaml
from huggingface_hub import hf_hub_download
from PIL import Image

from detectors.base import Detector
from detectors.gend_lib.align import align_face
from detectors.gend_lib.modeling_gend import GenD
from detectors.gend_lib.retinaface import RetinaFace
from utils.video import frame_times

FAKE_INDEX = 1  # app/run.py: p_fake = probs[1]
DISPLAY_SIZE = 480  # max side of the face copies returned for display
CONFIG = Path(__file__).resolve().parents[1] / "config.yaml"


def load_face_detector(det_thresh: float = 0.5) -> RetinaFace:
    # Same ONNX file that GenD's src/retinaface.py prepare_model() downloads (via wget, so not on Windows).
    model_file = hf_hub_download(
        repo_id="theanhntp/Liblib",
        repo_type="dataset",
        filename="insightface/models/buffalo_l/det_10g.onnx",
        revision="ae4357741af379482690fe3e0f2fa6fd32ba33b4",
    )
    providers = ["CPUExecutionProvider"]
    if torch.cuda.is_available():
        if "CUDAExecutionProvider" in onnxruntime.get_available_providers():
            providers.insert(0, "CUDAExecutionProvider")
        else:
            print("Warning: onnxruntime has no GPU support, so face detection runs on the CPU. See Setup, step 2 in README.md.")
    detector = RetinaFace(model_file, providers=providers)
    detector.prepare(ctx_id=0, nms_thresh=0.4, input_size=(640, 640), det_thresh=det_thresh)
    return detector


def display_copy(face: Image.Image) -> np.ndarray:
    """Small RGB uint8 copy for the dashboard. The original face, which the model scores, is not changed."""
    small = face.copy()
    small.thumbnail((DISPLAY_SIZE, DISPLAY_SIZE))
    return np.asarray(small)


class GenDDetector(Detector):
    def __init__(self, model_id: str | None = None, fps: float = 1, max_frames: int = 60,
                 face_thresh: float = 0.5, scale: float = 1.3, batch_size: int = 16, sample_frames=None):
        if sample_frames is None:
            from utils.video import sample_frames  # shared frame sampler (utils/video.py)
        self.sample_frames = sample_frames
        if model_id is None:  # default model is set in config.yaml
            model_id = yaml.safe_load(CONFIG.read_text())["gend"]["model"]
        self.model_id = model_id
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = GenD.from_pretrained(model_id).eval().to(self.device)
        self.face_detector = load_face_detector(face_thresh)
        self.fps, self.max_frames = fps, max_frames
        self.scale, self.batch_size = scale, batch_size

    def crop_face(self, frame_rgb: np.ndarray) -> Image.Image | None:
        """Detect the largest face and align it like GenD does. Returns None if no face."""
        xyxy, landmarks = self.face_detector.detect(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))
        if len(xyxy) == 0:
            return None
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
        # Affine warp is channel-independent, so aligning the RGB frame == aligning BGR then converting.
        face, _ = align_face(frame_rgb, landmarks[np.argmax(areas)], target_size=None, scale=self.scale)
        return Image.fromarray(face)

    @torch.no_grad()
    def fake_probs(self, faces: list[Image.Image]) -> list[float]:
        probs = []
        for i in range(0, len(faces), self.batch_size):
            batch = torch.stack([self.model.feature_extractor.preprocess(f) for f in faces[i:i + self.batch_size]])
            logits = self.model(batch.to(self.device))
            probs += logits.softmax(dim=-1)[:, FAKE_INDEX].cpu().tolist()
        return probs

    def predict(self, video_path: str) -> dict:
        start = time.perf_counter()
        frames = self.sample_frames(video_path, fps=self.fps, max_frames=self.max_frames)
        times = frame_times(video_path, len(frames), fps=self.fps)
        crops = [(face, t) for face, t in zip(map(self.crop_face, frames), times) if face is not None]
        faces = [face for face, _ in crops]
        per_frame = self.fake_probs(faces) if faces else []  # only frames where a face was found
        return {
            "prob": float(np.mean(per_frame)) if per_frame else None,
            "frames_checked": len(frames),
            "frames_with_face": len(faces),
            "per_frame": per_frame,
            "time_sec": round(time.perf_counter() - start, 3),
            # Optional extras for the dashboard, same order as per_frame
            "faces": [display_copy(face) for face in faces],
            "face_times": [t for _, t in crops],
        }
