"""FastAPI server: upload a video, get a 0-1 fake score.

Run from the repository root:
    uvicorn backend.app:app --reload
Then open http://127.0.0.1:8000
"""

import os
import tempfile
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse

from .detector import load_detector
from .video import crop_largest_face, get_video_info, sample_frames

ALLOWED_EXTENSIONS = {".mp4", ".mov", ".webm", ".avi", ".mkv"}
MAX_SIZE_MB = 100
MAX_DURATION_SEC = 60
NUM_FRAMES = 16

FRONTEND = Path(__file__).resolve().parent.parent / "frontend" / "index.html"

detector = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global detector
    detector = load_detector()
    print(f"Detector ready: {detector.model_name} on {detector.device}")
    yield


app = FastAPI(title="Deepfake Scam Video Detection", lifespan=lifespan)


def score_to_label(score: float) -> str:
    if score >= 0.7:
        return "Likely fake"
    if score >= 0.4:
        return "Uncertain"
    return "Likely real"


@app.get("/")
def index():
    return FileResponse(FRONTEND)


@app.get("/api/health")
def health():
    return {"status": "ok", "model": detector.model_name, "device": detector.device}


@app.post("/api/analyze")
async def analyze(file: UploadFile):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(400, f"Unsupported format. Use one of: {', '.join(sorted(ALLOWED_EXTENSIONS))}")

    data = await file.read()
    if len(data) > MAX_SIZE_MB * 1024 * 1024:
        raise HTTPException(400, f"File too large. The limit is {MAX_SIZE_MB} MB.")

    # Save to a temp file, analyze, and always delete it (we do not keep uploaded videos).
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        tmp.write(data)
        tmp.close()
        return run_analysis(tmp.name)
    finally:
        os.unlink(tmp.name)


def run_analysis(path: str) -> dict:
    start = time.time()
    try:
        info = get_video_info(path)
    except ValueError as e:
        raise HTTPException(400, str(e))
    if info.duration_sec > MAX_DURATION_SEC:
        raise HTTPException(400, f"Video too long ({info.duration_sec:.0f} s). The limit is {MAX_DURATION_SEC} s.")

    frames = sample_frames(path, NUM_FRAMES)
    faces, face_times = [], []
    for t, frame in frames:
        face = crop_largest_face(frame)
        if face is not None:
            faces.append(face)
            face_times.append(t)

    per_frame = []
    if faces:
        probs = detector.fake_probabilities(faces)
        per_frame = [{"time": round(t, 2), "score": round(p, 3)} for t, p in zip(face_times, probs)]
        score = sum(probs) / len(probs)
        result = {"score": round(score, 3), "label": score_to_label(score)}
    else:
        result = {"score": None, "label": "No face found"}

    return {
        **result,
        "frames_checked": len(frames),
        "faces_found": len(faces),
        "per_frame": per_frame,
        "duration_sec": round(info.duration_sec, 1),
        "model": detector.model_name,
        "device": detector.device,
        "processing_sec": round(time.time() - start, 2),
    }
