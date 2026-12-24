"""The "Scam signs" part of the report: run the content check on the transcript and show the result.

A check that did not run never gets a level, so it cannot look like a low risk."""

import csv
import hashlib
import html
import logging
import os
import threading
from datetime import datetime
from pathlib import Path

import streamlit as st
import yaml

from checks.llm_check import LLMCheck
from checks.llm_server import LocalServer, NotEnoughGpuMemory
from checks.risk import points
from utils.gpu import free_models

ROOT = Path(__file__).resolve().parents[1]
RUN_LOG = ROOT / "results" / "content_check_log.csv"  # results/ is not in git
_LIMITS = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))["content_check"]
MEDIUM_FROM, HIGH_FROM = _LIMITS["medium_from"], _LIMITS["high_from"]
COLORS = {"Low": "#111", "Medium": "#8A5A00", "High": "#B3342D"}  # Low is not green: it does not mean safe

NOT_RUN = "The scam check was not run."
NO_SPEECH = "No speech was found."
NOT_ENGLISH = "The content check works only in English."
NOT_INSTALLED = "The content check is not installed on this computer."
FAILED = "The content check could not run."
NO_MEMORY = "Not enough GPU memory for the content check. Close other programs and try again."
LOW = "No clear scam signs found."
LOW_QUOTES = "These phrases can also appear in honest messages."
ONE_SIGN = "This part sounds suspicious:"  # one quote alone is weak evidence
ONE_SIGN_REASON = "One part of the speech sounds suspicious."
NO_TRANSCRIPT = "There is no transcript, because an earlier step failed."

_one_server = threading.Lock()  # two browser tabs share this process: the second one waits


def risk_level(score: float) -> str:
    return "High" if score >= HIGH_FROM else "Medium" if score >= MEDIUM_FROM else "Low"


def log_run(sentences: list[dict], score: float, layers: str) -> None:
    """Add one line to a local file, to explain a different result later. Only a hash of the transcript, never its text."""
    digest = hashlib.sha256("\n".join(s["text"] for s in sentences).encode()).hexdigest()[:12]
    try:
        RUN_LOG.parent.mkdir(exist_ok=True)
        new = not RUN_LOG.exists()
        with RUN_LOG.open("a", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            if new:
                writer.writerow(["time", "score", "level", "gpu_layers", "transcript_hash"])
            # " " before the layers: Excel would read 33/33 as a date
            writer.writerow([datetime.now().isoformat(" ", "seconds"), score, risk_level(score), f" {layers}", digest])
    except OSError:  # for example the file is open in Excel
        logging.exception("The content check log could not be written")


def not_run(message: str, status: str = "failed") -> dict:
    return {"status": status, "message": message}


def run_check(speech: dict, loaders: tuple) -> dict:
    """Return {"status": "ok", "result": the output of LLMCheck.check()}, or without a score
    {"status": "not_applicable" (no speech) or "failed", "message": text}."""
    if speech["language"] not in (None, "en"):
        return not_run(NOT_ENGLISH)
    if not any(s["text"].strip() for s in speech["sentences"]):
        return not_run(NO_SPEECH, "not_applicable")
    exe, model_file = os.environ.get("LLAMA_SERVER", ""), os.environ.get("LLM_MODEL_FILE", "")
    if not (os.path.isfile(exe) and os.path.isfile(model_file)):
        logging.warning("Content check: set LLAMA_SERVER and LLM_MODEL_FILE, see docs/content_check_usage.md")
        return not_run(NOT_INSTALLED)
    try:
        with st.spinner("Checking for scam signs..."), _one_server:
            free_models(*loaders)  # a 4 GB GPU has no room for the other models and the language model
            with LocalServer(exe, model_file) as server:
                result = LLMCheck(server=server.url).check(speech["sentences"])
                if result["score"] is not None:
                    log_run(speech["sentences"], result["score"], server.layers())
    except NotEnoughGpuMemory:
        logging.exception("Content check failed")
        return not_run(NO_MEMORY)
    except Exception:  # the details are too long for the user
        logging.exception("Content check failed")
        return not_run(FAILED)
    return not_run(NO_SPEECH, "not_applicable") if result["score"] is None else {"status": "ok", "result": result}


def group_signs(signs: list[dict]) -> list[dict]:
    """Sort the signs by time, and join the categories of the same quote: {"categories", "quote", "start", "end"}."""
    groups = {}
    for sign in sorted(signs, key=lambda s: (s["start"], s["end"])):
        key = sign["start"], sign["end"], sign["quote"]
        group = groups.setdefault(key, {"categories": [], "quote": sign["quote"], "start": sign["start"], "end": sign["end"]})
        if sign["category"] and sign["category"] not in group["categories"]:
            group["categories"].append(sign["category"])
    return list(groups.values())


def signs_html(signs: list[dict], title: str, time_label) -> str:
    """The quotes come from the video, so they are escaped."""
    rows = ""
    possible = "possible " if len(signs) == 1 else ""
    for sign in group_signs(signs):
        name = f"<b>{html.escape((possible + ', '.join(sign['categories'])).capitalize())}</b><br>" if sign["categories"] else ""
        rows += (f"<div><time>{time_label(sign['start'])}–{time_label(sign['end'])}</time>"
                 f"<span>{name}“{html.escape(sign['quote'])}”</span></div>")
    return f"<div class='transcript'><h3>{title}</h3><div>{rows}</div></div>"


def show_result(result: dict, note, time_label) -> None:
    level = risk_level(result["score"])
    st.html(f"<p class='note' style='color:{COLORS[level]}'><b>Scam risk: {level}</b> · {points(result['score'])}</p>")  # small: the combined score is the big one
    signs = result["signs"]
    if level == "Low":
        note(LOW)
        if signs:
            note(LOW_QUOTES)
            st.html(signs_html(signs, "What was noticed", time_label))
    elif len(signs) == 1:
        st.html(signs_html(signs, ONE_SIGN, time_label))
    else:
        note(result["explanation"])
        if signs:
            st.html(signs_html(signs, "Signs found" if level == "High" else "What was noticed", time_label))


def reason(result: dict) -> str:
    """One sentence for the combined level."""
    if risk_level(result["score"]) == "Low":
        return LOW
    return ONE_SIGN_REASON if len(result["signs"]) == 1 else result["explanation"]


def content_section(speech: dict | None, saved: dict, loaders: tuple, part, note, time_label) -> dict:
    """Show the scam signs. Return the outcome as an item for checks.risk.combine().

    speech is the result of Transcriber.transcribe(), without sentences if the video has no sound.
    None means that reading the sound or the transcription failed.

    saved: a dict of this video. The outcome is kept there, so a rerun does not run the check again.
    loaders: the cached model loaders to free first. part, note, time_label: the helpers of app.py."""
    if speech is None:
        note(NOT_RUN)
        return {"name": "content", "status": "failed", "score": None, "reason": NO_TRANSCRIPT}
    part("Scam signs", "Does it sound like a scam?")
    if "content" not in saved:
        saved["content"] = run_check(speech, loaders)
    outcome = saved["content"]
    if outcome["status"] != "ok":
        note(outcome["message"])
        return {"name": "content", "status": outcome["status"], "score": None, "reason": outcome["message"]}
    result = outcome["result"]
    show_result(result, note, time_label)
    return {"name": "content", "status": "ok", "score": result["score"], "reason": reason(result)}
