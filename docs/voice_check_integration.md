# Adding the voice check to the combined risk level

For Doran. The rule in `checks/risk.py` already accepts a voice result, so only the lines below are missing.
Until they are added, the voice check is simply not in the list. The page shows "Voice: – · Not available yet", and that is not counted as a failure.

## 1. `ui/risk_section.py`: turn the result into an item

Add below `face_item`:

```python
def voice_item(ok: bool, result: dict | None) -> dict:
    """The outcome of the voice check as an item for combine(). ok is False if the check failed."""
    if not ok:
        return {"name": "voice", "status": "failed", "score": None, "reason": "The voice check failed."}
    prob = result["prob"]
    if prob is None:  # no audio track, or only silence
        return {"name": "voice", "status": "not_applicable", "score": None, "reason": "No voice was found in the video."}
    reason = ("The voice shows signs of being fake." if prob >= FAKE_FROM else
              "The voice check was not conclusive." if prob >= UNCLEAR_FROM else "No clear signs of a fake voice were found.")
    return {"name": "voice", "status": "ok", "score": prob, "reason": reason}
```

## 2. `app.py`

Add to the imports (`face_item, ...` replaces the existing line):

```python
from detectors.voice_detector import VoiceDetector
from ui.risk_section import face_item, show_checking, show_risk, voice_item
from utils.gpu import free_models
```

Add below `load_transcriber`:

```python
@st.cache_resource(show_spinner=False)
def load_voice_detector():
    return VoiceDetector()


def check_voice(path: str) -> dict:
    free_models(load_detector)  # a 4 GB GPU may have no room for both models
    return load_voice_detector().predict(path)
```

In `analyze`, replace the lines from `content = ...` to the end with:

```python
    voice_ok, voice = attempt("Checking the voice...", lambda: check_voice(path))
    content = content_section(speech, st.session_state["report"]["steps"], (load_detector, load_voice_detector), part, note, time_label)
    show_details(face if ok and face["prob"] is not None else None, content["score"])
    with risk_area.container():
        show_risk([face_item(ok, face), voice_item(voice_ok, voice), content], note)
```

- `load_voice_detector` must be in the tuple given to `content_section`. It frees the voice model before the language model starts.
- `attempt` keeps the result, so a rerun of the page does not run the check again.
- The "Voice" row at the top is filled in by itself, so nothing else is needed for the score and its status.
- If you also show the voice score in a part of its own, use `points(prob)` from `checks/risk.py`, so it is the same 0 to 100 number as at the top.

## 3. What changes on the page

- **Risk score and level:** the highest check decides. Medium from 0.4, High from 0.7, the same as for the other checks. The page shows 0 to 100, rounded down.
- **The "Voice" row:** its score, and "Signs found" from 0.6, "Not conclusive" from 0.4 or "No clear signs found". If it failed or there is no voice,
  it shows "–" and the `reason` of the item, never 0.
- **The headline** about the person comes from the face and the voice together, and the higher score decides.
  If one of the two failed and the other is low, it says "It's not clear if the person is fake.", because only half of it was checked.
- Never write that a voice is real. A low score only means that no clear signs were found.

## 4. Before you open a PR

- These lines were tried with a fake voice model only. The time and the GPU memory with `AASIST4` in the dashboard are not measured.
- The tests in `tests/test_app_rerun.py` need a fake `VoiceDetector` too, or they will load the real model.
- More checks mean more false alarms. With these limits 5 of 50 real celebrity voices get Medium or High (see [results.md](results.md)).
