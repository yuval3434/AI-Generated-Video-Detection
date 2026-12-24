"""The "Scam signs" part of the dashboard, with fake results. No model is needed."""

import csv

import pytest

import ui.content_section as section
from checks.llm_check import ContentCheckError
from checks.llm_server import NotEnoughGpuMemory

SENTENCES = [{"start": 4.0, "end": 9.0, "text": "Send the money today."}]
SIGN = {"category": "request for money", "quote": "Send the money today.", "start": 4.0, "end": 9.0}
SECRET = {"category": "secrecy", "quote": "Tell nobody.", "start": 20.0, "end": 22.0}
MESSAGES = [section.NOT_RUN, section.NO_SPEECH, section.NOT_ENGLISH, section.NOT_INSTALLED, section.FAILED, section.NO_MEMORY]


def speech(language="en", sentences=SENTENCES):
    return {"language": language, "sentences": sentences}


def answer(score, signs=(), explanation="The speaker asks for money."):
    return {"score": score, "signs": list(signs), "explanation": explanation, "time_sec": 1.0}


class Loader:
    cleared = 0

    def clear(self):
        self.cleared += 1


@pytest.fixture
def show(monkeypatch, tmp_path):
    """show(speech, result) runs the section with a fake model and returns the page as text. result may be an exception."""
    (tmp_path / "file").write_text("x")
    monkeypatch.setenv("LLAMA_SERVER", str(tmp_path / "file"))
    monkeypatch.setenv("LLM_MODEL_FILE", str(tmp_path / "file"))
    monkeypatch.setattr(section, "RUN_LOG", tmp_path / "results" / "log.csv")
    calls = {"server": 0, "stopped": 0, "loader": Loader(), "saved": {}}

    class Server:
        url = "http://fake"

        def __init__(self, *args):
            pass

        def __enter__(self):
            calls["server"] += 1
            return self

        def __exit__(self, *_):
            calls["stopped"] += 1

        def layers(self):
            return "33/33"

    def run(speech, result=None):
        class Check:
            def __init__(self, server):
                pass

            def check(self, sentences):
                if isinstance(result, Exception):
                    raise result
                return result

        page = []
        monkeypatch.setattr(section, "LocalServer", Server)
        monkeypatch.setattr(section, "LLMCheck", Check)
        monkeypatch.setattr(section.st, "html", page.append)
        calls["returned"] = section.content_section(speech, calls["saved"], (calls["loader"],), lambda title, _: page.append(title), page.append,
                                lambda seconds: f"0:{int(seconds):02d}")
        return "\n".join(page)

    run.calls = calls
    return run


def has_level(page: str) -> bool:
    return "Scam risk" in page


@pytest.mark.parametrize("score, level", [(0, "Low"), (0.39, "Low"), (0.4, "Medium"), (0.69, "Medium"), (0.7, "High"), (1, "High")])
def test_levels(show, score, level):
    assert f"<b>Scam risk: {level}</b> · {round(score * 100)}<" in show(speech(), answer(score))


def test_high_shows_explanation_category_quote_and_time(show):
    page = show(speech(), answer(0.95, [SIGN, SECRET]))
    assert "Possible" not in page and section.ONE_SIGN not in page
    for text in ["The speaker asks for money.", "Request for money", "Send the money today.", "0:04–0:09"]:
        assert text in page


@pytest.mark.parametrize("signs", [[], [SIGN]])
def test_low_never_sounds_safe(show, signs):
    page = show(speech(), answer(0.1, signs, "Some signs were found, but the message as a whole sounds honest."))
    assert section.LOW in page
    assert "sounds honest" not in page and "safe" not in page.lower()
    assert (section.LOW_QUOTES in page) == bool(signs) == ("Send the money today." in page)


@pytest.mark.parametrize("score", [0.65, 0.95])
def test_one_sign_is_worded_softly(show, score):
    page = show(speech(), answer(score, [SECRET], "The speaker asks you to keep it secret."))
    assert section.ONE_SIGN in page and "<b>Possible secrecy</b>" in page and "Tell nobody." in page
    assert "The speaker asks" not in page


def test_one_quote_with_two_categories_is_two_signs(show):
    page = show(speech(), answer(0.9, [SIGN, SIGN | {"category": "urgency"}]))
    assert "The speaker asks for money." in page and "Possible" not in page


def test_not_enough_gpu_memory_tells_what_to_do(show):
    page = show(speech(), NotEnoughGpuMemory("details"))
    assert "Close other programs and try again." in page and not has_level(page)


def test_log_has_a_hash_and_no_text(show):
    show(speech(), answer(0.65, [SIGN]))
    text = section.RUN_LOG.read_text(encoding="utf-8")
    row = list(csv.DictReader(text.splitlines()))[0]
    assert (row["score"], row["level"], row["gpu_layers"].strip(), len(row["transcript_hash"])) == ("0.65", "Medium", "33/33", 12)
    assert "money" not in text.lower()


def test_log_that_cannot_be_written_does_not_stop_the_check(show, monkeypatch, tmp_path):
    monkeypatch.setattr(section, "RUN_LOG", tmp_path)  # a folder, so opening it fails
    assert "Scam risk: High" in show(speech(), answer(0.9, [SIGN]))


def test_nothing_is_logged_without_a_score(show):
    show(speech(), RuntimeError("failed"))
    assert not section.RUN_LOG.exists()


def test_high_without_a_sign_keeps_the_explanation(show):
    page = show(speech(), answer(0.8, [], "The model finds this very suspicious, but we found no quote that clearly shows why."))
    assert "Scam risk: High" in page and "no quote that clearly shows why" in page and "Signs found" not in page


def test_sign_without_a_category_shows_only_the_quote(show):
    page = show(speech(), answer(0.8, [SIGN | {"category": None}]))
    assert "Send the money today." in page and "None" not in page


@pytest.mark.parametrize("text, message", [
    (None, section.NOT_RUN),
    (speech(None, []), section.NO_SPEECH),
    (speech("en", [{"start": 0, "end": 1, "text": " "}]), section.NO_SPEECH),
    (speech("he"), section.NOT_ENGLISH),
    (speech("fr", []), section.NOT_ENGLISH),
])
def test_no_check_and_no_level(show, text, message):
    page = show(text, answer(0.9))
    assert message in page and not has_level(page)
    assert show.calls["server"] == 0 and show.calls["loader"].cleared == 0  # the face model stays loaded


@pytest.mark.parametrize("variable", ["LLAMA_SERVER", "LLM_MODEL_FILE"])
@pytest.mark.parametrize("value", [None, "C:/no/such/file"])
def test_not_installed(show, monkeypatch, variable, value):
    monkeypatch.delenv(variable) if value is None else monkeypatch.setenv(variable, value)
    page = show(speech(), answer(0.9))
    assert section.NOT_INSTALLED in page and not has_level(page)
    assert show.calls["server"] == 0


@pytest.mark.parametrize("error", [ContentCheckError("secret details"), RuntimeError("secret details"), OSError("secret details"),
                                   KeyError("choices")])
def test_failure_has_no_level_and_stops_the_server(show, error):
    page = show(speech(), error)
    assert section.FAILED in page and not has_level(page) and "secret details" not in page
    assert show.calls["server"] == show.calls["stopped"] == 1


def test_text_from_the_video_is_escaped(show):
    bad = "<script>alert(1)</script>"
    page = show(speech(), answer(0.9, [SIGN | {"quote": bad}]))
    assert bad not in page and "&lt;script&gt;" in page


@pytest.mark.parametrize("result", [answer(0.9, [SIGN]), RuntimeError("failed")])
def test_rerun_does_not_run_the_check_again(show, result):
    assert show(speech(), result) == show(speech(), result)
    assert show.calls["server"] == 1 and show.calls["loader"].cleared == 1


def test_signs_are_sorted_and_a_repeated_quote_is_shown_once():
    signs = section.group_signs([SECRET, SIGN, SIGN | {"category": "urgency"}, SIGN])
    assert [(s["quote"], s["categories"]) for s in signs] == [
        ("Send the money today.", ["request for money", "urgency"]), ("Tell nobody.", ["secrecy"])]


def test_repeated_quote_on_the_page(show):
    page = show(speech(), answer(0.9, [SIGN, SIGN | {"category": "urgency"}]))
    assert page.count("Send the money today.") == 1 and "Request for money, urgency" in page


def test_the_same_words_at_another_time_stay_separate():
    assert len(section.group_signs([SIGN, SIGN | {"start": 30.0, "end": 35.0}])) == 2


def test_score_is_returned_and_shown_from_0_to_100(show):
    page = show(speech(), answer(0.95, [SIGN, SECRET]))
    assert "Scam risk: High</b> · 95<" in page and "0.95" not in page
    assert show.calls["returned"] == {"name": "content", "status": "ok", "score": 0.95, "reason": "The speaker asks for money."}


@pytest.mark.parametrize("score, signs, reason", [
    (0.1, [SIGN], section.LOW), (0.5, [SIGN], section.ONE_SIGN_REASON), (0.9, [], "The speaker asks for money.")])
def test_reason_for_the_combined_level(show, score, signs, reason):
    show(speech(), answer(score, signs))
    assert show.calls["returned"]["reason"] == reason


@pytest.mark.parametrize("text, result, status, reason", [
    (None, None, "failed", section.NO_TRANSCRIPT),
    (speech("he"), None, "failed", section.NOT_ENGLISH),
    (speech("fr", []), None, "failed", section.NOT_ENGLISH),
    (speech(None, []), None, "not_applicable", section.NO_SPEECH),
    (speech(), answer(None), "not_applicable", section.NO_SPEECH),
    (speech(), RuntimeError("failed"), "failed", section.FAILED),
    (speech(), NotEnoughGpuMemory("details"), "failed", section.NO_MEMORY),
])
def test_status_if_the_check_did_not_run(show, text, result, status, reason):
    show(text, result)
    assert show.calls["returned"] == {"name": "content", "status": status, "score": None, "reason": reason}


def test_not_installed_is_a_failure(show, monkeypatch):
    monkeypatch.delenv("LLAMA_SERVER")
    show(speech(), answer(0.1))
    assert (show.calls["returned"]["status"], show.calls["returned"]["reason"]) == ("failed", section.NOT_INSTALLED)


def test_messages_are_different():
    assert len(set(MESSAGES + [section.LOW])) == len(MESSAGES) + 1
