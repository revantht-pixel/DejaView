import os

import pytest

from dejaview.feedback import phrasing
from dejaview.feedback.phrasing import keeps_directions, rephrase

RULE = "Step / pan right so the subject sits on the left third. Hold about 2 s longer."


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    monkeypatch.delenv("DEJAVIEW_NO_LLM", raising=False)
    monkeypatch.setattr(phrasing, "ENABLED", True)
    phrasing._cache.clear()
    yield
    phrasing._cache.clear()


def fake_llm(monkeypatch, reply, calls=None):
    def fake(model, rule_text, timeout):
        if calls is not None:
            calls.append(rule_text)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(phrasing, "_chat", fake)


@pytest.mark.parametrize(
    "phrased",
    [
        "Pan right a little so they sit on the left third, then hold about 2 seconds longer.",
        "Step or pan right till the subject is on the left third; hold it 2 s longer.",
    ],
)
def test_keeps_directions_true(phrased):
    assert keeps_directions(RULE, phrased)


@pytest.mark.parametrize(
    "phrased",
    [
        "Pan right so the subject is on the third, hold 2 s longer.",  # dropped "left"
        "Move so the subject sits on the left third and hold 2 s longer.",  # dropped "right"/"pan"
        "Pan right so the subject sits on the left third.",  # dropped "longer"
        "Pan left so the subject sits on the left third, hold 2 s longer.",  # dropped right
        "Step right till the subject is on the left third and hold 2 s longer.",  # dropped "pan"
    ],
)
def test_keeps_directions_false(phrased):
    assert not keeps_directions(RULE, phrased)


def test_keeps_directions_synonyms_and_new_words():
    assert keeps_directions("Step back to show the whole body.", "Move further away to show the whole body.")
    assert keeps_directions("Keep the camera static.", "Hold the camera still.")
    assert keeps_directions("Center the subject.", "Put them in the centre.")
    # introducing a lateral direction the rule never mentioned is rejected
    assert not keeps_directions("Move closer.", "Move closer and to the left.")
    # words inside other words do not count
    assert not keeps_directions("Tilt up.", "Tilting is fine, look upstairs.")


def test_rephrase_uses_llm(monkeypatch):
    calls = []
    fake_llm(monkeypatch, "<think>\n</think>\n\"Pan right so they sit on the left third, and hold 2 s longer.\"", calls)
    text, used = rephrase(RULE)
    assert used and text == "Pan right so they sit on the left third, and hold 2 s longer."
    # cached: second call does not hit the model
    assert rephrase(RULE) == (text, True) and len(calls) == 1


def test_fallback_on_dropped_direction(monkeypatch):
    fake_llm(monkeypatch, "Pan so they sit on the left third and hold 2 s longer.")
    assert rephrase(RULE) == (RULE, False)


def test_fallback_on_changed_number(monkeypatch):
    fake_llm(monkeypatch, "Pan right so they sit on the left third and hold 3 s longer.")
    assert rephrase(RULE) == (RULE, False)


@pytest.mark.parametrize("reply", ["", "   ", "<think>hmm</think>", " ".join(["right left third longer pan"] * 8)])
def test_fallback_on_empty_or_long(monkeypatch, reply):
    fake_llm(monkeypatch, reply)
    assert rephrase(RULE) == (RULE, False)


def test_fallback_on_ollama_failure_not_cached(monkeypatch):
    fake_llm(monkeypatch, ConnectionError("ollama down"))
    assert rephrase(RULE) == (RULE, False)
    assert RULE not in phrasing._cache


def test_real_client_failure(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("refused")

    monkeypatch.setattr(phrasing.ollama, "Client", boom)
    assert rephrase(RULE) == (RULE, False)


def test_no_llm_env(monkeypatch):
    calls = []
    fake_llm(monkeypatch, "Pan right so they sit on the left third and hold 2 s longer.", calls)
    monkeypatch.setenv("DEJAVIEW_NO_LLM", "1")
    assert rephrase(RULE) == (RULE, False) and calls == []


def test_enabled_flag(monkeypatch):
    calls = []
    fake_llm(monkeypatch, "x", calls)
    monkeypatch.setattr(phrasing, "ENABLED", False)
    assert rephrase(RULE) == (RULE, False) and calls == []


@pytest.mark.skipif(os.environ.get("DEJAVIEW_OLLAMA_TESTS") != "1", reason="set DEJAVIEW_OLLAMA_TESTS=1 to call Ollama")
def test_real_qwen3():
    text, used = rephrase(RULE)
    assert text and keeps_directions(RULE, text) if used else text == RULE
