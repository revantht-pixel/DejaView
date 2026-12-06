"""Reword a deterministic camera instruction into one friendly sentence with a local LLM.

The rules in ``feedback/rules.py`` decide *what* to do; this module only changes the wording.
Every rewording is guarded: if the LLM output drops a direction word the rule contained,
introduces a left/right/up/down/center the rule did not have, changes a number, is empty or too long,
or Ollama fails, the rule text is returned unchanged.

Set ``DEJAVIEW_NO_LLM=1`` (or ``phrasing.ENABLED = False``) to skip the LLM entirely.
"""

from __future__ import annotations

import logging
import os
import re

import ollama

log = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen3:8b"
MAX_WORDS = 30

#: Module-level switch; also honoured: env var DEJAVIEW_NO_LLM=1 at call time.
ENABLED: bool = os.environ.get("DEJAVIEW_NO_LLM") != "1"

SYSTEM_PROMPT = """You reword camera instructions for a solo filmmaker who is on set, holding the camera.
Rewrite the instruction as ONE short, friendly, imperative sentence (at most 25 words).
Keep every direction word and every number from the instruction. Do not add new advice, reasons or steps.
Reply with the sentence only.

Example
Instruction: Move closer (or push in) to frame from the chest up. Hold about 3 s longer.
Reply: Move closer or push in until you frame them from the chest up, and hold about 3 seconds longer."""

# Each group is one direction concept; a rule mentioning any member requires the rewording to
# mention some member of the same group. Matching is on whole words, case-insensitive.
DIRECTION_GROUPS: dict[str, tuple[str, ...]] = {
    "left": ("left",),
    "right": ("right",),
    "up": ("up", "upward", "upwards"),
    "down": ("down", "downward", "downwards"),
    "closer": ("closer", "nearer"),
    "back": ("back", "further", "farther", "backward", "backwards"),
    "longer": ("longer",),
    "shorter": ("shorter",),
    "in": ("in",),
    "out": ("out",),
    "push": ("push", "pushes", "pushing", "pushed"),
    "pull": ("pull", "pulls", "pulling", "pulled"),
    "pan": ("pan", "pans", "panning", "panned"),
    "tilt": ("tilt", "tilts", "tilting", "tilted"),
    "static": ("static", "still"),
    "third": ("third", "thirds"),
    "center": ("center", "centre", "centered", "centred", "middle"),
}

# Directions that must not *appear* in the rewording unless the rule had them (flipping
# left/right or inventing a new target position is the most harmful paraphrase error).
_NO_NEW = ("left", "right", "up", "down", "center")

_WORD_RE = re.compile(r"[a-z]+")
_NUM_RE = re.compile(r"\d+(?:\.\d+)?")
_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)

_cache: dict[str, tuple[str, bool]] = {}


def _groups(text: str) -> set[str]:
    words = set(_WORD_RE.findall(text.lower()))
    return {g for g, forms in DIRECTION_GROUPS.items() if words.intersection(forms)}


def keeps_directions(rule: str, phrased: str) -> bool:
    """True if every direction concept in ``rule`` is still present in ``phrased``
    and ``phrased`` does not introduce a left / right / up / down / center that ``rule`` lacks."""
    need, have = _groups(rule), _groups(phrased)
    if not need <= have:
        return False
    return not any(g in have and g not in need for g in _NO_NEW)


def _keeps_numbers(rule: str, phrased: str) -> bool:
    return set(_NUM_RE.findall(rule)) <= set(_NUM_RE.findall(phrased))


def _clean(text: str) -> str:
    text = _THINK_RE.sub("", text or "").strip()
    text = text.strip().strip('"').strip("'").strip()
    return " ".join(text.split())


def _chat(model: str, rule_text: str, timeout: float) -> str:
    """Single Ollama call; returns the raw message content. Patched in tests."""
    client = ollama.Client(timeout=timeout)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Instruction: {rule_text}"},
    ]
    opts = {"temperature": 0, "num_predict": 80}
    try:
        resp = client.chat(model=model, messages=messages, think=False, options=opts)
    except TypeError:  # older client without the `think` parameter
        resp = client.chat(model=model, messages=messages, options=opts)
    return resp["message"]["content"]


def _enabled() -> bool:
    return ENABLED and os.environ.get("DEJAVIEW_NO_LLM") != "1"


def rephrase(rule_text: str, model: str = DEFAULT_MODEL, timeout: float = 30) -> tuple[str, bool]:
    """Reword ``rule_text`` into one friendly sentence. Returns ``(text, used_llm)``.

    Falls back to ``(rule_text, False)`` whenever the LLM is disabled, fails, or the
    rewording does not pass the guard. Never raises.
    """
    if not rule_text or not rule_text.strip() or not _enabled():
        return rule_text, False
    if rule_text in _cache:
        return _cache[rule_text]
    try:
        phrased = _clean(_chat(model, rule_text, timeout))
    except Exception as e:  # noqa: BLE001 - not cached: Ollama may come back
        log.warning("rephrase failed, using rule text: %s", e)
        return rule_text, False
    ok = (
        bool(phrased)
        and len(phrased.split()) <= MAX_WORDS
        and keeps_directions(rule_text, phrased)
        and _keeps_numbers(rule_text, phrased)
    )
    if not ok:
        log.info("rephrase rejected by guard: %r -> %r", rule_text, phrased)
    result = (phrased, True) if ok else (rule_text, False)
    _cache[rule_text] = result
    return result
