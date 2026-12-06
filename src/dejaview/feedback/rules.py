"""Deterministic diff → physical instruction. The LLM only rewords what this decides."""

from __future__ import annotations

import random

from ..spec import FieldName, FieldScore, Move, ShotSize, ShotSpec, SubjectPos, TakeMeasurement, TakeResult

SIZE_FRAMING = {
    ShotSize.ECU: "tight on the eyes / part of the face",
    ShotSize.CU: "on the face and shoulders",
    ShotSize.MCU: "from the chest up",
    ShotSize.MS: "from the waist up",
    ShotSize.MLS: "from the knees up",
    ShotSize.LS: "head to toe",
    ShotSize.ELS: "with the subject small in a wide frame",
}
MOVE_LABEL = {
    Move.STATIC: "locked-off (static) shot",
    Move.PAN_LEFT: "pan left",
    Move.PAN_RIGHT: "pan right",
    Move.TILT_UP: "tilt up",
    Move.TILT_DOWN: "tilt down",
    Move.PUSH_IN: "push-in",
    Move.PULL_OUT: "pull-out",
}
POS_LABEL = {SubjectPos.LEFT_THIRD: "left third", SubjectPos.CENTER: "center", SubjectPos.RIGHT_THIRD: "right third"}
COLS = ["left", "center", "right"]
ROWS = ["top", "middle", "bottom"]
POS_DEADBAND = 0.04

GENERIC_TIPS = [
    "Try placing your subject on a rule-of-thirds line.",
    "Hold each shot a couple of seconds longer than feels natural.",
    "Keep the horizon level and the camera steady.",
    "Leave some headroom above the subject, but not too much.",
    "Give the subject looking room in the direction they face.",
    "Make camera moves slow and deliberate.",
    "Vary your shot sizes: get a wide, a medium and a close-up.",
    "Check the background for distractions before you roll.",
]


def generic_tip(key: str | int) -> str:
    """Plan-agnostic tip for the pilot's 'generic tips' condition (deterministic per key)."""
    return random.Random(str(key)).choice(GENERIC_TIPS)


def _cell_name(c: tuple[int, int]) -> str:
    col, row = c
    if (col, row) == (1, 1):
        return "center"
    return f"{ROWS[row]}-{COLS[col]}" if row != 1 else f"middle-{COLS[col]}"


def rule_for(f: FieldName, spec: ShotSpec, m: TakeMeasurement) -> str | None:
    """One instruction for one field, or None if no direction can be given."""
    if f == FieldName.SUBJECT and spec.subject is not None and m.subject_x is not None:
        dx = m.subject_x - spec.subject.target_x
        if abs(dx) < POS_DEADBAND:
            return None
        # subject too far right in frame -> camera turns / steps right so they slide left
        side = "right" if dx > 0 else "left"
        return f"Step / pan {side} so the subject sits on the {POS_LABEL[spec.subject]}"
    if f == FieldName.SHOT_SIZE and spec.shot_size is not None and m.shot_size is not None:
        d = m.shot_size.ordinal - spec.shot_size.ordinal
        if d > 0:
            return f"Move closer (or push in) to frame {SIZE_FRAMING[spec.shot_size]}"
        if d < 0:
            return f"Step back (or go wider) to frame {SIZE_FRAMING[spec.shot_size]}"
        return None
    if f == FieldName.MOVE and spec.move is not None:
        if m.move == spec.move:
            return None
        if spec.move == Move.STATIC:
            return f"Keep the camera still: lose the {MOVE_LABEL.get(m.move, 'move')}"
        if m.move in (None, Move.STATIC):
            return f"Add the {MOVE_LABEL[spec.move]}"
        return f"Replace the {MOVE_LABEL[m.move]} with a {MOVE_LABEL[spec.move]}"
    if f == FieldName.DURATION and spec.duration_s is not None:
        short = spec.duration_s - m.duration_s
        if short <= 0.25:
            return None
        n = max(1, round(short))
        return f"Hold about {n} s longer"
    if f == FieldName.FOCAL_CELL and spec.focal_cell is not None and m.focal_cell is not None:
        if tuple(spec.focal_cell) == tuple(m.focal_cell):
            return None
        return f"Reframe so the point of interest sits {_cell_name(spec.focal_cell)} in the frame"
    return None


def _priority(s: FieldScore) -> tuple:
    # critical misses first, then lowest score; certain before uncertain
    return (s.uncertain, not (s.critical and s.score == 0.0), s.score)


def fix_for(spec: ShotSpec, m: TakeMeasurement, res: TakeResult, max_fields: int = 2) -> str:
    """Combine the two lowest-scoring fields into one instruction."""
    bad = sorted((s for s in res.fields if s.score < 0.95), key=_priority)
    parts: list[str] = []
    unsure: list[FieldScore] = []
    for s in bad:
        if s.uncertain:
            unsure.append(s)
            continue
        r = rule_for(s.field, spec, m)
        if r:
            parts.append(r)
        if len(parts) == max_fields:
            break
    if parts:
        text = parts[0] if len(parts) == 1 else f"{parts[0]}, and {parts[1][0].lower()}{parts[1][1:]}"
        return text + "."
    if unsure:
        names = ", ".join(s.field.value for s in unsure[:2])
        return f"Couldn't measure {names} reliably ({unsure[0].reason}); check it by eye."
    return ""

