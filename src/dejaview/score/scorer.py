"""Per-field similarity s_i in [0,1], weighted match = sum(w_i s_i) / sum(w_i), and pass/fail.

Status logic
------------
* ``kept``      – the creator pressed "Keep it" (intentional departure).
* ``pass``      – match >= tau, no critical field scored 0, and no field fell below
  ``floor``. (The floor is an addition to the proposal's rule: with equal weights a
  single badly-missed field could otherwise still pass. ``floor=0`` restores it.)
* ``uncertain`` – the take would fail, but it *would pass* if every field we
  could not measure reliably were given full credit. We don't know, so we say so.
* ``fail``      – it fails even giving uncertain fields the benefit of the doubt.

``move`` is critical whenever the plan asks for a camera move (non-static).
"""

from __future__ import annotations

import math

from ..measure.duration import duration_score
from ..measure.saliency import cell_score
from ..spec import (FieldName, FieldScore, Move, ShotSize, ShotSpec, SubjectPos,
                    TakeMeasurement, TakeResult, fmt_value)

TAU = 0.8
FLOOR = 0.5
POS_SIGMA = 0.12
DEFAULT_WEIGHTS: dict[FieldName, float] = {f: 1.0 for f in FieldName}


def size_score(planned: ShotSize, got: ShotSize | None) -> float:
    if got is None:
        return 0.0
    return max(0.0, 1.0 - abs(planned.ordinal - got.ordinal) / 3)


def position_score(planned: SubjectPos, got_x: float | None) -> float:
    if got_x is None:
        return 0.0
    return math.exp(-((got_x - planned.target_x) ** 2) / (2 * POS_SIGMA ** 2))


def move_score(planned: Move, got: Move | None) -> float:
    return 1.0 if got == planned else 0.0


def field_scores(spec: ShotSpec, m: TakeMeasurement,
                 weights: dict[FieldName, float] | None = None) -> list[FieldScore]:
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    out: list[FieldScore] = []

    def add(f: FieldName, planned, measured_repr, s: float, critical=False):
        reason = m.uncertain.get(f, "")
        out.append(FieldScore(field=f, planned=fmt_value(planned), measured=measured_repr,
                              score=round(float(min(1.0, max(0.0, s))), 4), weight=w[f],
                              uncertain=f in m.uncertain, reason=reason, critical=critical))

    if spec.shot_size is not None:
        add(FieldName.SHOT_SIZE, spec.shot_size, fmt_value(m.shot_size), size_score(spec.shot_size, m.shot_size))
    if spec.subject is not None:
        got = fmt_value(m.subject)
        if m.subject_x is not None:
            got = f"{got} (x={m.subject_x:.2f})"
        add(FieldName.SUBJECT, spec.subject, got, position_score(spec.subject, m.subject_x))
    if spec.focal_cell is not None:
        add(FieldName.FOCAL_CELL, spec.focal_cell, fmt_value(m.focal_cell), cell_score(spec.focal_cell, m.focal_cell))
    if spec.move is not None:
        add(FieldName.MOVE, spec.move, fmt_value(m.move), move_score(spec.move, m.move),
            critical=spec.move != Move.STATIC)
    if spec.duration_s is not None:
        add(FieldName.DURATION, spec.duration_s, fmt_value(m.duration_s), duration_score(m.duration_s, spec.duration_s))
    return out


def weighted(scores: list[FieldScore], optimistic: bool = False) -> float:
    tot = sum(s.weight for s in scores)
    if tot <= 0:
        return 1.0
    return sum(s.weight * (1.0 if (optimistic and s.uncertain) else s.score) for s in scores) / tot


def _fails(scores: list[FieldScore], match: float, tau: float, optimistic: bool, floor: float = FLOOR) -> bool:
    counted = [s for s in scores if not (optimistic and s.uncertain)]
    crit_zero = any(s.critical and s.score == 0.0 for s in counted)
    below_floor = any(s.score < floor for s in counted)
    return match < tau or crit_zero or below_floor


def score_take(spec: ShotSpec, m: TakeMeasurement, tau: float = TAU,
               weights: dict[FieldName, float] | None = None, kept: bool = False,
               floor: float = FLOOR) -> TakeResult:
    from .diff import render_diff  # local import: diff imports scorer types only
    from ..feedback.rules import fix_for

    scores = field_scores(spec, m, weights)
    match = weighted(scores)
    if kept:
        status = "kept"
    elif not _fails(scores, match, tau, optimistic=False, floor=floor):
        status = "pass"
    elif not _fails(scores, weighted(scores, optimistic=True), tau, optimistic=True, floor=floor):
        status = "uncertain"
    else:
        status = "fail"
    res = TakeResult(take_id=m.take_id, panel=spec.panel, match=round(match, 4), status=status,
                     fields=scores, kept=kept)
    res.diff = render_diff(res)
    res.fix = fix_for(spec, m, res) if status in ("fail", "uncertain") else ""
    res.fix_phrased = res.fix
    return res
