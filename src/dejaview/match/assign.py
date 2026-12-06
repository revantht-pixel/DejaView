"""Assign each take to a storyboard panel.

score(take, panel) = a * spec_similarity + b * clip_similarity + c * order_prior

* spec_similarity – the scorer's weighted match of the take against that panel's spec
  (uncertain fields count as 0.5 so they neither attract nor repel).
* clip_similarity – CLIP cosine between the panel sketch and the take keyframe,
  min-max normalised across panels for that take (raw sketch↔photo cosines are
  compressed into a narrow band). Optional: weight moves to spec when absent.
* order_prior – takes are usually shot in storyboard order:
  1 - |rank(take) - position(panel)| with both scaled to 0..1.

Near-ties (top-two margin < ``TIE_MARGIN``) can be broken by a VLM (callback);
a manual override always wins.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..score.scorer import field_scores
from ..spec import ShotSpec, TakeMeasurement

TIE_MARGIN = 0.05
W_SPEC, W_CLIP, W_ORDER = 0.5, 0.3, 0.2


@dataclass
class Assignment:
    take_id: str
    panel: int
    confidence: float  # top-1 minus top-2 combined score
    method: str  # "auto" | "vlm" | "manual" | "only_panel"
    scores: dict[int, float] = field(default_factory=dict)  # panel -> combined score
    parts: dict[str, dict[int, float]] = field(default_factory=dict)


def spec_similarity(spec: ShotSpec, m: TakeMeasurement) -> float:
    fs = field_scores(spec, m)
    if not fs:
        return 0.5
    tot = sum(s.weight for s in fs)
    return sum(s.weight * (0.5 if s.uncertain else s.score) for s in fs) / tot


def order_prior(n_takes: int, n_panels: int) -> np.ndarray:
    """(n_takes, n_panels) prior favouring the diagonal of shooting order."""
    r = np.linspace(0, 1, n_takes) if n_takes > 1 else np.array([0.0])
    q = np.linspace(0, 1, n_panels) if n_panels > 1 else np.array([0.0])
    return 1.0 - np.abs(r[:, None] - q[None, :])


def _minmax_rows(a: np.ndarray) -> np.ndarray:
    lo = a.min(1, keepdims=True)
    hi = a.max(1, keepdims=True)
    return np.where(hi - lo > 1e-6, (a - lo) / np.maximum(hi - lo, 1e-6), 0.5)


TieBreak = Callable[[TakeMeasurement, list[ShotSpec]], int | None]


def assign_takes(
    specs: list[ShotSpec],
    takes: list[TakeMeasurement],
    clip_sim: np.ndarray | None = None,  # (n_takes, n_panels) raw cosine, same order as inputs
    use_order: bool = True,
    overrides: dict[str, int] | None = None,
    tiebreak: TieBreak | None = None,
    weights: tuple[float, float, float] = (W_SPEC, W_CLIP, W_ORDER),
) -> list[Assignment]:
    """Return one Assignment per take (in the order given)."""
    overrides = overrides or {}
    if not specs:
        return []
    panels = [s.panel for s in specs]
    if len(specs) == 1:
        return [Assignment(t.take_id, overrides.get(t.take_id, panels[0]), 1.0,
                           "manual" if t.take_id in overrides else "only_panel") for t in takes]

    nT, nP = len(takes), len(specs)
    S = np.array([[spec_similarity(s, t) for s in specs] for t in takes]) if nT else np.zeros((0, nP))

    # shooting order by creation time (fallback: input order, which is filename order)
    order = sorted(range(nT), key=lambda i: (takes[i].created_at or 0.0, i))
    rank = np.empty(nT, int)
    rank[order] = np.arange(nT)
    O = order_prior(nT, nP)[rank] if nT else np.zeros((0, nP))

    ws, wc, wo = weights
    if not use_order:
        wo = 0.0
    parts = {"spec": S, "order": O}
    if clip_sim is not None and clip_sim.size:
        C = _minmax_rows(np.asarray(clip_sim, float))
        parts["clip"] = C
    else:
        C = np.zeros_like(S)
        ws, wc = ws + wc, 0.0
    tot = ws + wc + wo
    combined = (ws * S + wc * C + wo * O) / tot

    out: list[Assignment] = []
    for i, t in enumerate(takes):
        row = combined[i]
        top = np.argsort(row)[::-1]
        conf = float(row[top[0]] - row[top[1]])
        best, method = int(top[0]), "auto"
        if t.take_id in overrides:
            out.append(Assignment(t.take_id, overrides[t.take_id], 1.0, "manual",
                                  {p: float(v) for p, v in zip(panels, row)}))
            continue
        if conf < TIE_MARGIN and tiebreak is not None:
            cands = [specs[top[0]], specs[top[1]]]
            pick = tiebreak(t, cands)
            if pick is not None and pick in (c.panel for c in cands):
                best = panels.index(pick)
                method = "vlm"
        out.append(Assignment(
            t.take_id, panels[best], round(conf, 4), method,
            {p: round(float(v), 4) for p, v in zip(panels, row)},
            {k: {p: round(float(v), 4) for p, v in zip(panels, M[i])} for k, M in parts.items()},
        ))
    return out
