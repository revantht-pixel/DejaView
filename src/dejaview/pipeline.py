"""End-to-end check: measure takes → match to panels → score → diff → fix → (rephrase)."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

from .match.assign import Assignment, assign_takes
from .measure import measure_take
from .score.scorer import FLOOR, TAU, score_take
from .spec import ShotSpec, TakeMeasurement, TakeResult


@dataclass
class CheckOptions:
    tau: float = TAU
    floor: float = FLOOR  # any certain field below this fails the take (0 = proposal's rule)
    use_clip: bool = True
    use_order: bool = True
    vlm_tiebreak: bool = True
    phrase: bool = True  # qwen3 rewording of the rule text
    overrides: dict[str, int] = field(default_factory=dict)  # take_id -> panel
    kept: set[str] = field(default_factory=set)  # take_ids marked "keep it"


def measure_all(paths: list[str | Path], keyframe_dir: str | Path | None = None) -> list[TakeMeasurement]:
    return [measure_take(p, keyframe_dir=keyframe_dir) for p in paths]


def _phrase_all(results: list[TakeResult]) -> None:
    if os.environ.get("DEJAVIEW_NO_LLM") == "1":
        return
    try:
        from .feedback.phrasing import rephrase
    except ImportError:
        return
    todo = [r for r in results if r.fix]
    if not todo:
        return
    # Ollama serialises requests anyway; a small pool hides HTTP latency.
    with ThreadPoolExecutor(max_workers=2) as ex:
        for r, (txt, _used) in zip(todo, ex.map(lambda r: rephrase(r.fix), todo)):
            r.fix_phrased = txt


def check(specs: list[ShotSpec], takes: list[TakeMeasurement], opts: CheckOptions | None = None
          ) -> tuple[list[TakeResult], list[Assignment], dict[str, float]]:
    """Assign + score already-measured takes. Returns (results, assignments, timings)."""
    opts = opts or CheckOptions()
    timings: dict[str, float] = {}
    specs = sorted(specs, key=lambda s: s.panel)
    by_panel = {s.panel: s for s in specs}

    t = time.perf_counter()
    clip_sim = None
    if opts.use_clip and len(specs) > 1:
        from .match.clip import similarity

        clip_sim = similarity([m.keyframe_path for m in takes], [s.image_path for s in specs])
    timings["clip"] = time.perf_counter() - t

    t = time.perf_counter()
    tb = None
    if opts.vlm_tiebreak:
        from .match.tiebreak import vlm_tiebreak as tb
    assigns = assign_takes(specs, takes, clip_sim=clip_sim, use_order=opts.use_order,
                           overrides=opts.overrides, tiebreak=tb)
    timings["match"] = time.perf_counter() - t

    t = time.perf_counter()
    results: list[TakeResult] = []
    for m, a in zip(takes, assigns):
        spec = by_panel.get(a.panel)
        if spec is None:
            continue
        r = score_take(spec, m, tau=opts.tau, kept=m.take_id in opts.kept, floor=opts.floor)
        r.assign_confidence = a.confidence
        r.assign_method = a.method
        results.append(r)
    timings["score"] = time.perf_counter() - t

    t = time.perf_counter()
    if opts.phrase:
        _phrase_all(results)
    timings["phrase"] = time.perf_counter() - t
    return results, assigns, timings


def coverage(specs: list[ShotSpec], results: list[TakeResult]) -> list[dict]:
    """Per panel: best take (pass/kept preferred, then highest match) and counts."""
    rank = {"kept": 3, "pass": 2, "uncertain": 1, "fail": 0}
    out = []
    for s in sorted(specs, key=lambda s: s.panel):
        rs = [r for r in results if r.panel == s.panel]
        best = max(rs, key=lambda r: (rank[r.status], r.match), default=None)
        out.append({
            "panel": s.panel,
            "n_takes": len(rs),
            "best_take": best.take_id if best else None,
            "best_status": best.status if best else "missing",
            "best_match": best.match if best else None,
            "covered": bool(best and best.status in ("pass", "kept")),
        })
    return out
