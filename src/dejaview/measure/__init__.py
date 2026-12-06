"""Measure a take into the same fields as a shot spec."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np

from ..spec import FieldName, Move, TakeMeasurement
from ..video import probe, sample_frames
from .motion import FLOW_FPS, FLOW_WIDTH, measure_motion
from .quality import quality
from .saliency import focal_cell
from .subject import measure_subject

PANS = {Move.PAN_LEFT, Move.PAN_RIGHT}


def measure_take(path: str | Path, take_id: str | None = None, keyframe_dir: str | Path | None = None,
                 fps: float = 2.0, width: int = 640) -> TakeMeasurement:
    path = Path(path)
    take_id = take_id or path.stem
    timings: dict[str, float] = {}
    t0 = time.perf_counter()

    meta = probe(path)
    timings["probe"] = time.perf_counter() - t0

    t = time.perf_counter()
    # one decode at the motion rate; the 2 fps frames are a subset of it
    _, dense = sample_frames(path, fps=FLOW_FPS, width=width, max_frames=240, meta=meta)
    step = max(1, round(FLOW_FPS / fps))
    frames = dense[::step]
    gray = [cv2.cvtColor(cv2.resize(f, (FLOW_WIDTH, round(FLOW_WIDTH * f.shape[0] / f.shape[1])),
                                    interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY) for f in dense]
    timings["decode"] = time.perf_counter() - t
    if not frames:
        raise IOError(f"no frames decoded from {path}")

    t = time.perf_counter()
    subj = measure_subject(frames)
    timings["subject"] = time.perf_counter() - t

    t = time.perf_counter()
    mot = measure_motion(gray)
    timings["motion"] = time.perf_counter() - t

    t = time.perf_counter()
    # composition: judge the settled framing (middle-to-end) of the take
    tail = frames[len(frames) // 3:] or frames
    tail = tail[:: max(1, len(tail) // 4)]
    cell, cell_unc, _ = focal_cell(tail)
    timings["saliency"] = time.perf_counter() - t

    kf_idx = len(frames) // 2
    sharp, bright, issues = quality(frames[kf_idx])

    unc: dict[FieldName, str] = {}
    for k, v in subj.uncertain.items():
        if k == "subject" and mot.move in PANS and "moves across" in v:
            continue  # expected on a pan
        unc[FieldName(k)] = v
    if mot.uncertain:
        unc[FieldName.MOVE] = mot.uncertain
    if cell_unc:
        unc[FieldName.FOCAL_CELL] = cell_unc
    for issue in issues:
        for f in (FieldName.SHOT_SIZE, FieldName.SUBJECT, FieldName.FOCAL_CELL):
            unc.setdefault(f, issue)

    kf_path = None
    if keyframe_dir is not None:
        kd = Path(keyframe_dir)
        kd.mkdir(parents=True, exist_ok=True)
        kf_path = str(kd / f"{take_id}.jpg")
        cv2.imwrite(kf_path, frames[kf_idx], [cv2.IMWRITE_JPEG_QUALITY, 85])

    timings["total"] = time.perf_counter() - t0
    return TakeMeasurement(
        take_id=take_id, path=str(path), duration_s=meta.duration_s, fps=meta.fps,
        width=meta.width, height=meta.height, created_at=meta.created_at,
        shot_size=subj.shot_size, subject_x=subj.subject_x, subject_y=subj.subject_y,
        subject=subj.subject, head_frac=subj.head_frac, person_frames=subj.person_frames,
        focal_cell=cell, move=mot.move, move_stats=mot.stats,
        sharpness=sharp, brightness=bright, uncertain=unc, keyframe_path=kf_path,
        timings={k: round(v, 3) for k, v in timings.items()},
    )


__all__ = ["measure_take"]
