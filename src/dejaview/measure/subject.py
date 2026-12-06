"""Primary subject, shot size and horizontal position from YOLO11n-pose.

Shot size comes from *which body parts the frame cuts through* (lowest visible
keypoint), which does not depend on the lens. It is cross-checked against a scale
cue, ``head_frac`` = nose-to-shoulder distance / frame height; a disagreement of
two or more classes marks the field uncertain.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..spec import ShotSize, SubjectPos

# COCO keypoint indices
NOSE, L_EYE, R_EYE, L_EAR, R_EAR = 0, 1, 2, 3, 4
L_SHO, R_SHO, L_ELB, R_ELB, L_WRI, R_WRI = 5, 6, 7, 8, 9, 10
L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANK, R_ANK = 11, 12, 13, 14, 15, 16

KP_CONF = 0.5  # keypoint visibility threshold
PERSON_CONF = 0.35
CHEST_UNITS = 1.3  # frame bottom this many nose-shoulder units below the shoulders => chest visible (MCU)
ELS_BODY_FRAC = 0.4  # full body shorter than this fraction of frame height => ELS

# head_frac (nose-to-shoulder / frame height) upper bounds, loosest first; used as a cross-check
_HEAD_FRAC_BANDS = [
    (0.04, ShotSize.ELS),
    (0.10, ShotSize.LS),
    (0.135, ShotSize.MLS),
    (0.18, ShotSize.MS),
    (0.25, ShotSize.MCU),
    (0.45, ShotSize.CU),
    (9.99, ShotSize.ECU),
]

MODEL_DIR = Path(os.environ.get("DEJAVIEW_MODELS", Path(__file__).resolve().parents[3] / "data" / "models"))


@lru_cache(maxsize=1)
def _model():
    from ultralytics import YOLO

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    return YOLO(str(MODEL_DIR / "yolo11n-pose.pt"))


def _device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


@dataclass
class PersonObs:
    """One detected primary subject in one frame (pixel coords)."""

    box: np.ndarray  # x0, y0, x1, y1
    kp: np.ndarray  # (17, 3): x, y, conf
    conf: float
    frame_w: int
    frame_h: int

    def vis(self, i: int) -> bool:
        x, y, c = self.kp[i]
        return c >= KP_CONF and 0 <= x < self.frame_w and 0 <= y < self.frame_h * 0.995

    def any_vis(self, *idx: int) -> bool:
        return any(self.vis(i) for i in idx)

    def mean_y(self, *idx: int) -> float | None:
        ys = [self.kp[i, 1] for i in idx if self.vis(i)]
        return float(np.mean(ys)) if ys else None

    @property
    def head_unit(self) -> float | None:
        """Nose (or eye/ear) to shoulder-line distance in px."""
        top = self.mean_y(NOSE) or self.mean_y(L_EYE, R_EYE, L_EAR, R_EAR)
        sho = self.mean_y(L_SHO, R_SHO)
        if top is None or sho is None or sho <= top:
            return None
        return sho - top

    @property
    def head_frac(self) -> float | None:
        u = self.head_unit
        return u / self.frame_h if u else None

    @property
    def anchor_x(self) -> float:
        """Normalised x of the head/upper torso (what framing guides care about)."""
        pts = [self.kp[i, 0] for i in (NOSE, L_EYE, R_EYE, L_SHO, R_SHO) if self.vis(i)]
        x = float(np.median(pts)) if pts else float((self.box[0] + self.box[2]) / 2)
        return x / self.frame_w

    @property
    def anchor_y(self) -> float:
        pts = [self.kp[i, 1] for i in (NOSE, L_EYE, R_EYE) if self.vis(i)]
        y = float(np.median(pts)) if pts else float(self.box[1])
        return y / self.frame_h


def size_from_keypoints(p: PersonObs) -> ShotSize | None:
    """Lowest visible body landmark → shot size."""
    if p.any_vis(L_ANK, R_ANK):
        body_h = (p.box[3] - p.box[1]) / p.frame_h
        return ShotSize.ELS if body_h < ELS_BODY_FRAC else ShotSize.LS
    if p.any_vis(L_KNEE, R_KNEE):
        return ShotSize.MLS
    if p.any_vis(L_HIP, R_HIP):
        return ShotSize.MS
    if p.any_vis(L_SHO, R_SHO):
        sho = p.mean_y(L_SHO, R_SHO)
        u = p.head_unit
        if u and (p.frame_h - sho) / u >= CHEST_UNITS:
            return ShotSize.MCU
        return ShotSize.CU
    if p.any_vis(NOSE, L_EYE, R_EYE, L_EAR, R_EAR):
        return ShotSize.ECU
    return None


def size_from_head_frac(hf: float | None) -> ShotSize | None:
    if hf is None:
        return None
    for ub, size in _HEAD_FRAC_BANDS:
        if hf < ub:
            return size
    return ShotSize.ECU


def detect(frames: list[np.ndarray]) -> list[PersonObs | None]:
    """Primary subject per frame: the largest confident person."""
    if not frames:
        return []
    results = _model().predict(frames, verbose=False, conf=PERSON_CONF, device=_device())
    out: list[PersonObs | None] = []
    for f, r in zip(frames, results):
        h, w = f.shape[:2]
        if r.boxes is None or len(r.boxes) == 0 or r.keypoints is None:
            out.append(None)
            continue
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        kps = r.keypoints.data.cpu().numpy()
        area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        i = int(np.argmax(area * confs))
        out.append(PersonObs(boxes[i], kps[i], float(confs[i]), w, h))
    return out


@dataclass
class SubjectResult:
    shot_size: ShotSize | None
    subject_x: float | None
    subject_y: float | None
    subject: SubjectPos | None
    head_frac: float | None
    person_frames: float
    uncertain: dict[str, str]
    per_frame: list[PersonObs | None]


def _median_ordinal(sizes: list[ShotSize]) -> ShotSize:
    o = int(np.round(np.median([s.ordinal for s in sizes])))
    return list(ShotSize)[o]


def measure_subject(frames: list[np.ndarray], max_frames: int = 10) -> SubjectResult:
    """Run pose on up to ``max_frames`` evenly spaced frames and aggregate."""
    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        frames = [frames[i] for i in idx]
    obs = detect(frames)
    seen = [o for o in obs if o is not None]
    frac = len(seen) / max(1, len(obs))
    unc: dict[str, str] = {}
    if not seen:
        return SubjectResult(None, None, None, None, None, 0.0,
                             {"shot_size": "no person detected", "subject": "no person detected"}, obs)

    kp_sizes = [s for s in (size_from_keypoints(o) for o in seen) if s is not None]
    hfs = [o.head_frac for o in seen if o.head_frac is not None]
    head_frac = float(np.median(hfs)) if hfs else None
    size = _median_ordinal(kp_sizes) if kp_sizes else size_from_head_frac(head_frac)
    cross = size_from_head_frac(head_frac)
    if size is not None and cross is not None and abs(size.ordinal - cross.ordinal) >= 2:
        unc["shot_size"] = f"body cut says {size.value}, head scale says {cross.value}"
    if kp_sizes and len(set(kp_sizes)) > 1:
        spread = max(s.ordinal for s in kp_sizes) - min(s.ordinal for s in kp_sizes)
        if spread >= 2:
            unc.setdefault("shot_size", "shot size changes during the take")

    xs = [o.anchor_x for o in seen]
    ys = [o.anchor_y for o in seen]
    sx, sy = float(np.median(xs)), float(np.median(ys))
    if frac < 0.5:
        unc["subject"] = f"person visible in only {frac:.0%} of frames"
        unc.setdefault("shot_size", f"person visible in only {frac:.0%} of frames")
    elif float(np.max(xs) - np.min(xs)) > 0.35:
        unc["subject"] = "subject moves across the frame"
    return SubjectResult(size, sx, sy, SubjectPos.from_x(sx), head_frac, frac, unc, obs)
