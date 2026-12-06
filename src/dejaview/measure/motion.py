"""Camera move from dense optical flow.

For each consecutive pair of (small, grey) frames we compute Farneback flow, read
it at well-textured points, and fit a similarity transform (scale + rotation +
translation) about the image centre with RANSAC, so a moving actor is treated as
an outlier. Per-pair parameters are median-filtered over time to remove handheld
jitter, accumulated, and classified with dead-zone thresholds.

Sign conventions (see ``spec``): content moving right (+tx) means the camera
panned left; content moving down (+ty) means the camera tilted up; content
growing (scale > 1) means a push-in.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..spec import Move, MoveStats

FLOW_FPS = 6.0  # motion is sampled denser than the 2 fps used elsewhere
FLOW_WIDTH = 320

PAN_T = 0.15  # total content shift (fraction of frame) for a pan / tilt
ZOOM_T = 0.12  # total relative scale change for a push / pull
AMBIGUOUS = 0.6  # strongest cue between AMBIGUOUS*threshold and threshold => uncertain
JITTER_T = 0.012  # median per-pair residual (fraction of width) above which footage counts as shaky


@dataclass
class MotionResult:
    move: Move
    stats: MoveStats
    uncertain: str | None
    per_pair: np.ndarray  # (n, 3): tx, ty, log_scale per pair (normalised, unfiltered)
    strength: dict[str, float]


def _pair_motion(prev: np.ndarray, cur: np.ndarray) -> tuple[float, float, float] | None:
    h, w = prev.shape
    flow = cv2.calcOpticalFlowFarneback(prev, cur, None, pyr_scale=0.5, levels=4, winsize=21,
                                        iterations=3, poly_n=7, poly_sigma=1.5, flags=0)
    pts = cv2.goodFeaturesToTrack(prev, maxCorners=400, qualityLevel=0.01, minDistance=8)
    if pts is None or len(pts) < 12:
        # textureless: fall back to a coarse grid
        ys, xs = np.mgrid[8:h - 8:16, 8:w - 8:16]
        pts = np.stack([xs.ravel(), ys.ravel()], 1).astype(np.float32)
    else:
        pts = pts.reshape(-1, 2)
    ix = pts[:, 0].round().astype(int).clip(0, w - 1)
    iy = pts[:, 1].round().astype(int).clip(0, h - 1)
    d = flow[iy, ix]
    c = np.array([w / 2, h / 2], np.float32)
    src = pts - c
    dst = pts + d - c
    M, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=1.5,
                                         maxIters=2000, confidence=0.99)
    if M is None:
        return None
    s = float(np.hypot(M[0, 0], M[1, 0]))
    return float(M[0, 2]) / w, float(M[1, 2]) / h, float(np.log(max(s, 1e-6)))


def _medfilt(x: np.ndarray, k: int = 3) -> np.ndarray:
    if len(x) < k:
        return x.copy()
    p = k // 2
    xp = np.pad(x, (p, p), mode="edge")
    return np.array([np.median(xp[i:i + k]) for i in range(len(x))])


def sample_gray(path: str, fps: float = FLOW_FPS, width: int = FLOW_WIDTH) -> list[np.ndarray]:
    from ..video import sample_frames

    _, frames = sample_frames(path, fps=fps, width=width, max_frames=240)
    return [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]


def classify(tx: float, ty: float, scale: float) -> tuple[Move, dict[str, float], bool]:
    """Pick the dominant move; returns (move, strengths, ambiguous)."""
    ls = float(np.log(scale))
    strength = {
        "pan": abs(tx) / PAN_T,
        "tilt": abs(ty) / PAN_T,
        "zoom": abs(ls) / np.log(1 + ZOOM_T),
    }
    kind, top = max(strength.items(), key=lambda kv: kv[1])
    others = sorted(strength.values())[-2]
    ambiguous = AMBIGUOUS <= top < 1.0 or (top >= 1.0 and others >= 0.8 * top)
    if top < 1.0:
        return Move.STATIC, strength, ambiguous
    if kind == "pan":
        return (Move.PAN_LEFT if tx > 0 else Move.PAN_RIGHT), strength, ambiguous
    if kind == "tilt":
        return (Move.TILT_UP if ty > 0 else Move.TILT_DOWN), strength, ambiguous
    return (Move.PUSH_IN if ls > 0 else Move.PULL_OUT), strength, ambiguous


def measure_motion(gray_frames: list[np.ndarray]) -> MotionResult:
    pairs = []
    for a, b in zip(gray_frames[:-1], gray_frames[1:]):
        m = _pair_motion(a, b)
        if m is not None:
            pairs.append(m)
    if not pairs:
        return MotionResult(Move.STATIC, MoveStats(), "too few frames to measure motion",
                            np.zeros((0, 3)), {})
    P = np.array(pairs)
    F = np.stack([_medfilt(P[:, j]) for j in range(3)], 1)
    jitter = float(np.median(np.abs(P[:, :2] - F[:, :2]))) if len(P) >= 3 else 0.0
    tx, ty, lsc = F.sum(0)
    move, strength, ambiguous = classify(tx, ty, float(np.exp(lsc)))
    unc = None
    if ambiguous:
        unc = "camera move is borderline: " + ", ".join(f"{k} {v:.2f}" for k, v in strength.items())
    elif jitter > JITTER_T:
        unc = f"shaky footage (jitter {jitter:.3f})"
    stats = MoveStats(tx=float(tx), ty=float(ty), scale=float(np.exp(lsc)), jitter=jitter)
    return MotionResult(move, stats, unc, P, strength)


def measure_motion_file(path: str) -> MotionResult:
    return measure_motion(sample_gray(path))
