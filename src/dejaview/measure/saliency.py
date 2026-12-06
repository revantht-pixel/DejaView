"""Composition focal point from spectral-residual saliency (a gaze proxy)."""

from __future__ import annotations

import cv2
import numpy as np

PEAK_RATIO = 1.08  # best cell must beat the runner-up by this factor, else uncertain


def saliency_map(frame: np.ndarray, width: int = 128) -> np.ndarray:
    """Spectral-residual saliency (Hou & Zhang, CVPR 2007), normalised to 0..1."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    g = cv2.resize(g, (width, round(width * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
    F = np.fft.fft2(g.astype(np.float32))
    log_amp = np.log(np.abs(F) + 1e-9)
    phase = np.angle(F)
    residual = log_amp - cv2.blur(log_amp, (3, 3))
    m = np.abs(np.fft.ifft2(np.exp(residual + 1j * phase))) ** 2
    m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 3)
    return m / (m.max() + 1e-9)


def cell_means(m: np.ndarray) -> np.ndarray:
    """3x3 array [row, col] of mean saliency."""
    h, w = m.shape
    out = np.zeros((3, 3))
    for r in range(3):
        for c in range(3):
            out[r, c] = m[r * h // 3:(r + 1) * h // 3, c * w // 3:(c + 1) * w // 3].mean()
    return out


def focal_cell(frames: list[np.ndarray]) -> tuple[tuple[int, int] | None, str | None, np.ndarray]:
    """(col,row) of the most salient thirds cell, averaged over ``frames``."""
    if not frames:
        return None, "no frames", np.zeros((3, 3))
    cm = np.mean([cell_means(saliency_map(f)) for f in frames], axis=0)
    flat = np.sort(cm.ravel())[::-1]
    r, c = np.unravel_index(int(np.argmax(cm)), cm.shape)
    unc = None
    if flat[1] > 0 and flat[0] / flat[1] < PEAK_RATIO:
        unc = "no single dominant focal point"
    return (int(c), int(r)), unc, cm


def cell_score(planned: tuple[int, int] | None, got: tuple[int, int] | None) -> float:
    """1 for the same cell, 0.5 for an adjacent one (incl. diagonal), else 0."""
    if planned is None:
        return 1.0
    if got is None:
        return 0.0
    d = max(abs(planned[0] - got[0]), abs(planned[1] - got[1]))
    return 1.0 if d == 0 else 0.5 if d == 1 else 0.0
