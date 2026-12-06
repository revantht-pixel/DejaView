"""Footage-quality checks that turn a wrong-looking result into an *uncertain* one."""

from __future__ import annotations

import cv2
import numpy as np

DARK_T = 35.0  # mean luma
BLUR_T = 25.0  # variance of Laplacian at 640 px width


def quality(frame: np.ndarray) -> tuple[float, float, list[str]]:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    bright = float(g.mean())
    issues = []
    if bright < DARK_T:
        issues.append(f"too dark (luma {bright:.0f})")
    if sharp < BLUR_T:
        issues.append(f"blurry (sharpness {sharp:.0f})")
    return sharp, bright, issues
