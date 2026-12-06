"""Synthetic clips with known ground truth, for unit tests and demos.

A "world" image (textured background with a pasted person) is filmed by a virtual
camera: a crop window whose centre and width change over time. Moving the window
right is a ``pan_right``; shrinking it is a ``push_in``.

Shot sizes are produced by choosing where the frame's bottom edge cuts the body
(below the feet = LS, below the knees = MLS, below the hips = MS, ...), so a
pose model sees exactly the body parts the shot size implies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from .spec import Move, ShotSize, SubjectPos

# Person sprite: person #1 in ultralytics' bundled bus.jpg (keypoints measured with yolo11n-pose).
_SPRITE_BOX = (44, 385, 222, 915)  # x0, y0, x1, y1 in bus.jpg
_SPRITE_NOSE_X = 150  # approx head x in bus.jpg
_HEAD_TOP_Y = 400
_CUT_Y = {  # where the bottom edge of the frame cuts the body (bus.jpg y)
    ShotSize.ECU: 485,
    ShotSize.CU: 520,
    ShotSize.MCU: 578,
    ShotSize.MS: 690,
    ShotSize.MLS: 780,
    ShotSize.LS: 912,
    ShotSize.ELS: 912,
}
# fraction of frame height occupied from head top to cut line
_FILL = {ShotSize.ECU: 1.0, ShotSize.CU: 0.9, ShotSize.MCU: 0.88, ShotSize.MS: 0.88,
         ShotSize.MLS: 0.88, ShotSize.LS: 0.8, ShotSize.ELS: 0.34}


def _bus_image() -> np.ndarray:
    import ultralytics

    p = Path(ultralytics.__file__).parent / "assets" / "bus.jpg"
    img = cv2.imread(str(p))
    if img is None:
        raise FileNotFoundError(p)
    return img


def texture(w: int, h: int, seed: int = 0) -> np.ndarray:
    """Busy, non-repeating background so optical flow has something to lock onto."""
    rng = np.random.default_rng(seed)
    noise = rng.random((h // 8 + 1, w // 8 + 1, 3)).astype(np.float32)
    img = cv2.resize(noise, (w, h), interpolation=cv2.INTER_CUBIC)
    img = (img * 140 + 60).clip(0, 255).astype(np.uint8)
    for _ in range(int(w * h / 4000)):
        c = tuple(int(v) for v in rng.integers(0, 255, 3))
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        if rng.random() < 0.5:
            s = int(rng.integers(6, 40))
            cv2.rectangle(img, (x, y), (x + s, y + int(rng.integers(6, 40))), c, -1)
        else:
            cv2.circle(img, (x, y), int(rng.integers(4, 25)), c, -1)
    return cv2.GaussianBlur(img, (3, 3), 0)


@dataclass
class ClipSpec:
    """Ground truth for one synthetic take."""

    duration_s: float = 4.0
    fps: int = 30
    size: tuple[int, int] = (640, 360)  # output w, h
    shot_size: ShotSize | None = ShotSize.MS  # None = no person
    subject_x: float = 0.5  # where the subject sits at the *start* (0..1 of frame width)
    move: Move = Move.STATIC
    move_amount: float = 0.3  # pan/tilt: fraction of frame; push/pull: relative scale change
    shake: float = 0.0  # px std of handheld jitter
    seed: int = 0
    extra: dict = field(default_factory=dict)

    @property
    def subject(self) -> SubjectPos:
        return SubjectPos.from_x(self.subject_x)


def _world(spec: ClipSpec):
    """Build the world image and the initial camera window (cx, cy, win_w)."""
    W, H = spec.size
    margin = 1.0 + max(spec.move_amount, 0.3) * 2.2
    ww, wh = int(W * margin) + 64, int(H * margin) + 64
    world = texture(ww, wh, spec.seed)
    cx0, cy0 = ww / 2, wh / 2
    win_w = float(W)
    # zoom moves need room: a pull-out starts tight; a push-in starts wide.
    if spec.move == Move.PULL_OUT:
        win_w = W / (1 + spec.move_amount)
    if spec.shot_size is not None:
        bus = _bus_image()
        x0, y0, x1, y1 = _SPRITE_BOX
        cut = _CUT_Y[spec.shot_size]
        sprite = bus[y0:min(y1, cut), x0:x1]
        win_h = win_w * H / W
        visible = cut - _HEAD_TOP_Y
        scale = (_FILL[spec.shot_size] * win_h) / visible
        sprite = cv2.resize(sprite, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        sh, sw = sprite.shape[:2]
        # world coords of the window's top-left
        wx0, wy0 = cx0 - win_w / 2, cy0 - win_h / 2
        # head x at subject_x; cut line at the frame bottom (ELS: lower third)
        head_off = (_SPRITE_NOSE_X - x0) * scale
        px = int(wx0 + spec.subject_x * win_w - head_off)
        if spec.shot_size == ShotSize.ELS:
            py = int(wy0 + 0.75 * win_h - sh)
        else:
            py = int(wy0 + win_h - sh)  # sprite bottom (the cut line) on the frame bottom
        _paste(world, sprite, px, py)
    return world, (cx0, cy0, win_w)


def _paste(dst: np.ndarray, src: np.ndarray, x: int, y: int) -> None:
    H, W = dst.shape[:2]
    h, w = src.shape[:2]
    xa, ya, xb, yb = max(x, 0), max(y, 0), min(x + w, W), min(y + h, H)
    if xa >= xb or ya >= yb:
        return
    dst[ya:yb, xa:xb] = src[ya - y:yb - y, xa - x:xb - x]


def render_frames(spec: ClipSpec):
    W, H = spec.size
    world, (cx0, cy0, w0) = _world(spec)
    n = max(1, int(round(spec.duration_s * spec.fps)))
    rng = np.random.default_rng(spec.seed + 1)
    a = spec.move_amount
    for i in range(n):
        t = i / max(1, n - 1)
        t = t * t * (3 - 2 * t)  # ease in/out like a real move
        cx, cy, ww = cx0, cy0, w0
        if spec.move == Move.PAN_RIGHT:
            cx += a * W * t
        elif spec.move == Move.PAN_LEFT:
            cx -= a * W * t
        elif spec.move == Move.TILT_DOWN:
            cy += a * H * t
        elif spec.move == Move.TILT_UP:
            cy -= a * H * t
        elif spec.move == Move.PUSH_IN:
            ww = w0 / (1 + a * t)
        elif spec.move == Move.PULL_OUT:
            ww = w0 * (1 + a * t)
        if spec.shake:
            cx += rng.normal(0, spec.shake)
            cy += rng.normal(0, spec.shake)
        wh = ww * H / W
        # affine map: world window -> output frame
        s = W / ww
        M = np.float32([[s, 0, -(cx - ww / 2) * s], [0, s, -(cy - wh / 2) * s]])
        yield cv2.warpAffine(world, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def make_clip(spec: ClipSpec, out_path: str | os.PathLike) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    W, H = spec.size
    vw = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), spec.fps, (W, H))
    for f in render_frames(spec):
        vw.write(f)
    vw.release()
    return out_path


def make_still(spec: ClipSpec, out_path: str | os.PathLike) -> Path:
    """First frame only (handy as a stand-in panel image)."""
    f = next(render_frames(spec))
    cv2.imwrite(str(out_path), f)
    return Path(out_path)
