"""Video metadata (ffprobe, with an OpenCV fallback) and frame sampling."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mts"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".heic"}

DEFAULT_FPS = 2.0
DEFAULT_WIDTH = 640


@dataclass
class VideoMeta:
    path: str
    duration_s: float
    fps: float
    width: int  # display width (after rotation)
    height: int
    rotation: int = 0
    created_at: float | None = None  # unix seconds


def _parse_rate(r: str | None) -> float:
    if not r or r == "0/0":
        return 0.0
    if "/" in r:
        n, d = r.split("/")
        return float(n) / float(d) if float(d) else 0.0
    return float(r)


def probe(path: str | os.PathLike) -> VideoMeta:
    """Read duration, fps, display size, rotation and creation time."""
    path = str(path)
    if shutil.which("ffprobe"):
        try:
            out = subprocess.run(
                ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path],
                capture_output=True, text=True, timeout=30, check=True,
            ).stdout
            return _from_ffprobe(path, json.loads(out))
        except (subprocess.SubprocessError, json.JSONDecodeError, KeyError, StopIteration):
            pass
    return _from_opencv(path)


def _from_ffprobe(path: str, info: dict) -> VideoMeta:
    vs = next(s for s in info["streams"] if s.get("codec_type") == "video")
    fps = _parse_rate(vs.get("avg_frame_rate")) or _parse_rate(vs.get("r_frame_rate"))
    dur = float(vs.get("duration") or info.get("format", {}).get("duration") or 0.0)
    w, h = int(vs["width"]), int(vs["height"])
    rot = 0
    if "rotate" in vs.get("tags", {}):
        rot = int(vs["tags"]["rotate"])
    for sd in vs.get("side_data_list", []) or []:
        if "rotation" in sd:
            rot = int(sd["rotation"])
    if abs(rot) % 180 == 90:
        w, h = h, w
    created = None
    ct = info.get("format", {}).get("tags", {}).get("creation_time") or vs.get("tags", {}).get("creation_time")
    if ct:
        try:
            created = datetime.fromisoformat(ct.replace("Z", "+00:00")).timestamp()
        except ValueError:
            created = None
    if created is None:
        created = os.path.getmtime(path)
    if dur <= 0 and fps > 0 and vs.get("nb_frames"):
        dur = int(vs["nb_frames"]) / fps
    return VideoMeta(path, dur, fps, w, h, rot, created)


def _from_opencv(path: str) -> VideoMeta:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return VideoMeta(path, n / fps if fps else 0.0, fps, w, h, 0, os.path.getmtime(path))


def resize_to_width(img: np.ndarray, width: int) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)


def sample_frames(
    path: str | os.PathLike, fps: float = DEFAULT_FPS, width: int = DEFAULT_WIDTH, max_frames: int = 120,
    meta: VideoMeta | None = None,
) -> tuple[list[float], list[np.ndarray]]:
    """Frames at ~``fps`` (BGR, ``width`` px wide, display orientation).

    Uses one ffmpeg pass (hardware decode + fps/scale filters) when ffmpeg is
    available, which is much faster than OpenCV on 4K phone footage.
    """
    if shutil.which("ffmpeg"):
        try:
            return _sample_ffmpeg(str(path), fps, width, max_frames, meta or probe(path))
        except (subprocess.SubprocessError, ValueError, OSError):
            pass
    return _sample_opencv(path, fps, width, max_frames)


def _thin(times: list[float], frames: list[np.ndarray], max_frames: int):
    if len(frames) > max_frames:
        idx = np.linspace(0, len(frames) - 1, max_frames).round().astype(int)
        times = [times[k] for k in idx]
        frames = [frames[k] for k in idx]
    return times, frames


def _sample_ffmpeg(path: str, fps: float, width: int, max_frames: int, meta: VideoMeta):
    if meta.width <= 0 or meta.height <= 0:
        raise ValueError("unknown frame size")
    h = max(2, 2 * round(width * meta.height / meta.width / 2))
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if os.uname().sysname == "Darwin":
        cmd += ["-hwaccel", "videotoolbox"]
    cmd += ["-i", path, "-an", "-vf", f"fps={fps},scale={width}:{h}", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True, timeout=600, check=True).stdout
    fsz = width * h * 3
    n = len(raw) // fsz
    if n == 0:
        raise ValueError("ffmpeg produced no frames")
    arr = np.frombuffer(raw[: n * fsz], np.uint8).reshape(n, h, width, 3)
    frames = [arr[i].copy() for i in range(n)]
    times = [i / fps for i in range(n)]
    return _thin(times, frames, max_frames)


def _sample_opencv(path, fps: float, width: int, max_frames: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"cannot open video {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(src_fps / fps))
    times: list[float] = []
    frames: list[np.ndarray] = []
    i = 0
    while cap.grab():
        if i % step == 0:
            ok, f = cap.retrieve()
            if ok:
                times.append(i / src_fps)
                frames.append(resize_to_width(f, width))
        i += 1
    cap.release()
    return _thin(times, frames, max_frames)


def list_media(folder: str | os.PathLike, exts: set[str]) -> list[Path]:
    """Files in ``folder`` with one of ``exts``, sorted by name (natural-ish)."""
    import re

    def key(p: Path):
        return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", p.name)]

    return sorted((p for p in Path(folder).iterdir() if p.suffix.lower() in exts and not p.name.startswith(".")), key=key)
