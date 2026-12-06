"""Read storyboard panel sketches into ``ShotSpec``s with a local VLM (qwen2.5vl via Ollama).

The model is asked for structured JSON (Ollama ``format=<JSON schema>``, temperature 0);
the JSON is then mapped into a :class:`~dejaview.spec.ShotSpec`. Out-of-range or unknown
values are dropped (left ``None`` = unspecified) rather than failing, and any error
(Ollama down, timeout, bad JSON) yields an empty spec whose ``notes`` explain the failure.
The reader never raises: the spec is always editable by hand afterwards.
"""

from __future__ import annotations

import json
import logging
import math
import re
from typing import Any

import cv2
import ollama

from dejaview.spec import Move, ShotSize, ShotSpec, SpecSource, SubjectPos

log = logging.getLogger(__name__)

DEFAULT_MODEL = "qwen2.5vl:7b"
MAX_SIDE = 1024

_SIZES = [s.value for s in ShotSize]
_SUBJECTS = [s.value for s in SubjectPos]
_MOVES = [m.value for m in Move]


def _nullable_enum(values: list[str]) -> dict:
    return {"anyOf": [{"type": "string", "enum": values}, {"type": "null"}]}


_CELL_SCHEMA = {
    "anyOf": [
        {
            "type": "array",
            "items": {"type": "integer", "minimum": 0, "maximum": 2},
            "minItems": 2,
            "maxItems": 2,
        },
        {"type": "null"},
    ]
}

_BOX_SCHEMA = {
    "anyOf": [
        {"type": "array", "items": {"type": "integer"}, "minItems": 4, "maxItems": 4},
        {"type": "null"},
    ]
}

#: JSON schema for one panel. ``notes`` comes first so the model transcribes the handwriting
#: before deciding on move / duration, and ``arrows`` makes it look for drawn arrows before
#: choosing ``move``. The three boxes use qwen2.5-VL's pixel grounding; subject,
#: focal_cell and shot_size are computed from them geometrically (see ``_geometry``), and the
#: model's own enum answers are only a fallback when the boxes are missing or implausible.
PANEL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "notes": {"type": "string"},
        "frame_box": _BOX_SCHEMA,
        "head_box": _BOX_SCHEMA,
        "person_box": _BOX_SCHEMA,
        "arrows": {"type": "string"},
        "shot_size": _nullable_enum(_SIZES),
        "subject": _nullable_enum(_SUBJECTS),
        "focal_cell": _CELL_SCHEMA,
        "move": _nullable_enum(_MOVES),
        "duration_s": {"anyOf": [{"type": "number"}, {"type": "null"}]},
    },
    "required": [
        "notes", "frame_box", "head_box", "person_box", "arrows",
        "shot_size", "subject", "focal_cell", "move", "duration_s",
    ],
}

#: Same as PANEL_SCHEMA without the panel-only fields, for judging keyframes of a take.
TAKE_SCHEMA: dict = {
    "type": "object",
    "properties": {k: PANEL_SCHEMA["properties"][k] for k in ("shot_size", "subject", "focal_cell", "move")},
    "required": ["shot_size", "subject", "focal_cell", "move"],
}

_VOCAB = """\
Shot size (shot_size) - judge it by where the BOTTOM EDGE of the frame cuts the main person:
  ECU = extreme close-up: only part of the face fills the frame (eyes, mouth).
  CU  = close-up: the whole head, frame bottom at the chin/neck or top of the shoulders.
  MCU = medium close-up: frame bottom cuts across the chest (head and shoulders plus upper chest).
  MS  = medium shot: frame bottom at the waist / hips.
  MLS = medium long shot (cowboy): frame bottom at the knees / thighs.
  LS  = long / full shot: the whole body from head to feet is inside the frame and fills much of its height.
  ELS = extreme long shot: the whole body is visible but small (less than about a third of the frame height), lots of surroundings.
Subject position (subject) - where the main person's head/body centre is horizontally inside the frame:
  left_third = in the left part (roughly the left 40% of the frame width),
  center = near the middle, right_third = in the right part (roughly the right 40%).
  Look carefully: storyboard subjects are often deliberately off-centre.
Focal cell (focal_cell) - divide the frame into a 3x3 grid. Give [col, row] of the cell where the eye
  goes first (usually the person's face/head). col 0 = left, 1 = middle, 2 = right; row 0 = top,
  1 = middle, 2 = bottom. [0, 0] is the top-left cell.
Camera move (move) - named from the CAMERA's point of view:
  static, pan_left, pan_right (camera turns left/right), tilt_up, tilt_down (camera tilts up/down),
  push_in (camera moves toward the subject, frame gets tighter), pull_out (camera moves away, frame gets wider)."""

#: Prompt for reading one storyboard panel.
PANEL_PROMPT = f"""You are reading one storyboard panel: a rough sketch of a planned film shot.
The drawn rectangle is the camera frame; judge everything relative to that rectangle, not the whole page.
There may be handwritten notes inside or around the frame (for example "MS - push in - 5s").

{_VOCAB}
Arrows drawn anywhere on a panel (often a long arrow across the top) usually indicate the camera move: a horizontal arrow pointing right = pan_right,
pointing left = pan_left, up/down arrows = tilt_up/tilt_down, arrows pointing inward from the corners
toward the subject = push_in, arrows pointing outward to the corners = pull_out.
Duration (duration_s) is often written like "5s" or "3 sec"; give it in seconds.

Fill the JSON fields:
- notes: transcribe any handwritten or printed text you can read on the panel, verbatim ("" if none).
  Ignore a lone panel number in the page corner.
- frame_box: bounding box [x1, y1, x2, y2] in pixels of the drawn camera-frame rectangle
  (the whole image if no rectangle is drawn).
- head_box: bounding box [x1, y1, x2, y2] in pixels of the main person's head (null if no person).
- person_box: bounding box [x1, y1, x2, y2] in pixels of the visible part of the main person's body,
  from the top of the head down to the lowest visible part (null if no person).
- arrows: describe every arrow drawn on the panel and which way it points, e.g. "one long arrow across
  the top pointing left" or "four arrows from the corners pointing inward" ("" if there are none).
- shot_size and subject: ALWAYS estimate these from the drawing of the person, even without notes.
  If the notes name a shot size (ECU, CU, MCU, MS, MLS, LS, ELS), use it.
- focal_cell: estimate from the drawing (where the person's head is).
- move: use the notes or arrows. If there are no arrows and no move written, use null.
- duration_s: only if a duration is written; otherwise null.
Use null rather than guessing when a field is not indicated at all."""

#: Prompt for judging a take from a few keyframes (the "VLM only" ablation arm).
TAKE_PROMPT = f"""These images are keyframes from ONE filmed take, in time order (first to last).
Estimate how the take is framed and how the camera moved.

{_VOCAB}
For move, compare the keyframes: if the scene content slides left between frames the camera panned right
(and vice versa); if the content slides down the camera tilted up; if the person grows larger the camera
pushed in; if nothing changes, static.
Judge shot_size, subject and focal_cell on the middle keyframe. Use null if there is no person or you cannot tell."""


# --------------------------------------------------------------------------- helpers


def _chat(model: str, messages: list[dict], fmt: dict, timeout: float) -> str:
    """Single Ollama call; returns the message content. Patched in tests."""
    client = ollama.Client(timeout=timeout)
    resp = client.chat(model=model, messages=messages, format=fmt, options={"temperature": 0})
    return resp["message"]["content"]


def _image_bytes(path: str, max_side: int = MAX_SIDE) -> bytes:
    """Load an image, shrink so the long side is <= max_side, return JPEG bytes."""
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read image {path}")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise ValueError(f"cannot encode image {path}")
    return buf.tobytes()


def _enum_or_none(enum_cls, v: Any):
    if v is None:
        return None
    if isinstance(v, str):
        s = v.strip()
        for cand in (s, s.lower(), s.upper(), s.lower().replace(" ", "_").replace("-", "_")):
            try:
                return enum_cls(cand)
            except ValueError:
                pass
    return None


def _cell_or_none(v: Any) -> tuple[int, int] | None:
    if not isinstance(v, (list, tuple)) or len(v) != 2:
        return None
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and float(x).is_integer() for x in v):
        return None
    c, r = int(v[0]), int(v[1])
    return (c, r) if 0 <= c <= 2 and 0 <= r <= 2 else None


def _duration_or_none(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        d = float(v)
    except (TypeError, ValueError):
        return None
    return d if math.isfinite(d) and 0 < d <= 600 else None


def _map_fields(data: dict) -> dict:
    """Model JSON -> validated field values (bad values become None)."""
    return {
        "shot_size": _enum_or_none(ShotSize, data.get("shot_size")),
        "subject": _enum_or_none(SubjectPos, data.get("subject")),
        "focal_cell": _cell_or_none(data.get("focal_cell")),
        "move": _enum_or_none(Move, data.get("move")),
    }


# Head height / frame height boundaries between neighbouring shot sizes for a frame that cuts the
# body. Derived from body proportions (~7.5 head-heights tall, chest at ~2.3, waist ~3.4, knees ~5.5)
# plus a little headroom, taking roughly the geometric mean between neighbouring sizes.
_HEAD_FRAC_BOUNDS: tuple[tuple[float, ShotSize], ...] = (
    (0.90, ShotSize.ECU),
    (0.47, ShotSize.CU),
    (0.32, ShotSize.MCU),
    (0.21, ShotSize.MS),
)
_ELS_PERSON_FRAC = 0.35  # a full figure shorter than this fraction of the frame height -> ELS

_NOTE_SIZES = {
    "ECU": ShotSize.ECU, "XCU": ShotSize.ECU, "BCU": ShotSize.ECU,
    "CU": ShotSize.CU, "MCU": ShotSize.MCU, "MS": ShotSize.MS, "MLS": ShotSize.MLS,
    "LS": ShotSize.LS, "WS": ShotSize.LS, "FS": ShotSize.LS,
    "ELS": ShotSize.ELS, "EWS": ShotSize.ELS, "XLS": ShotSize.ELS, "XWS": ShotSize.ELS,
}
_NOTE_SIZE_RE = re.compile(r"\b(" + "|".join(sorted(_NOTE_SIZES, key=len, reverse=True)) + r")\b")


def _box_or_none(v: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        return None
    if not all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in v):
        return None
    x1, y1, x2, y2 = (float(x) for x in v)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def size_from_notes(notes: str) -> ShotSize | None:
    """An explicitly written shot-size abbreviation (upper case, e.g. "MS", "ECU"), if any."""
    m = _NOTE_SIZE_RE.search(notes or "")
    return _NOTE_SIZES[m.group(1)] if m else None


def _geometry(data: dict) -> dict:
    """subject / focal_cell / shot_size from the grounding boxes, relative to the frame box.

    Returns only the fields it could derive.
    """
    frame = _box_or_none(data.get("frame_box"))
    if frame is None:
        return {}
    fx1, fy1, fx2, fy2 = frame
    fw, fh = fx2 - fx1, fy2 - fy1
    if fw < 20 or fh < 20:
        return {}

    def rel(x: float, y: float) -> tuple[float, float]:
        return (x - fx1) / fw, (y - fy1) / fh

    def inside(u: float, v: float, tol: float = 0.05) -> bool:
        return -tol <= u <= 1 + tol and -tol <= v <= 1 + tol

    out: dict = {}
    head = _box_or_none(data.get("head_box"))
    person = _box_or_none(data.get("person_box"))
    if head is not None:
        hu, hv = rel((head[0] + head[2]) / 2, (head[1] + head[3]) / 2)
        if not inside(hu, hv):
            head = None
    if person is not None:
        pu, pv = rel((person[0] + person[2]) / 2, (person[1] + person[3]) / 2)
        if not inside(pu, pv):
            person = None

    if head is not None:
        anchor = (hu, hv)
    elif person is not None:  # no head drawn: use the upper part of the figure
        anchor = rel((person[0] + person[2]) / 2, person[1] + 0.15 * (person[3] - person[1]))
    else:
        return {}
    u, v = (min(max(a, 0.0), 1.0) for a in anchor)
    out["subject"] = SubjectPos.from_x(u)
    out["focal_cell"] = (min(2, int(3 * u)), min(2, int(3 * v)))

    head_frac = (head[3] - head[1]) / fh if head is not None else None
    feet_inside = person is not None and person[3] < fy2 - 0.03 * fh
    if feet_inside and (head_frac is None or head_frac < _HEAD_FRAC_BOUNDS[-1][0]):
        person_frac = (min(person[3], fy2) - max(person[1], fy1)) / fh
        out["shot_size"] = ShotSize.ELS if person_frac < _ELS_PERSON_FRAC else ShotSize.LS
    elif head_frac is not None:
        out["shot_size"] = next((size for bound, size in _HEAD_FRAC_BOUNDS if head_frac > bound), ShotSize.MLS)
    return out


def parse_panel_json(raw: str, panel: int, image_path: str | None = None) -> ShotSpec:
    """Map the model's raw JSON text into a ShotSpec (raises on unparseable JSON).

    Precedence: shot size written in the notes > geometry from the boxes > the model's enum answer;
    subject / focal_cell: geometry > the model's enum answer.
    """
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("model output is not a JSON object")
    notes = data.get("notes")
    notes = notes.strip() if isinstance(notes, str) else ""
    fields = _map_fields(data)
    fields.update(_geometry(data))
    noted = size_from_notes(notes)
    if noted is not None:
        fields["shot_size"] = noted
    return ShotSpec(
        panel=panel,
        **fields,
        duration_s=_duration_or_none(data.get("duration_s")),
        notes=notes,
        source=SpecSource.VLM,
        image_path=image_path,
    )


def _short(e: Exception) -> str:
    msg = f"{type(e).__name__}: {e}".replace("\n", " ")
    return msg[:120]


# --------------------------------------------------------------------------- public API


def read_panel(image_path: str, panel: int, model: str = DEFAULT_MODEL, timeout: float = 120) -> ShotSpec:
    """Read one storyboard panel image into a ShotSpec. Never raises."""
    image_path = str(image_path)
    try:
        img = _image_bytes(image_path)
        raw = _chat(
            model,
            [{"role": "user", "content": PANEL_PROMPT, "images": [img]}],
            PANEL_SCHEMA,
            timeout,
        )
        return parse_panel_json(raw, panel, image_path)
    except Exception as e:  # noqa: BLE001 - reading must never break the pipeline
        log.warning("panel %s (%s) reading failed: %s", panel, image_path, e)
        return ShotSpec(
            panel=max(1, int(panel)),
            image_path=image_path,
            source=SpecSource.VLM,
            notes=f"(panel reading failed: {_short(e)})",
        )


def read_panels(paths: list[str], start: int = 1, **kw) -> list[ShotSpec]:
    """Read panels in order; panel numbers start at ``start``."""
    return [read_panel(p, start + i, **kw) for i, p in enumerate(paths)]


def judge_take_frames(frame_paths: list[str], model: str = DEFAULT_MODEL, timeout: float = 120) -> dict:
    """Ask the VLM to estimate shot_size / subject / focal_cell / move from 2-3 take keyframes.

    Returns ``{"shot_size": ShotSize|None, "subject": SubjectPos|None,
    "focal_cell": (col,row)|None, "move": Move|None}``, or ``{}`` on any failure.
    """
    try:
        if not frame_paths:
            return {}
        imgs = [_image_bytes(p) for p in frame_paths[:3]]
        raw = _chat(model, [{"role": "user", "content": TAKE_PROMPT, "images": imgs}], TAKE_SCHEMA, timeout)
        data = json.loads(raw)
        if not isinstance(data, dict):
            return {}
        return _map_fields(data)
    except Exception as e:  # noqa: BLE001
        log.warning("judge_take_frames failed: %s", e)
        return {}
