"""Core data types: shot specs (the plan), take measurements (the test), and scores.

Conventions used throughout the package
---------------------------------------
* Image coordinates: x grows to the right, y grows downward, both normalised to 0..1.
* ``focal_cell`` is ``(col, row)`` on a 3x3 grid, each in 0..2; ``(0, 0)`` is top-left.
* Camera moves are named from the *camera's* point of view. A camera that pans
  left makes scene content slide to the right in frame (positive flow ``tx``);
  a tilt up makes content slide down (positive ``ty``); a push-in makes content
  grow (``scale > 1``).
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator


class ShotSize(str, Enum):
    """Ordinal shot sizes, tightest first."""

    ECU = "ECU"  # extreme close-up: part of the face
    CU = "CU"  # close-up: head (and maybe shoulders)
    MCU = "MCU"  # medium close-up: chest up
    MS = "MS"  # medium shot: waist / hips up
    MLS = "MLS"  # medium long (cowboy): knees up
    LS = "LS"  # long / full shot: whole body
    ELS = "ELS"  # extreme long: body is small in the frame

    @property
    def ordinal(self) -> int:
        return list(ShotSize).index(self)


class SubjectPos(str, Enum):
    LEFT_THIRD = "left_third"
    CENTER = "center"
    RIGHT_THIRD = "right_third"

    @property
    def target_x(self) -> float:
        return {"left_third": 1 / 3, "center": 0.5, "right_third": 2 / 3}[self.value]

    @classmethod
    def from_x(cls, x: float) -> "SubjectPos":
        """Nearest of the three targets."""
        return min(cls, key=lambda p: abs(p.target_x - x))


class Move(str, Enum):
    STATIC = "static"
    PAN_LEFT = "pan_left"
    PAN_RIGHT = "pan_right"
    TILT_UP = "tilt_up"
    TILT_DOWN = "tilt_down"
    PUSH_IN = "push_in"
    PULL_OUT = "pull_out"


class SpecSource(str, Enum):
    VLM = "vlm"
    TYPED = "typed"
    EDITED = "edited"


class FieldName(str, Enum):
    SHOT_SIZE = "shot_size"
    SUBJECT = "subject"
    FOCAL_CELL = "focal_cell"
    MOVE = "move"
    DURATION = "duration_s"


SCORED_FIELDS: tuple[FieldName, ...] = tuple(FieldName)


def _check_cell(v: tuple[int, int] | None) -> tuple[int, int] | None:
    if v is None:
        return None
    c, r = v
    if not (0 <= c <= 2 and 0 <= r <= 2):
        raise ValueError(f"focal_cell must be (col,row) in 0..2, got {v}")
    return (int(c), int(r))


class ShotSpec(BaseModel):
    """The plan for one storyboard panel.

    Any field left as ``None`` is "unspecified" and is not scored.
    """

    panel: int = Field(ge=1, description="1-based panel number in storyboard order")
    shot_size: ShotSize | None = None
    subject: SubjectPos | None = None
    focal_cell: tuple[int, int] | None = Field(default=None, description="(col,row) on a 3x3 grid")
    move: Move | None = None
    duration_s: float | None = Field(default=None, gt=0)
    notes: str = ""
    source: SpecSource = SpecSource.TYPED
    image_path: str | None = Field(default=None, description="path to the panel sketch, if any")

    @field_validator("focal_cell")
    @classmethod
    def _v_cell(cls, v):
        return _check_cell(v)


class MoveStats(BaseModel):
    """Cumulative camera-motion estimate over the take (content motion, normalised)."""

    tx: float = 0.0  # total horizontal content shift / frame width (+ = content moved right)
    ty: float = 0.0  # total vertical content shift / frame height (+ = content moved down)
    scale: float = 1.0  # total content scale change (>1 = content grew, i.e. push in)
    jitter: float = 0.0  # median absolute frame-to-frame residual (shake indicator)


class TakeMeasurement(BaseModel):
    """What the take actually contains, measured from the footage."""

    take_id: str
    path: str
    duration_s: float
    fps: float
    width: int
    height: int
    created_at: float | None = Field(default=None, description="file mtime / creation time (for shooting order)")

    shot_size: ShotSize | None = None
    subject_x: float | None = Field(default=None, description="median subject x, 0..1")
    subject_y: float | None = None
    subject: SubjectPos | None = None
    head_frac: float | None = Field(default=None, description="median head height / frame height")
    person_frames: float = Field(default=0.0, description="fraction of sampled frames with a person")
    focal_cell: tuple[int, int] | None = None
    move: Move | None = None
    move_stats: MoveStats | None = None

    sharpness: float | None = None  # variance of Laplacian on keyframe
    brightness: float | None = None  # mean luma 0..255
    uncertain: dict[FieldName, str] = Field(default_factory=dict, description="field -> reason")

    keyframe_path: str | None = None
    timings: dict[str, float] = Field(default_factory=dict, description="stage -> seconds")

    @field_validator("focal_cell")
    @classmethod
    def _v_cell(cls, v):
        return _check_cell(v)

    def value(self, f: FieldName):
        return {
            FieldName.SHOT_SIZE: self.shot_size,
            FieldName.SUBJECT: self.subject,
            FieldName.FOCAL_CELL: self.focal_cell,
            FieldName.MOVE: self.move,
            FieldName.DURATION: self.duration_s,
        }[f]


class FieldScore(BaseModel):
    field: FieldName
    planned: str | None
    measured: str | None
    score: float = Field(ge=0.0, le=1.0)
    weight: float = 1.0
    uncertain: bool = False
    reason: str = ""
    critical: bool = False


TakeStatus = Literal["pass", "fail", "uncertain", "kept"]


class TakeResult(BaseModel):
    """A take checked against the panel it was matched to."""

    take_id: str
    panel: int | None
    match: float = Field(ge=0.0, le=1.0)
    status: TakeStatus
    fields: list[FieldScore]
    diff: list[str] = Field(default_factory=list, description="git-style diff lines")
    fix: str = Field(default="", description="deterministic rule text")
    fix_phrased: str = Field(default="", description="LLM-reworded fix (falls back to `fix`)")
    assign_confidence: float = Field(default=0.0, description="how sure the matcher is about `panel`")
    assign_method: str = ""
    kept: bool = False

    def field(self, f: FieldName) -> FieldScore | None:
        return next((s for s in self.fields if s.field == f), None)


def fmt_value(v) -> str | None:
    """Human/diff representation of any spec or measurement value."""
    if v is None:
        return None
    if isinstance(v, Enum):
        return v.value
    if isinstance(v, float):
        return f"{v:.1f}"
    if isinstance(v, tuple):
        return f"({v[0]},{v[1]})"
    return str(v)
