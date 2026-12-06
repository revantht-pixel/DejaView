import pytest
from pydantic import ValidationError

from dejaview.spec import Move, ShotSize, ShotSpec, SubjectPos, fmt_value


def test_roundtrip():
    s = ShotSpec(panel=4, shot_size="MS", subject="left_third", focal_cell=[0, 1], move="push_in", duration_s=5)
    assert ShotSpec.model_validate_json(s.model_dump_json()) == s
    assert s.focal_cell == (0, 1)


def test_invalid_cell():
    with pytest.raises(ValidationError):
        ShotSpec(panel=1, focal_cell=(3, 0))


def test_ordinals_and_positions():
    assert [s.ordinal for s in ShotSize] == list(range(7))
    assert SubjectPos.from_x(0.30) == SubjectPos.LEFT_THIRD
    assert SubjectPos.from_x(0.52) == SubjectPos.CENTER
    assert SubjectPos.from_x(0.71) == SubjectPos.RIGHT_THIRD
    assert fmt_value(Move.PUSH_IN) == "push_in" and fmt_value((0, 2)) == "(0,2)"
