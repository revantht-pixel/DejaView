"""Day-1 gate: shot size, position, move class and duration on synthetic clips."""

import pytest

from dejaview.measure import measure_take
from dejaview.measure.duration import duration_score
from dejaview.measure.motion import classify
from dejaview.spec import Move, ShotSize, SubjectPos
from dejaview.synth import ClipSpec


@pytest.mark.parametrize("size", list(ShotSize), ids=lambda s: s.value)
def test_shot_size(clip_factory, size):
    p = clip_factory(f"size_{size.value}", ClipSpec(shot_size=size, duration_s=2))
    m = measure_take(p)
    assert m.shot_size == size


@pytest.mark.parametrize("x,expected", [(1 / 3, SubjectPos.LEFT_THIRD), (0.5, SubjectPos.CENTER),
                                        (2 / 3, SubjectPos.RIGHT_THIRD)])
@pytest.mark.parametrize("size", [ShotSize.MS, ShotSize.LS], ids=lambda s: s.value)
def test_position(clip_factory, x, expected, size):
    p = clip_factory(f"pos_{size.value}_{x:.2f}", ClipSpec(shot_size=size, subject_x=x, duration_s=2))
    m = measure_take(p)
    assert m.subject == expected
    assert m.subject_x == pytest.approx(x, abs=0.06)


@pytest.mark.parametrize("move", list(Move), ids=lambda m: m.value)
def test_move(clip_factory, move):
    p = clip_factory(f"move_{move.value}", ClipSpec(shot_size=ShotSize.LS, move=move, move_amount=0.3, duration_s=4))
    m = measure_take(p)
    assert m.move == move
    assert "move" not in {k.value for k in m.uncertain}


@pytest.mark.parametrize("move", [Move.STATIC, Move.PAN_RIGHT, Move.PUSH_IN], ids=lambda m: m.value)
def test_move_with_handheld_shake(clip_factory, move):
    p = clip_factory(f"shake_{move.value}", ClipSpec(shot_size=ShotSize.MS, move=move, shake=3, duration_s=4, seed=3))
    assert measure_take(p).move == move


def test_small_drift_is_static(clip_factory):
    p = clip_factory("drift", ClipSpec(shot_size=ShotSize.MS, move=Move.PAN_RIGHT, move_amount=0.04, duration_s=4))
    assert measure_take(p).move == Move.STATIC


def test_moves_amounts(clip_factory):
    p = clip_factory("push_amt", ClipSpec(shot_size=None, move=Move.PUSH_IN, move_amount=0.4, duration_s=3))
    assert measure_take(p).move_stats.scale == pytest.approx(1.4, rel=0.05)


def test_classify_dead_zone():
    assert classify(0.05, 0.0, 1.0)[0] == Move.STATIC
    assert classify(0.3, 0.0, 1.0)[0] == Move.PAN_LEFT
    assert classify(0.0, -0.3, 1.0)[0] == Move.TILT_DOWN
    assert classify(0.0, 0.0, 0.8)[0] == Move.PULL_OUT
    assert classify(0.12, 0.0, 1.0)[2] is True  # borderline => ambiguous


@pytest.mark.parametrize("dur", [1.5, 3.0, 5.0])
def test_duration(clip_factory, dur):
    p = clip_factory(f"dur_{dur}", ClipSpec(shot_size=ShotSize.MS, duration_s=dur))
    assert measure_take(p).duration_s == pytest.approx(dur, abs=0.1)


def test_duration_score():
    assert duration_score(3.1, 5.0) == pytest.approx(0.62)
    assert duration_score(7.0, 5.0) == 1.0
    assert duration_score(3.0, None) == 1.0


def test_no_person_is_uncertain(clip_factory):
    p = clip_factory("empty", ClipSpec(shot_size=None, duration_s=2))
    m = measure_take(p)
    assert m.shot_size is None and m.subject is None
    assert {"shot_size", "subject"} <= {k.value for k in m.uncertain}


def test_dark_footage_is_uncertain(tmp_path):
    import cv2
    import numpy as np

    from dejaview.synth import render_frames
    out = tmp_path / "dark.mp4"
    vw = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
    for f in render_frames(ClipSpec(shot_size=ShotSize.MS, duration_s=2)):
        vw.write((f.astype(np.float32) * 0.12).astype(np.uint8))
    vw.release()
    m = measure_take(out)
    assert "subject" in {k.value for k in m.uncertain}
