import numpy as np

from dejaview.match.assign import assign_takes, order_prior
from dejaview.spec import Move, ShotSize, ShotSpec, SubjectPos, TakeMeasurement


def m(tid, t, **kw):
    base = dict(take_id=tid, path=f"{tid}.mp4", duration_s=4, fps=30, width=640, height=360, created_at=t)
    base.update(kw)
    return TakeMeasurement(**base)


SPECS = [ShotSpec(panel=1, shot_size="LS", move="static", subject="left_third"),
         ShotSpec(panel=2, shot_size="MS", move="push_in", subject="right_third"),
         ShotSpec(panel=3, shot_size="CU", move="static", subject="center")]


def test_spec_distance_assigns_out_of_order_takes():
    takes = [m("a", 1, shot_size=ShotSize.CU, move=Move.STATIC, subject_x=0.5, subject=SubjectPos.CENTER),
             m("b", 2, shot_size=ShotSize.LS, move=Move.STATIC, subject_x=0.33, subject=SubjectPos.LEFT_THIRD),
             m("c", 3, shot_size=ShotSize.MS, move=Move.PUSH_IN, subject_x=0.66, subject=SubjectPos.RIGHT_THIRD)]
    got = {a.take_id: a.panel for a in assign_takes(SPECS, takes)}
    assert got == {"a": 3, "b": 1, "c": 2}


def test_order_prior_breaks_ambiguity():
    takes = [m(f"t{i}", i, shot_size=None, move=Move.STATIC) for i in range(3)]
    specs = [ShotSpec(panel=i, move="static") for i in (1, 2, 3)]
    assert [a.panel for a in assign_takes(specs, takes)] == [1, 2, 3]


def test_override_and_tiebreak():
    takes = [m("x", 1, move=Move.STATIC), m("y", 2, move=Move.STATIC)]
    specs = [ShotSpec(panel=1, move="static"), ShotSpec(panel=2, move="static")]
    out = assign_takes(specs, takes, overrides={"x": 2}, use_order=False, tiebreak=lambda t, c: c[1].panel)
    assert out[0].panel == 2 and out[0].method == "manual"
    assert out[1].method == "vlm"


def test_clip_contributes():
    takes = [m("a", 1, move=Move.STATIC), m("b", 2, move=Move.STATIC)]
    specs = [ShotSpec(panel=1, move="static"), ShotSpec(panel=2, move="static")]
    clip = np.array([[0.20, 0.30], [0.30, 0.20]])  # a looks like panel 2, b like panel 1
    out = assign_takes(specs, takes, clip_sim=clip, use_order=False)
    assert [a.panel for a in out] == [2, 1]


def test_order_prior_shape():
    O = order_prior(4, 2)
    assert O.shape == (4, 2) and O[0, 0] == 1.0 and O[-1, -1] == 1.0
