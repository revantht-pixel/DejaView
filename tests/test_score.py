import pytest

from dejaview.feedback.rules import fix_for, generic_tip, rule_for
from dejaview.score.scorer import field_scores, position_score, score_take, size_score, weighted
from dejaview.spec import FieldName, Move, ShotSize, ShotSpec, SubjectPos, TakeMeasurement


def meas(**kw) -> TakeMeasurement:
    base = dict(take_id="t", path="t.mp4", duration_s=5.0, fps=30, width=1920, height=1080,
                shot_size=ShotSize.MS, subject_x=1 / 3, subject=SubjectPos.LEFT_THIRD,
                focal_cell=(0, 1), move=Move.PUSH_IN)
    base.update(kw)
    return TakeMeasurement(**base)


SPEC = ShotSpec(panel=4, shot_size="MS", subject="left_third", focal_cell=(0, 1), move="push_in", duration_s=5)


def test_perfect_take_passes():
    r = score_take(SPEC, meas())
    assert r.status == "pass" and r.match == pytest.approx(1.0)
    assert r.fix == ""


def test_field_formulas():
    assert size_score(ShotSize.MS, ShotSize.LS) == pytest.approx(1 - 2 / 3)
    assert size_score(ShotSize.ECU, ShotSize.ELS) == 0.0
    assert position_score(SubjectPos.LEFT_THIRD, 1 / 3) == pytest.approx(1.0)
    assert position_score(SubjectPos.LEFT_THIRD, 0.5) < 0.5


def test_proposal_worked_example():
    # proposal: size 0.5, position 0.85, duration 0.62, move 0, composition 0.9 -> 0.57, flagged
    from dejaview.spec import FieldScore
    fs = [FieldScore(field=f, planned="a", measured="b", score=s) for f, s in
          zip(FieldName, [0.5, 0.85, 0.9, 0.0, 0.62])]
    assert weighted(fs) == pytest.approx(0.574, abs=1e-3)


def test_missing_planned_move_is_critical_fail():
    r = score_take(SPEC, meas(move=Move.STATIC))
    assert r.status == "fail"
    assert r.field(FieldName.MOVE).critical
    assert "Add the push-in" in r.fix


def test_floor_and_proposal_rule():
    m = meas(subject_x=0.5, subject=SubjectPos.CENTER)
    assert score_take(SPEC, m).status == "fail"  # subject far off -> below floor
    assert score_take(SPEC, m, floor=0.0).status == "pass"  # proposal's original rule


def test_uncertain_instead_of_fail():
    m = meas(subject_x=0.6, subject=SubjectPos.CENTER, uncertain={FieldName.SUBJECT: "too dark"})
    r = score_take(SPEC, m)
    assert r.status == "uncertain"
    assert any(line.startswith("?") for line in r.diff)


def test_certain_failure_beats_uncertainty():
    m = meas(move=Move.STATIC, uncertain={FieldName.FOCAL_CELL: "no single dominant focal point"}, focal_cell=(2, 2))
    assert score_take(SPEC, m).status == "fail"


def test_kept():
    assert score_take(SPEC, meas(move=Move.STATIC), kept=True).status == "kept"


def test_unspecified_fields_not_scored():
    spec = ShotSpec(panel=1, move="static")
    r = score_take(spec, meas(move=Move.STATIC))
    assert [s.field for s in r.fields] == [FieldName.MOVE] and r.status == "pass"


@pytest.mark.parametrize("planned,got_x,word", [("left_third", 0.5, "right"), ("right_third", 0.5, "left"),
                                                 ("center", 0.2, "left")])
def test_position_direction(planned, got_x, word):
    spec = ShotSpec(panel=1, subject=planned)
    txt = rule_for(FieldName.SUBJECT, spec, meas(subject_x=got_x))
    assert f"pan {word}" in txt


def test_rules_from_plan_table():
    spec = ShotSpec(panel=1, shot_size="MS", move="push_in", duration_s=5.0, subject="left_third")
    assert rule_for(FieldName.SHOT_SIZE, spec, meas(shot_size=ShotSize.LS)).startswith("Move closer")
    assert rule_for(FieldName.SHOT_SIZE, spec, meas(shot_size=ShotSize.CU)).startswith("Step back")
    assert rule_for(FieldName.MOVE, spec, meas(move=Move.STATIC)) == "Add the push-in"
    assert rule_for(FieldName.DURATION, spec, meas(duration_s=3.1)) == "Hold about 2 s longer"
    still = ShotSpec(panel=1, move="static")
    assert "still" in rule_for(FieldName.MOVE, still, meas(move=Move.PAN_LEFT))


def test_two_lowest_fields_combined():
    m = meas(move=Move.STATIC, subject_x=0.55, duration_s=4.8)
    r = score_take(SPEC, m)
    assert r.fix.startswith("Add the push-in, and step / pan right")


def test_generic_tip_is_deterministic():
    assert generic_tip("C0012") == generic_tip("C0012")
