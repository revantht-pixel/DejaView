import json
import os

import cv2
import numpy as np
import pytest

from dejaview.panels import reader
from dejaview.panels.reader import PANEL_PROMPT, PANEL_SCHEMA, judge_take_frames, read_panel, read_panels
from dejaview.spec import Move, ShotSize, SpecSource, SubjectPos


@pytest.fixture
def img(tmp_path):
    p = tmp_path / "panel.png"
    cv2.imwrite(str(p), np.full((1500, 2000, 3), 255, np.uint8))
    return str(p)


def canned(data, calls=None):
    def fake(model, messages, fmt, timeout):
        if calls is not None:
            calls.append(dict(model=model, messages=messages, fmt=fmt, timeout=timeout))
        return json.dumps(data) if not isinstance(data, str) else data

    return fake


BASE = {
    "notes": "push in 5s",
    "frame_box": None,
    "head_box": None,
    "person_box": None,
    "arrows": "",
    "shot_size": "MS",
    "subject": "left_third",
    "focal_cell": [0, 1],
    "move": "push_in",
    "duration_s": 5,
}


def test_constants_exposed():
    assert PANEL_SCHEMA["type"] == "object"
    for f in ("shot_size", "subject", "focal_cell", "move", "duration_s", "notes"):
        assert f in PANEL_SCHEMA["properties"] and f in PANEL_SCHEMA["required"]
    assert "ECU" in PANEL_PROMPT and "left_third" in PANEL_PROMPT


def test_schema_mapping(monkeypatch, img):
    calls = []
    monkeypatch.setattr(reader, "_chat", canned(BASE, calls))
    s = read_panel(img, 3)
    assert s.panel == 3 and s.source == SpecSource.VLM and s.image_path == img
    assert s.shot_size == ShotSize.MS and s.subject == SubjectPos.LEFT_THIRD
    assert s.focal_cell == (0, 1) and s.move == Move.PUSH_IN and s.duration_s == 5.0
    assert s.notes == "push in 5s"
    # request: schema passed as format, image resized to long side <= 1024
    c = calls[0]
    assert c["fmt"] is PANEL_SCHEMA and c["model"] == "qwen2.5vl:7b"
    sent = cv2.imdecode(np.frombuffer(c["messages"][0]["images"][0], np.uint8), cv2.IMREAD_COLOR)
    assert max(sent.shape[:2]) == 1024


def test_nulls_stay_unspecified(monkeypatch, img):
    data = {k: None for k in BASE} | {"notes": "", "arrows": ""}
    monkeypatch.setattr(reader, "_chat", canned(data))
    s = read_panel(img, 1)
    assert (s.shot_size, s.subject, s.focal_cell, s.move, s.duration_s) == (None,) * 5
    assert s.notes == ""


def test_invalid_values_dropped(monkeypatch, img):
    bad = BASE | {"shot_size": "medium-ish", "subject": "top", "focal_cell": [3, 1], "move": "dolly_zoom",
                  "duration_s": -2}
    monkeypatch.setattr(reader, "_chat", canned(bad))
    s = read_panel(img, 2)
    assert (s.shot_size, s.subject, s.focal_cell, s.move, s.duration_s) == (None,) * 5
    assert s.notes == "push in 5s"  # the rest of the reading survives


def test_lenient_enum_spelling(monkeypatch, img):
    monkeypatch.setattr(reader, "_chat", canned(BASE | {"shot_size": "mcu", "move": "Pan Left", "focal_cell": [1.0, 2]}))
    s = read_panel(img, 1)
    assert s.shot_size == ShotSize.MCU and s.move == Move.PAN_LEFT and s.focal_cell == (1, 2)


def test_geometry_overrides_model_guess(monkeypatch, img):
    # frame 0..900 x 0..500; head centred at x=0.7, y=0.2 of the frame, head height 0.4 -> MCU
    data = BASE | {
        "notes": "",
        "frame_box": [0, 0, 900, 500],
        "head_box": [585, 0, 675, 200],
        "person_box": [450, 0, 810, 500],
        "shot_size": "LS",
        "subject": "center",
        "focal_cell": [1, 1],
    }
    monkeypatch.setattr(reader, "_chat", canned(data))
    s = read_panel(img, 1)
    assert s.subject == SubjectPos.RIGHT_THIRD and s.focal_cell == (2, 0) and s.shot_size == ShotSize.MCU


def test_geometry_full_body(monkeypatch, img):
    # feet inside the frame: tall figure -> LS, tiny figure -> ELS
    tall = BASE | {"notes": "", "frame_box": [0, 0, 900, 500], "head_box": [430, 40, 470, 95],
                   "person_box": [400, 40, 500, 450]}
    monkeypatch.setattr(reader, "_chat", canned(tall))
    assert read_panel(img, 1).shot_size == ShotSize.LS
    tiny = tall | {"head_box": [440, 300, 450, 312], "person_box": [435, 300, 455, 380]}
    monkeypatch.setattr(reader, "_chat", canned(tiny))
    assert read_panel(img, 1).shot_size == ShotSize.ELS


def test_written_size_wins(monkeypatch, img):
    data = BASE | {"notes": "CU - static", "frame_box": [0, 0, 900, 500], "head_box": [430, 40, 470, 95],
                   "person_box": [400, 40, 500, 450]}
    monkeypatch.setattr(reader, "_chat", canned(data))
    assert read_panel(img, 1).shot_size == ShotSize.CU
    assert reader.size_from_notes("ELS pan right 6s") == ShotSize.ELS
    assert reader.size_from_notes("hold for ms") is None


def test_bad_boxes_fall_back_to_model(monkeypatch, img):
    data = BASE | {"frame_box": [100, 100, 50, 50], "head_box": [1, 2, 3], "person_box": "x"}
    monkeypatch.setattr(reader, "_chat", canned(data))
    s = read_panel(img, 1)
    assert s.subject == SubjectPos.LEFT_THIRD and s.focal_cell == (0, 1)


@pytest.mark.parametrize("raw", ["not json", "[1, 2]", ""])
def test_bad_json_no_raise(monkeypatch, img, raw):
    monkeypatch.setattr(reader, "_chat", canned(raw))
    s = read_panel(img, 4)
    assert s.panel == 4 and s.source == SpecSource.VLM and s.image_path == img
    assert s.shot_size is None and s.notes.startswith("(panel reading failed:")


def test_ollama_down_no_raise(monkeypatch, img):
    def boom(*a, **k):
        raise ConnectionError("Failed to connect to Ollama")

    monkeypatch.setattr(reader.ollama, "Client", boom)
    s = read_panel(img, 2)
    assert s.notes.startswith("(panel reading failed:") and "connect" in s.notes
    assert s.shot_size is None and s.move is None


def test_missing_image_no_raise(tmp_path):
    s = read_panel(str(tmp_path / "nope.png"), 1)
    assert s.notes.startswith("(panel reading failed:")


def test_read_panels_numbering(monkeypatch, img):
    monkeypatch.setattr(reader, "_chat", canned(BASE))
    specs = read_panels([img, img, img], start=5)
    assert [s.panel for s in specs] == [5, 6, 7]


def test_judge_take_frames(monkeypatch, img):
    calls = []
    data = {"shot_size": "CU", "subject": "right_third", "focal_cell": [2, 0], "move": "bogus"}
    monkeypatch.setattr(reader, "_chat", canned(data, calls))
    out = judge_take_frames([img, img, img, img])
    assert out == {"shot_size": ShotSize.CU, "subject": SubjectPos.RIGHT_THIRD, "focal_cell": (2, 0), "move": None}
    assert len(calls[0]["messages"][0]["images"]) == 3
    assert "duration_s" not in calls[0]["fmt"]["properties"]


def test_judge_take_frames_failure(monkeypatch, img):
    monkeypatch.setattr(reader, "_chat", canned("garbage"))
    assert judge_take_frames([img]) == {}
    assert judge_take_frames([]) == {}


@pytest.mark.skipif(os.environ.get("DEJAVIEW_OLLAMA_TESTS") != "1", reason="set DEJAVIEW_OLLAMA_TESTS=1 to call Ollama")
def test_real_vlm_on_dev_panel():
    from pathlib import Path

    p = Path(__file__).resolve().parents[1] / "data" / "panels_dev" / "panel_02.png"
    if not p.exists():
        pytest.skip("run data/panels_dev/make_sketches.py first")
    s = read_panel(str(p), 2)
    assert not s.notes.startswith("(panel reading failed")
    assert s.move == Move.PUSH_IN and s.duration_s == 5.0
