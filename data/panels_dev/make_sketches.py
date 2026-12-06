"""Generate synthetic storyboard sketches + truth.json for dev-testing the panel reader.

Run:  uv run python data/panels_dev/make_sketches.py
"""
import json
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).parent
PAGE_W, PAGE_H = 1200, 820
FX, FY, FW, FH = 100, 60, 1000, 562  # frame rectangle on the page (16:9)
INK = (30, 30, 30)
rng = np.random.default_rng(7)

# body landmarks in head-heights (head top = 0)
CUT = {"CU": 1.5, "MCU": 2.3, "MS": 3.4, "MLS": 5.5}
SUBJ_X = {"left_third": 0.30, "center": 0.5, "right_third": 0.70}  # off the grid lines so focal_cell is unambiguous


def jline(img, p, q, th=3):
    """Slightly wobbly hand-drawn line."""
    p, q = np.array(p, float), np.array(q, float)
    n = 6
    pts = [p + (q - p) * t + rng.normal(0, 1.2, 2) for t in np.linspace(0, 1, n)]
    pts = np.array(pts, np.int32).reshape(-1, 1, 2)
    cv2.polylines(img, [pts], False, INK, th, cv2.LINE_AA)


def draw_person(img, cx, top, H):
    """Simple outline figure; H = head height in px; (cx, top) = head top centre (frame coords)."""
    r = H / 2
    cv2.ellipse(img, (int(cx), int(top + r)), (int(r * 0.8), int(r)), 0, 0, 360, INK, 3, cv2.LINE_AA)
    # eyes / mouth so close-ups read as faces
    cv2.circle(img, (int(cx - r * 0.3), int(top + r * 0.85)), max(2, int(r * 0.07)), INK, -1)
    cv2.circle(img, (int(cx + r * 0.3), int(top + r * 0.85)), max(2, int(r * 0.07)), INK, -1)
    jline(img, (cx - r * 0.3, top + r * 1.45), (cx + r * 0.3, top + r * 1.45), 2)
    y = lambda k: top + k * H
    sw, hw = 1.0 * H, 0.65 * H  # half shoulder / hip width
    jline(img, (cx - 0.25 * H, y(1.0)), (cx - 0.25 * H, y(1.2)))  # neck
    jline(img, (cx + 0.25 * H, y(1.0)), (cx + 0.25 * H, y(1.2)))
    jline(img, (cx - sw, y(1.4)), (cx + sw, y(1.4)))  # shoulders
    jline(img, (cx - sw, y(1.4)), (cx - hw, y(3.6)))  # torso sides
    jline(img, (cx + sw, y(1.4)), (cx + hw, y(3.6)))
    jline(img, (cx - hw, y(3.0)), (cx + hw, y(3.0)), 2)  # belt
    jline(img, (cx - sw, y(1.4)), (cx - sw - 0.3 * H, y(4.2)))  # arms
    jline(img, (cx + sw, y(1.4)), (cx + sw + 0.3 * H, y(4.2)))
    jline(img, (cx - hw, y(3.6)), (cx - 0.45 * H, y(5.5)))  # thighs
    jline(img, (cx + hw, y(3.6)), (cx + 0.45 * H, y(5.5)))
    jline(img, (cx - 0.45 * H, y(5.5)), (cx - 0.4 * H, y(7.4)))  # shins
    jline(img, (cx + 0.45 * H, y(5.5)), (cx + 0.4 * H, y(7.4)))
    jline(img, (cx - 0.4 * H, y(7.4)), (cx - 0.9 * H, y(7.5)))  # feet
    jline(img, (cx + 0.4 * H, y(7.4)), (cx + 0.9 * H, y(7.5)))
    return (cx, top + r)  # face centre


def person_geometry(size, subject):
    m = 0.08 * FH
    cx = SUBJ_X[subject] * FW
    if size in CUT:
        H = (FH - m) / CUT[size]
        top = m
    elif size == "LS":
        H = (FH - 2 * m) / 7.5
        top = m
    elif size == "ELS":
        H = FH * 0.22 / 7.5
        top = FH * 0.55
    return cx, top, H


def arrows(img, move, face):
    fx, fy = face
    if move == "pan_right":
        jline(img, (FW * 0.15, FH * 0.1), (FW * 0.8, FH * 0.1))
        cv2.arrowedLine(img, (int(FW * 0.75), int(FH * 0.1)), (int(FW * 0.85), int(FH * 0.1)), INK, 3, cv2.LINE_AA, tipLength=0.8)
    elif move == "pan_left":
        jline(img, (FW * 0.85, FH * 0.1), (FW * 0.2, FH * 0.1))
        cv2.arrowedLine(img, (int(FW * 0.25), int(FH * 0.1)), (int(FW * 0.15), int(FH * 0.1)), INK, 3, cv2.LINE_AA, tipLength=0.8)
    elif move in ("tilt_up", "tilt_down"):
        y0, y1 = (FH * 0.85, FH * 0.15) if move == "tilt_up" else (FH * 0.15, FH * 0.85)
        x = FW * 0.08
        jline(img, (x, y0), (x, y1))
        d = -1 if move == "tilt_up" else 1
        cv2.arrowedLine(img, (int(x), int(y1 - d * 60)), (int(x), int(y1)), INK, 3, cv2.LINE_AA, tipLength=0.8)
    elif move in ("push_in", "pull_out"):
        corners = [(30, 30), (FW - 30, 30), (30, FH - 30), (FW - 30, FH - 30)]
        for c in corners:
            inner = (int(c[0] + (fx - c[0]) * 0.35), int(c[1] + (fy - c[1]) * 0.35))
            a, b = (c, inner) if move == "push_in" else (inner, c)
            cv2.arrowedLine(img, a, b, INK, 3, cv2.LINE_AA, tipLength=0.25)


PANELS = [
    dict(shot_size="LS", subject="center", move="static", duration_s=4.0, text="LS - static - 4s"),
    dict(shot_size="MS", subject="left_third", move="push_in", duration_s=5.0, text="MS - push in - 5s"),
    dict(shot_size="CU", subject="right_third", move=None, duration_s=None, text=""),
    dict(shot_size="ELS", subject="left_third", move="pan_right", duration_s=6.0, text="ELS  pan right  6s"),
    dict(shot_size="MCU", subject="center", move="pull_out", duration_s=3.0, text="pull out 3s"),
    dict(shot_size="MLS", subject="right_third", move="pan_left", duration_s=8.0, text="8s"),
]


# Held-out set (not used while writing the prompt): no notes at all, so shot size / subject / focal
# cell must come from the drawing and the move only from arrows. Panels 1-6 reuse the layouts above.
HELDOUT = [dict(p, text="", duration_s=None, move=p["move"] if p["move"] != "static" else None) for p in PANELS] + [
    dict(shot_size="MCU", subject="right_third", move="tilt_up", duration_s=None, text=""),
    dict(shot_size="MLS", subject="left_third", move="push_in", duration_s=None, text=""),
    dict(shot_size="MS", subject="center", move="tilt_down", duration_s=None, text=""),
    dict(shot_size="LS", subject="right_third", move=None, duration_s=None, text=""),
]


def main():
    render(PANELS, "panel", "truth.json")
    render(HELDOUT, "notext", "truth_notext.json")


def render(panels, prefix, truth_name):
    truth = []
    for i, p in enumerate(panels, 1):
        page = np.full((PAGE_H, PAGE_W, 3), 250, np.uint8)
        frame = np.full((FH, FW, 3), 250, np.uint8)
        cx, top, H = person_geometry(p["shot_size"], p["subject"])
        if p["shot_size"] == "ELS":  # horizon + a tree so it reads as a landscape
            jline(frame, (0, FH * 0.55 + 7.5 * H), (FW, FH * 0.55 + 7.5 * H), 2)
            tx = FW * 0.8
            jline(frame, (tx, FH * 0.8), (tx, FH * 0.45), 3)
            cv2.ellipse(frame, (int(tx), int(FH * 0.38)), (60, 80), 0, 0, 360, INK, 2, cv2.LINE_AA)
        face = draw_person(frame, cx, top, H)
        if p["move"]:
            arrows(frame, p["move"], face)
        page[FY:FY + FH, FX:FX + FW] = frame
        cv2.rectangle(page, (FX, FY), (FX + FW, FY + FH), INK, 4, cv2.LINE_AA)
        cv2.putText(page, str(i), (20, 50), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.4, INK, 2, cv2.LINE_AA)
        if p["text"]:
            cv2.putText(page, p["text"], (FX + 10, FY + FH + 90), cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 2.0, INK, 3, cv2.LINE_AA)
        name = f"{prefix}_{i:02d}.png"
        cv2.imwrite(str(OUT / name), page)
        cell = [min(2, int(3 * face[0] / FW)), min(2, int(3 * face[1] / FH))]
        truth.append(dict(file=name, panel=i, shot_size=p["shot_size"], subject=p["subject"],
                          focal_cell=cell, move=p["move"], duration_s=p["duration_s"], text=p["text"]))
    (OUT / truth_name).write_text(json.dumps(truth, indent=2))
    print(truth_name, len(truth), "panels")


if __name__ == "__main__":
    main()
