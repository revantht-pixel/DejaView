"""VLM tie-break: show the take keyframe and two candidate panels, ask which one it is."""

from __future__ import annotations

import base64
import os
from pathlib import Path

from ..spec import ShotSpec, TakeMeasurement

MODEL = os.environ.get("DEJAVIEW_VLM", "qwen2.5vl:7b")
PROMPT = (
    "The first image is a frame from a video take. Images 2 and 3 are storyboard panels, "
    "labelled A and B. Which panel was this take trying to film? Consider framing, shot size, "
    "subject position and setting. Answer with exactly one letter: A or B."
)


def _b64(p: str) -> str:
    return base64.b64encode(Path(p).read_bytes()).decode()


def vlm_tiebreak(take: TakeMeasurement, cands: list[ShotSpec]) -> int | None:
    if os.environ.get("DEJAVIEW_NO_LLM") == "1" or not take.keyframe_path:
        return None
    if len(cands) != 2 or any(not c.image_path for c in cands):
        return None
    try:
        import ollama

        r = ollama.chat(model=MODEL, options={"temperature": 0},
                        messages=[{"role": "user", "content": PROMPT,
                                   "images": [_b64(take.keyframe_path), _b64(cands[0].image_path),
                                              _b64(cands[1].image_path)]}])
        ans = r["message"]["content"].strip().upper()
    except Exception:
        return None
    if ans.startswith("A"):
        return cands[0].panel
    if ans.startswith("B"):
        return cands[1].panel
    return None
