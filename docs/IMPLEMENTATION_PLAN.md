# Déjà View: Implementation Plan

**Deadline:** Sat Dec 6, 2026 (working system + evaluation results)
**Plan written:** Wed Dec 3, 2026
**Strategy:** keep the chosen stack, trim depth. Core first; anything marked *maybe* happens only if the day's gate is met early.

---

## 1. Decisions

| Area | Decision |
|---|---|
| Scope | Core (spec, checker, feedback) + UI + rough cut. Evaluation: RQ1 κ, RQ3 ablation, timing, small RQ2 pilot |
| UI | FastAPI backend + React (Vite) single-page app |
| On-set use | Models run on the Mac; app served on the LAN so a phone can review results; takes batch-imported after each scene |
| Resolve | Always export an OTIO timeline (works in free Resolve). Live Resolve API: **1-hour timebox**, only if external scripting works |
| Panel reading | `qwen2.5vl:7b` via Ollama, JSON-schema output; the spec is always editable / typeable |
| Subject + size | YOLO11n-pose only (box + 17 keypoints) |
| Camera move | OpenCV Farneback flow + affine fit. ~~RAFT for eval~~ cut for deadline |
| Composition | OpenCV spectral-residual saliency. DeepGaze IIE is *maybe* |
| Matching | CLIP similarity + spec distance + shooting order; VLM breaks near-ties; manual override |
| Feedback | Deterministic rules decide the fix; `qwen3:8b` only rewords it |
| Agents | Pipeline is plain, tested Python; a smolagents **editing agent** wraps it as tools. ~~On-set chat agent~~ cut |
| User study | Pilot, 1–2 people, three conditions (none / generic tips / Déjà View) |
| Test data | Synthetic clips (unit tests) + pilot footage (RQ1 labels). ~~CineScale/MovieShots validation~~ cut |
| Rigor | Research-grade: Pydantic types, unit tests on synthetic clips, reproducible eval scripts, README. No CI/Docker |

## 2. Scope at a glance

- **In:** spec schema · take measurement (subject, size, position, move, duration, focal point) · uncertainty flags · panel VLM · matching · scoring + diff · rule-based fixes with LLM rewording · FastAPI + React page with coverage board · OTIO rough cut · smolagents editing agent · condition switch for the pilot · κ / ablation / timing scripts
- **Maybe (only if ahead):** DeepGaze IIE · live Resolve API timeline build · zoom-vs-push-in parallax check
- **Cut (future work):** RAFT · on-set chat agent · CineScale/MovieShots validation · learned weights · AR guides · full 6–8 person study

**Cut order if behind schedule:** live Resolve API → DeepGaze → smolagents wrapper (keep the deterministic OTIO export) → VLM-only ablation arm → React polish.

## 3. Architecture

```
dejaview/                 # Python package (uv, Python 3.12)
  spec.py                 # ShotSpec, TakeMeasurement, FieldScore, enums
  video.py                # ffprobe metadata, frame sampling (2 fps, 640 px wide)
  panels/reader.py        # qwen2.5vl → ShotSpec (Ollama `format=` JSON schema)
  measure/
    subject.py            # YOLO11n-pose → primary subject, shot size, position
    motion.py             # Farneback flow → affine (tx, ty, scale) → move class
    saliency.py           # OpenCV spectral residual → focal 3×3 cell
    duration.py
    quality.py            # blur / darkness / low-confidence → "uncertain"
  match/assign.py         # CLIP + spec distance + order prior, VLM tiebreak
  score/scorer.py         # per-field s_i, Σ w_i s_i, τ, critical fields
  score/diff.py           # git-style diff rendering
  feedback/rules.py       # diff → physical instruction (deterministic)
  feedback/phrasing.py    # qwen3:8b rewording, falls back to rule text
  edit/otio_export.py     # best passing take per panel → .otio
  edit/resolve_api.py     # optional live build (timeboxed)
  agents/editing.py       # smolagents agent over the edit + coverage tools
  store.py                # SQLite + project folder
  api/                    # FastAPI routes; serves built React app
  cli.py                  # `dejaview check <panels> <takes>`
web/                      # React + Vite single page
eval/                     # kappa.py, ablation.py, timing.py, labels template
tests/                    # synthetic-clip generator + measurement tests
data/                     # gitignored: projects, footage, models
```

### Shot spec

```json
{
  "panel": 4,
  "shot_size": "MS",          // ECU, CU, MCU, MS, MLS, LS, ELS (ordinal)
  "subject": "left_third",    // left_third, center, right_third
  "focal_cell": [0, 1],       // 3×3 grid (col, row)
  "move": "push_in",          // static, pan_left, pan_right, tilt_up, tilt_down, push_in, pull_out
  "duration_s": 5.0,
  "notes": "push in · 5s",
  "source": "vlm"             // vlm | typed | edited
}
```

### Measurement rules (initial)

- **Shot size:** from the lowest visible keypoint (ankles → LS, knees → MLS, hips → MS, chest → MCU, shoulders only → CU, face only → ECU), cross-checked against head height / frame height. Score = 1 − |ordinal difference| / 3, floored at 0.
- **Position:** median head/torso x across sampled frames, normalised to 0–1. Score = Gaussian falloff from the target third (σ ≈ 0.12).
- **Move:** fit an affine model to the flow of each frame pair; median-filter over time to remove jitter; classify from cumulative translation and scale, with dead-zone thresholds. A planned move that wasn't done scores 0.
- **Duration:** score = min(1, actual / planned). Only takes that are too short are penalised.
- **Focal point:** saliency peak → 3×3 cell. Score 1 for the same cell, 0.5 for an adjacent one, otherwise 0.
- **Match** = Σ wᵢsᵢ with equal weights to start, τ = 0.8. A take fails if `move` is critical and scores 0. If any field is uncertain, the take is reported as **uncertain**, not failed.

### Feedback direction rules (examples)

| Diff | Rule output |
|---|---|
| subject planned `left_third`, got `center` | "Step / pan right so the subject sits on the left third" |
| size planned `MS`, got `LS` | "Move closer (or push in) to frame from the waist up" |
| move planned `push_in`, got `static` | "Add the push-in" |
| duration 5.0 → 3.1 | "Hold about 2 s longer" |

The two lowest-scoring fields are combined into one instruction, which `qwen3:8b` rewords into a single sentence. If the rewording drops a direction word (left/right/closer/longer), the rule text is used instead.

## 4. Day-by-day schedule

### Wed Dec 3 (tonight): foundations + measurement core
1. Setup: `brew install ffmpeg`, `ollama pull qwen2.5vl:7b`, `uv init` (Python 3.12). Dependencies: fastapi, uvicorn, pydantic, opencv-contrib-python, ultralytics, torch, open_clip_torch, ollama, smolagents[litellm], opentimelineio, scikit-learn, pytest.
2. `spec.py` schema and `video.py` frame sampling.
3. Synthetic-clip generator: still image + known crop/pan/zoom/hold → mp4 + ground truth.
4. `measure/subject.py`, `measure/motion.py`, `measure/duration.py`.

**Gate:** pytest passes on synthetic clips for shot size, position, move class, and duration.

### Thu Dec 4: reading, matching, scoring, feedback, API
1. `panels/reader.py`, with prompts tested on 5–6 quick sketches.
2. `measure/saliency.py`, `measure/quality.py`.
3. `match/assign.py`, `score/`, `feedback/`.
4. `cli.py` end to end: folder of panels + folder of takes → JSON + printed diffs.
5. `store.py` and FastAPI routes (projects, panels, specs, takes, results, export).

**Gate:** the CLI runs on a mini project (3 panels, ~6 takes); seconds per take is logged; target < 30 s.
*Maybe:* DeepGaze IIE behind a flag.

### Fri Dec 5: UI, rough cut, agent, pilot
1. React page:
   - panel list with sketch + spec editor
   - "import folder"
   - take cards (keyframe with thirds overlay, diff, fix, **Keep it**)
   - coverage board
   - **condition switch** (none / generic tips / Déjà View) for the pilot
2. Served on `0.0.0.0` so a phone can open it.
3. `edit/otio_export.py`; import the `.otio` into Resolve 21 by hand to verify.
4. `agents/editing.py`: a smolagents agent with tools `get_coverage`, `pick_best_take`, `export_timeline`.
5. *Timebox 1 h:* `edit/resolve_api.py` live timeline build.
6. **Afternoon/evening pilot:** 1–2 participants; 3 short scenes of about 3 panels each, one per condition, in counterbalanced order. Record reshoots, time, fields matched, and a 3-question usefulness rating.
7. Two people label each pilot take field by field (`eval/labels_template.csv`).

**Gate:** a pilot dataset of about 20–30 labelled takes, and a rough cut that opens in Resolve.

### Sat Dec 6: evaluation + demo
1. `eval/kappa.py`: Cohen's κ per field, between the two labelers and between the system and the labelers' consensus.
2. `eval/ablation.py` on the same takes:
   - **rules only:** CV measurement + order/spec matching, no VLM
   - **VLM only:** qwen2.5vl judges the take fields from keyframes and does the matching
   - **hybrid:** the full pipeline

   Panel-reading accuracy (VLM vs typed spec) is reported separately.
3. `eval/timing.py`: seconds per take on the M5.
4. Pilot summary: per-condition descriptive statistics and effect sizes, labelled as a pilot.
5. Demo: a scripted walkthrough plus a recorded backup video. README.

## 5. Risks for this timeline

| Risk | Fallback |
|---|---|
| Too few pilot participants or second labeler | Self-shot takes with planted errors, labelled by you plus one friend; report as a pilot |
| VLM misreads sketches | Typed specs; report per-field VLM accuracy as an RQ1 result |
| CLIP sketch↔photo matching weak | Spec distance + order prior carry the weight; manual override in the UI |
| > 30 s per take | Lower sampling to 1 fps, 480 px; batch-check per scene |
| Shaky footage misclassified | Coarse move classes + "uncertain" flag |
| Resolve external scripting unavailable (free edition) | OTIO import (already the default path) |
| React takes longer than planned | Single page, no routing, plain CSS; cut polish first |

## 6. What the pilot can and can't claim

With 1–2 participants and about 20–30 labelled takes, RQ1 and RQ3 results are **preliminary** and RQ2 is **qualitative**. The report should say so plainly. The proposal already treats a "no" as a finding.
