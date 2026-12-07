# Déjà View

*Seeing your storyboard again in every take.* An experimental AI script supervisor for solo
filmmakers (CS 6961, Fall 2026). Each storyboard panel is treated as a **spec**, each filmed
take as a **test**; mismatches come back as a git-style diff plus one plain-language fix,
while you are still on location.

```
@@ panel 2 · take 03_P2_no_push · match 0.75 · FAIL @@
  shot_size: MS ✓
  subject: right_third ✓
- move: push_in   [critical]
+ move: static   (0.00)
  duration_s: 4.0 ✓
  → Add the push-in.
```

## Quick start

```bash
brew install ffmpeg
ollama pull qwen2.5vl:7b && ollama pull qwen3:8b
uv sync                                   # Python 3.12 deps
uv run pytest -q                          # synthetic-clip test suite

uv run dejaview demo data/demo            # synthetic mini project with planted errors
uv run dejaview check data/demo/panels data/demo/takes --out data/demo/results.json

cd web && npm install && npm run build && cd ..
uv run dejaview serve                     # http://<mac-ip>:8000, open it on a phone on the same Wi-Fi
```

`dejaview check PANELS TAKES`: PANELS is a folder of sketch images (read by the VLM), optionally
with a `specs.json` of typed specs, or a `.json` file of specs. TAKES is a folder of videos.
Flags: `--no-llm` (rules only, no VLM tie-break or LLM rewording), `--no-clip`, `--tau`.

### Static demo (Vercel)

The models can't run on Vercel, so the hosted version is a read-only snapshot of a checked
project: browsing takes, diffs, the coverage board, the study switch (`?admin=1`) and the `.otio`
download all work, while importing, editing panels and the editing agent are disabled.

```bash
uv run python scripts/export_static_demo.py ui-test   # snapshot -> web/demo-public/demo/
cd web && VITE_DEMO=1 npm run build                    # -> web/dist-demo/
```

`vercel.json` runs that build; import the repo in Vercel and deploy with no other settings.
Re-run the export and commit `web/demo-public/` to update what the demo shows.

## How it works

| Step | Component | Model |
|---|---|---|
| Panel → spec | `panels/reader.py` | qwen2.5vl:7b via Ollama, JSON-schema output; spec always editable |
| Subject, shot size, position | `measure/subject.py` | YOLO11n-pose: lowest visible keypoint, cross-checked with head scale |
| Camera move | `measure/motion.py` | Farneback flow → RANSAC similarity fit → median filter → dead-zone classes |
| Focal point | `measure/saliency.py` | spectral-residual saliency → 3×3 cell |
| Quality | `measure/quality.py` | darkness / blur → *uncertain*, not *wrong* |
| Take → panel | `match/assign.py` | spec similarity + CLIP (ViT-B-32) + shooting order; VLM breaks near-ties; manual override |
| Score | `score/scorer.py` | Σ wᵢsᵢ, τ = 0.8, `move` critical when planned, per-field floor 0.5 |
| Fix | `feedback/rules.py` → `phrasing.py` | deterministic rule; qwen3:8b only rewords it (falls back if a direction word is lost) |
| Rough cut | `edit/otio_export.py` | best take per panel → `.otio` (File → Import → Timeline in Resolve) |
| Live Resolve | `edit/resolve_api.py` | optional; imports the same `.otio` through the scripting API |
| Editing agent | `agents/editing.py` | smolagents ToolCallingAgent (qwen3:8b) over coverage / pick / export tools |

Everything runs locally; footage never leaves the machine.

### Scoring rules

- **Shot size:** s = 1 − |ordinal difference| / 3 (ECU … ELS).
- **Position:** Gaussian falloff (σ = 0.12) from the target third.
- **Move:** 1 if the class matches, else 0. *Critical* when a move is planned.
- **Duration:** min(1, actual / planned). Only takes that are too short are penalised.
- **Focal cell:** 1 for the same cell, 0.5 for an adjacent one, otherwise 0.
- **Status:** `pass` if match ≥ τ, no critical field scores 0, and no field scores below the floor.
  `uncertain` if the take fails but would pass with full credit for the fields that couldn't be measured.
  `kept` if the user pressed "Keep it". The **floor** (0.5) is an addition to the proposal's rule: with equal weights,
  one badly missed field could still pass. Set `CheckOptions(floor=0)` for the original rule.

### Conventions

Camera moves are named from the camera's point of view. A pan left makes the content slide right.
`focal_cell` is `(col, row)` with `(0, 0)` at the top left.

## Pilot conditions

The web app's condition switch (`none` / `generic` / `dejaview`) controls what a participant
sees. `none` shows "Take saved"; `generic` shows a plan-agnostic composition tip; `dejaview`
shows the diff and the fix. Full results are always stored for evaluation. Add `?admin=1` to
the URL for the experimenter view and the pilot logging panel.

## Evaluation

See `eval/README.md`: Cohen's κ (RQ1), the rules / VLM / hybrid ablation (RQ3), timing,
and the pilot summary (RQ2). All results are preliminary: a 1–2 person pilot with about 20–30 labelled takes.

## Layout

```
src/dejaview/   spec · video · synth · measure/ · panels/ · match/ · score/ · feedback/ · edit/ · agents/ · store · pipeline · api/ · cli
web/            React + Vite single page
eval/           kappa · ablation · timing · pilot
tests/          pytest on synthetic clips (synth.py renders known pans/zooms/shot sizes)
data/           gitignored: projects, models, demo
```

## Limitations

Déjà View checks framing and timing within a shot. It does not judge continuity across
shots, acting, lighting or focus. Saliency is only a proxy for gaze. Shot-size thresholds were
calibrated on synthetic clips; real footage may need tuning. The κ study exists for exactly that.
