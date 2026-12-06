# Evaluation scripts

Everything runs from the repo root with `uv run python eval/<script>.py`. Outputs (Markdown + JSON)
go to `eval/out/`; each script also prints its Markdown table to stdout. Random choices use fixed
seeds (bootstrap CIs: seed 0; synthetic clips: fixed seeds and fixed file mtimes), so re-runs give
the same numbers apart from timing.

All results from the pilot are **preliminary** (1–2 participants, ~20–30 labelled takes); RQ2 is
descriptive only. See `docs/IMPLEMENTATION_PLAN.md` §6.

| script | question | input |
|---|---|---|
| `make_label_sheet.py` | – | project → blank label CSV per labeler |
| `kappa.py` | RQ1: labeler A vs B, system vs consensus (Cohen's κ per field) | 2 label CSVs + project |
| `ablation.py` | RQ3: rules-only vs VLM-only vs hybrid; panel-reading accuracy | consensus labels + project (or `--synthetic`) |
| `timing.py` | practicality: seconds per take (< 30 s target) | folder of takes (or `--synthetic`) |
| `pilot.py` | RQ2 pilot: per-condition descriptives + effect sizes | pilot project slugs |

## Saturday run order

0. Sanity checks (no data needed, ~2 min):

   ```sh
   uv run python eval/kappa.py --selftest
   uv run python eval/ablation.py --synthetic --skip-vlm
   uv run python eval/pilot.py --selftest
   ```

1. **Label sheets** (Friday night, after the pilot). One per labeler; send each person their CSV,
   `labels_<slug>_panels.md` and `eval/LABELING.md`. They label blind and independently.

   ```sh
   uv run python eval/make_label_sheet.py --project SLUG --labeler A
   uv run python eval/make_label_sheet.py --project SLUG --labeler B
   ```

   If the pilot used several projects, make sheets per project (or concatenate the CSVs; take ids
   must be unique).

2. **RQ1 κ** (writes `eval/out/kappa.md/.json` and `eval/out/consensus.csv`):

   ```sh
   uv run python eval/kappa.py --labels eval/out/labels_SLUG_A.csv eval/out/labels_SLUG_B.csv --project SLUG
   ```

   By default the project's stored measurements are re-checked automatically (no manual overrides,
   no "keep it"), so the verdicts are the system's own. `--stored` uses the stored results instead.
   `--results results.json` works for `dejaview check --out` output.

3. **RQ3 ablation** (VLM arm ≈ 5–15 s per take; cap with `--max-takes` if short on time):

   ```sh
   uv run python eval/ablation.py --project SLUG --labels eval/out/consensus.csv
   # panel-reading accuracy, if the pilot panels were also typed by hand:
   uv run python eval/ablation.py --project SLUG --labels eval/out/consensus.csv --typed typed_specs.json
   # or panel reading alone on a sketch folder with a truth file:
   uv run python eval/ablation.py --panels-only --panels-dir data/panels_dev --typed data/panels_dev/truth.json
   ```

   `--typed` takes a JSON list of specs (`panel`, `shot_size`, `subject`, `focal_cell`, `move`,
   `duration_s`; optional `file` = image name inside `--panels-dir`). Passing both label CSVs
   instead of `consensus.csv` builds the consensus on the fly.

4. **Timing** on the M5 (close other heavy apps; Ollama running as in the pilot):

   ```sh
   uv run python eval/timing.py --folder data/projects/SLUG/takes --panels data/projects/SLUG/panels --repeat 2
   uv run python eval/timing.py --synthetic          # 5 × 5 s 1080p clips, comparable across machines
   ```

   Folder imports referenced in place are not under `takes/`; point `--folder` at the original folder.
   `--no-llm` shows the cost without the Ollama steps.

5. **RQ2 pilot**:

   ```sh
   uv run python eval/pilot.py --projects SLUG1 SLUG2
   ```

   Conditions come from each take's stored condition; scene times from `scene_start`/`scene_end`
   events (falls back to the span of take imports, flagged as approximate); ratings from `rating`
   events (`q1..q3`).

## What each number means

* **κ per field**: Cohen's κ on the categorical value. Shot size also gets a quadratic-weighted κ
  (ordinal ECU…ELS). κ is "n/a" when undefined (both sides used one category). 95% CIs are
  percentile bootstraps over takes; with ~25 takes they are wide.
* **System values**: field values come from the measurement (what the take *is*), `panel` from the
  matcher, `duration_ok` = actual ≥ 0.9 × planned, `verdict` from the status (pass/kept → pass).
  The system's *uncertain* status is reported three ways (own class / → fail / excluded).
* **Ablation arms**: see the docstring of `ablation.py`. `floor=0` rows re-score the same
  assignments with the proposal's original pass rule (no per-field floor).
* **Seconds per take**: measurement (warm) + batch check / n. One-time model loading is reported
  separately.

## Files

* `LABELING.md` – one-page guide for labelers. `labels_template.csv` – the empty sheet layout.
* `_common.py` – shared helpers (κ, effect sizes, label parsing). `out/` – generated, safe to delete.
* `--synthetic` modes write their clips to `eval/out/synth/` and `eval/out/timing_synth/`.
