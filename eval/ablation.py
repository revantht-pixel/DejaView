"""RQ3 ablation: rules-only vs VLM-only vs hybrid, on the same takes.

    uv run python eval/ablation.py --synthetic --skip-vlm          # self-contained check, ~1 min
    uv run python eval/ablation.py --synthetic --max-takes 12      # with the VLM arm (Ollama)
    uv run python eval/ablation.py --project SLUG --labels eval/out/consensus.csv
    uv run python eval/ablation.py --project SLUG --labels a.csv b.csv --typed typed_specs.json
    uv run python eval/ablation.py --panels-only --panels-dir data/panels_dev --typed data/panels_dev/truth.json

Arms
----
* **rules**  – CV measurement + spec/order matching; ``CheckOptions(use_clip=False, vlm_tiebreak=False,
  phrase=False)``. No VLM / LLM anywhere.
* **vlm**    – 3 keyframes per take (20/50/80 %) → ``judge_take_frames`` (qwen2.5vl) gives shot size,
  subject, focal cell and move; duration from file metadata; matching by spec similarity only
  (``assign_takes(clip_sim=None, use_order=False)``); then ``score_take``. Fields the VLM leaves
  null are marked uncertain (like the CV side does when it cannot measure).
* **hybrid** – the full pipeline, ``CheckOptions()`` defaults (CLIP + order prior + VLM tie-break).
  Manual overrides and "keep it" marks are never used here.

Metrics per arm, against the labels: per-field accuracy and Cohen's κ (field values describe the
*take*), panel-assignment accuracy, verdict accuracy / κ (system 'uncertain' → fail, and with
uncertain takes excluded), share of takes the system called uncertain, and seconds per take
(measurement + matching/scoring; one-time model loading is warmed up first and reported separately).
``floor=0`` rows re-score the same assignments with the proposal's original pass rule (no per-field floor).

Panel reading (VLM spec vs typed spec, per-field accuracy) is reported separately with ``--typed``.

``--synthetic`` renders a labelled synthetic set (3 panels × 8 takes with planted errors) into
eval/out/synth/; ground truth comes from the generator, so this validates the script end to end. It is
**not** an evaluation result: synthetic clips are far easier than real footage.

Outputs: eval/out/ablation[_synthetic].md / .json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from _common import (NONE, OUT_DIR, SEED, SIZES, agreement, fmt, fmt_kappa, md_table, ollama_up,  # noqa: E402
                     pairs_for, read_labels, consensus, system_values, write_labels, write_outputs)

FIELD_COLS = ["shot_size", "subject", "focal_cell", "move", "duration_ok"]
KEYFRAME_POS = (0.2, 0.5, 0.8)


@dataclass
class Dataset:
    name: str
    specs: list  # list[ShotSpec]
    paths: dict  # take_id -> Path (in shooting order)
    labels: dict  # take_id -> {field: value}
    stored: dict | None  # take_id -> TakeMeasurement (project mode)
    work_dir: Path


# --------------------------------------------------------------------------- synthetic data

def synthetic_dataset(out: Path, regen: bool = False) -> Dataset:
    """3 panels × 8 takes with planted errors. Truth labels come from the generator."""
    from dejaview.spec import Move, ShotSize, ShotSpec, SpecSource
    from dejaview.synth import ClipSpec, make_clip, make_still

    S, M = ShotSize, Move
    panels = {
        1: (ShotSpec(panel=1, shot_size=S.LS, subject="left_third", move=M.STATIC, duration_s=3.0,
                     notes="wide · hold 3s", source=SpecSource.TYPED),
            ClipSpec(shot_size=S.LS, subject_x=1 / 3, duration_s=3.2, seed=11)),
        2: (ShotSpec(panel=2, shot_size=S.MS, subject="right_third", move=M.PUSH_IN, duration_s=4.0,
                     notes="MS · push in · 4s", source=SpecSource.TYPED),
            ClipSpec(shot_size=S.MS, subject_x=2 / 3, move=M.PUSH_IN, move_amount=0.25, duration_s=4.2, seed=12)),
        3: (ShotSpec(panel=3, shot_size=S.CU, subject="center", move=M.STATIC, duration_s=2.5,
                     notes="CU · 2.5s", source=SpecSource.TYPED),
            ClipSpec(shot_size=S.CU, subject_x=0.5, duration_s=2.8, seed=13)),
    }
    # (name, panel, overrides on the panel's good clip). Shooting order = list order;
    # P1_08 is a pickup shot at the end of the day (tests the order prior).
    takes = [
        ("P1_01_good", 1, {}),
        ("P1_02_shaky", 1, {"shake": 1.5, "duration_s": 3.5}),
        ("P1_03_centered", 1, {"subject_x": 0.5}),
        ("P1_04_right", 1, {"subject_x": 2 / 3}),
        ("P1_05_too_tight", 1, {"shot_size": S.MS}),
        ("P1_06_short", 1, {"duration_s": 1.4}),
        ("P1_07_unplanned_pan", 1, {"move": M.PAN_LEFT, "move_amount": 0.2}),
        ("P2_01_good", 2, {}),
        ("P2_02_good", 2, {"subject_x": 0.64, "duration_s": 4.5}),
        ("P2_03_no_push", 2, {"move": M.STATIC}),
        ("P2_04_pull_out", 2, {"move": M.PULL_OUT}),
        ("P2_05_too_wide", 2, {"shot_size": S.LS}),
        ("P2_06_short", 2, {"duration_s": 1.8}),
        ("P2_07_left", 2, {"subject_x": 1 / 3}),
        ("P2_08_shaky", 2, {"shake": 1.5}),
        ("P3_01_good", 3, {}),
        ("P3_02_shaky", 3, {"shake": 1.0, "duration_s": 3.0}),
        ("P3_03_too_wide", 3, {"shot_size": S.MS}),
        ("P3_04_right", 3, {"subject_x": 2 / 3}),
        ("P3_05_short", 3, {"duration_s": 1.2}),
        ("P3_06_unplanned_push", 3, {"move": M.PUSH_IN, "move_amount": 0.25}),
        ("P3_07_good", 3, {"duration_s": 2.6, "seed": 23}),
        ("P3_08_left_short", 3, {"subject_x": 1 / 3, "duration_s": 1.3}),
        ("P1_08_pickup", 1, {"duration_s": 3.0, "seed": 21}),
    ]
    pdir, tdir = out / "panels", out / "takes"
    pdir.mkdir(parents=True, exist_ok=True)
    tdir.mkdir(parents=True, exist_ok=True)
    specs = []
    for n, (spec, clip) in panels.items():
        img = pdir / f"panel_{n:02d}.jpg"
        if regen or not img.exists():
            make_still(clip, img)
        spec.image_path = str(img)
        specs.append(spec)
    (pdir / "specs.json").write_text(json.dumps([s.model_dump(mode="json") for s in specs], indent=2))

    base_t = 1_765_000_000  # fixed mtimes -> fixed shooting order on every run
    paths, labels, rows = {}, {}, []
    pans = {M.PAN_LEFT, M.PAN_RIGHT}
    for i, (name, pn, ov) in enumerate(takes):
        spec, good = panels[pn]
        c: ClipSpec = replace(good, **ov)
        p = tdir / f"{name}.mp4"
        if regen or not p.exists():
            make_clip(c, p)
        os.utime(p, (base_t + 60 * i, base_t + 60 * i))
        paths[name] = p
        size_ok = c.shot_size == spec.shot_size
        subj = c.subject.value if c.move not in pans else None  # subject drifts in a pan: no clean truth
        subj_ok = c.subject.value == spec.subject.value
        move_ok = c.move == spec.move
        dur_ok = c.duration_s >= 0.9 * spec.duration_s
        lab = {"panel": str(pn), "shot_size": c.shot_size.value, "subject": subj, "focal_cell": None,
               "move": c.move.value, "duration_ok": "yes" if dur_ok else "no",
               "verdict": "pass" if (size_ok and subj_ok and move_ok and dur_ok) else "fail"}
        labels[name] = lab
        rows.append({"take_id": name, "labeler": "synthetic-truth", "video": str(p), **lab,
                     "notes": ", ".join(f"{k}={v}" for k, v in ov.items()) or "as planned"})
    write_labels(out / "labels_truth.csv", rows)
    return Dataset("synthetic", specs, paths, labels, None, out)


def project_dataset(slug: str, label_files: list[str], root: str | None, work: Path) -> Dataset:
    from dejaview.store import Project

    p = Project(slug, Path(root) if root else None)
    specs = p.panels()
    stored = {m.take_id: m for m in p.takes()}
    paths = {m.take_id: Path(m.path) for m in p.takes()}
    labels = consensus([read_labels(f) for f in label_files])
    return Dataset(slug, specs, paths, labels, stored, work)


def subsample(ids: list[str], k: int | None) -> list[str]:
    if not k or k >= len(ids):
        return ids
    idx = np.linspace(0, len(ids) - 1, k).round().astype(int)
    return [ids[i] for i in sorted(set(idx.tolist()))]


# --------------------------------------------------------------------------- arms

def measure_cv(ds: Dataset, ids: list[str], remeasure: bool) -> tuple[dict, dict]:
    """CV measurements (shared by the rules and hybrid arms) and warm-up info."""
    from dejaview.measure import measure_take

    if ds.stored is not None and not remeasure:
        ms = {t: ds.stored[t] for t in ids if t in ds.stored}
        return ms, {"source": "stored measurements (project DB)"}
    kd = ds.work_dir / "keyframes"
    t = time.perf_counter()
    measure_take(ds.paths[ids[0]], take_id="_warmup", keyframe_dir=None)  # loads YOLO etc.
    warm = time.perf_counter() - t
    ms = {}
    for tid in ids:
        try:
            ms[tid] = measure_take(ds.paths[tid], take_id=tid, keyframe_dir=kd)
        except Exception as e:  # keep going; report
            print(f"  measure failed for {tid}: {e}", file=sys.stderr)
    return ms, {"source": "measured now", "warmup_s": round(warm, 2)}


def run_check_arm(ds: Dataset, ms: dict, ids: list[str], opts) -> dict:
    from dejaview.pipeline import check

    takes = [ms[t] for t in ids if t in ms]
    t = time.perf_counter()
    results, assigns, timings = check(ds.specs, takes, opts)
    wall = time.perf_counter() - t
    n = max(1, len(takes))
    measure_s = [m.timings.get("total", float("nan")) for m in takes]
    return {"ms": {m.take_id: m for m in takes}, "rs": {r.take_id: r for r in results},
            "assign": {a.take_id: a for a in assigns},
            "sec_per_take": float(np.nanmean(measure_s)) + wall / n,
            "time_parts": {"measure_mean_s": float(np.nanmean(measure_s)), "check_per_take_s": wall / n,
                           **{f"check_{k}_s": v for k, v in timings.items()}}}


def _keyframes(path: Path, out_dir: Path, take_id: str) -> tuple[list[str], object]:
    import cv2

    from dejaview.video import probe, sample_frames

    meta = probe(path)
    _, frames = sample_frames(path, fps=4.0, width=640, max_frames=400, meta=meta)
    if not frames:
        raise IOError(f"no frames from {path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for q in KEYFRAME_POS:
        i = int(round(q * (len(frames) - 1)))
        fp = out_dir / f"{take_id}_{int(q * 100):02d}.jpg"
        cv2.imwrite(str(fp), frames[i], [cv2.IMWRITE_JPEG_QUALITY, 90])
        paths.append(str(fp))
    return paths, meta


def vlm_measurement(path: Path, take_id: str, out_dir: Path, judge):
    from dejaview.spec import FieldName, TakeMeasurement

    t0 = time.perf_counter()
    kfs, meta = _keyframes(path, out_dir, take_id)
    t1 = time.perf_counter()
    j = judge(kfs) or {}
    t2 = time.perf_counter()
    unc = {}
    fmap = {"shot_size": FieldName.SHOT_SIZE, "subject": FieldName.SUBJECT,
            "focal_cell": FieldName.FOCAL_CELL, "move": FieldName.MOVE}
    for k, f in fmap.items():
        if j.get(k) is None:
            unc[f] = "VLM call failed" if not j else "VLM gave no answer"
    subj = j.get("subject")
    m = TakeMeasurement(
        take_id=take_id, path=str(path), duration_s=meta.duration_s, fps=meta.fps, width=meta.width,
        height=meta.height, created_at=meta.created_at, shot_size=j.get("shot_size"), subject=subj,
        subject_x=subj.target_x if subj is not None else None, focal_cell=j.get("focal_cell"),
        move=j.get("move"), uncertain=unc, keyframe_path=kfs[1],
        timings={"keyframes": round(t1 - t0, 3), "vlm": round(t2 - t1, 3), "total": round(t2 - t0, 3)})
    return m, bool(j)


def run_vlm_arm(ds: Dataset, ids: list[str]) -> dict:
    from dejaview.match.assign import assign_takes
    from dejaview.score.scorer import score_take

    try:
        from dejaview.panels.reader import judge_take_frames
    except ImportError as e:
        return {"skipped": f"panels.reader not importable: {e}"}
    kd = ds.work_dir / "vlm_keyframes"
    # warm-up: loads qwen2.5vl into Ollama memory
    t = time.perf_counter()
    try:
        vlm_measurement(ds.paths[ids[0]], "_warmup", kd, judge_take_frames)
    except Exception as e:
        return {"skipped": f"VLM warm-up failed: {e}"}
    warm = time.perf_counter() - t
    ms, n_fail = {}, 0
    for k, tid in enumerate(ids, 1):
        try:
            m, ok = vlm_measurement(ds.paths[tid], tid, kd, judge_take_frames)
        except Exception as e:
            print(f"  vlm arm: {tid} failed: {e}", file=sys.stderr)
            continue
        n_fail += not ok
        ms[tid] = m
        print(f"  vlm {k}/{len(ids)} {tid}: {m.timings['total']:.1f}s "
              f"{m.shot_size and m.shot_size.value} {m.subject and m.subject.value} {m.focal_cell} "
              f"{m.move and m.move.value}", file=sys.stderr)
    takes = list(ms.values())
    by_panel = {s.panel: s for s in ds.specs}
    t = time.perf_counter()
    assigns = assign_takes(sorted(ds.specs, key=lambda s: s.panel), takes, clip_sim=None, use_order=False)
    rs = {}
    for m, a in zip(takes, assigns):
        r = score_take(by_panel[a.panel], m)
        r.assign_confidence, r.assign_method = a.confidence, a.method
        rs[m.take_id] = r
    match_s = time.perf_counter() - t
    n = max(1, len(takes))
    per = [m.timings["total"] for m in takes]
    return {"ms": ms, "rs": rs, "assign": {a.take_id: a for a in assigns},
            "sec_per_take": float(np.mean(per)) + match_s / n if per else None,
            "time_parts": {"keyframes_mean_s": float(np.mean([m.timings["keyframes"] for m in takes])) if takes else None,
                           "vlm_mean_s": float(np.mean([m.timings["vlm"] for m in takes])) if takes else None,
                           "match_score_per_take_s": match_s / n, "warmup_s": round(warm, 2),
                           "vlm_failures": n_fail}}


# --------------------------------------------------------------------------- metrics

def evaluate(arm: dict, labels: dict, specs: list, floor: float | None = None) -> dict:
    """Agreement of one arm with the labels (optionally re-scored with a different floor)."""
    from dejaview.score.scorer import TAU, score_take

    ms, rs = arm["ms"], dict(arm["rs"])
    if floor is not None:
        by_panel = {s.panel: s for s in specs}
        rs = {t: score_take(by_panel[r.panel], ms[t], tau=TAU, floor=floor) for t, r in rs.items()}
    sysv = {t: system_values(ms.get(t), rs.get(t)) for t in ms}
    ids = sorted(set(sysv) & set(labels))
    out: dict = {"n_takes": len(ids)}
    if floor is None:
        for f in FIELD_COLS:
            out[f] = agreement(pairs_for(f, labels, sysv, ids))
        out["shot_size_qw"] = agreement(pairs_for("shot_size", labels, sysv, ids, drop=[NONE]),
                                        labels=SIZES, weights="quadratic")
        out["panel"] = agreement(pairs_for("panel", labels, sysv, ids), ci=False)
    v = pairs_for("verdict", labels, sysv, ids)
    out["verdict_unc_as_fail"] = agreement([(h, "fail" if s == "uncertain" else s) for h, s in v])
    out["verdict_unc_excluded"] = agreement([(h, s) for h, s in v if s != "uncertain"])
    out["uncertain_rate"] = (sum(s == "uncertain" for _, s in v) / len(v)) if v else None
    out["per_take"] = {t: sysv[t] for t in ids}
    return out


def _acc_k(a: dict | None) -> str:
    if not a or not a.get("n"):
        return "n/a"
    k = "n/a" if a.get("kappa") is None else f"{a['kappa']:.2f}"
    return f"{a['acc']:.2f} / {k}"


# --------------------------------------------------------------------------- panel reading

def load_typed(path: str, panels_dir: str | None, project_specs: list | None) -> list[tuple[str, object]]:
    """[(image_path, typed ShotSpec)] for panel-reading accuracy."""
    from dejaview.spec import ShotSpec

    data = json.loads(Path(path).read_text())
    data = data["panels"] if isinstance(data, dict) else data
    imgs_by_panel = {s.panel: s.image_path for s in (project_specs or [])}
    base = Path(panels_dir) if panels_dir else Path(path).parent
    out = []
    for d in data:
        s = ShotSpec.model_validate(d)
        img = d.get("file") and str(base / d["file"]) or imgs_by_panel.get(s.panel) or s.image_path
        if img and Path(img).exists():
            out.append((img, s))
        else:
            print(f"  panel {s.panel}: no image found, skipped", file=sys.stderr)
    return out


def panel_reading(pairs: list[tuple[str, object]]) -> dict:
    try:
        from dejaview.panels.reader import read_panel
    except ImportError as e:
        return {"skipped": f"panels.reader not importable: {e}"}

    def v(x):
        if x is None:
            return "unspecified"
        if hasattr(x, "value"):
            return x.value
        if isinstance(x, tuple):
            return f"{x[0]},{x[1]}"
        return x

    fields = ["shot_size", "subject", "focal_cell", "move", "duration_s"]
    rows, hits = [], {f: [] for f in fields}
    secs = []
    for img, typed in pairs:
        t = time.perf_counter()
        got = read_panel(img, typed.panel)
        secs.append(time.perf_counter() - t)
        row = {"panel": typed.panel, "image": img, "notes_read": got.notes}
        for f in fields:
            a, b = getattr(typed, f), getattr(got, f)
            if f == "duration_s":
                ok = (a is None and b is None) or (a is not None and b is not None and abs(a - b) <= 0.5)
            else:
                ok = v(a) == v(b)
            hits[f].append(ok)
            row[f] = {"typed": v(a), "vlm": v(b), "ok": ok}
        rows.append(row)
        print(f"  panel {typed.panel}: {secs[-1]:.1f}s " +
              " ".join(f"{f}={'✓' if row[f]['ok'] else row[f]['vlm']}" for f in fields), file=sys.stderr)
    acc = {f: (sum(h) / len(h) if h else None) for f, h in hits.items()}
    spec_acc = {}
    for f in fields:  # accuracy only over panels where the typed spec specifies the field
        hs = [r[f]["ok"] for r in rows if r[f]["typed"] != "unspecified"]
        spec_acc[f] = {"n": len(hs), "acc": sum(hs) / len(hs) if hs else None}
    return {"n_panels": len(rows), "accuracy": acc, "accuracy_specified": spec_acc,
            "sec_per_panel": float(np.mean(secs)) if secs else None, "panels": rows}


# --------------------------------------------------------------------------- report

def _arm_tables(evals: dict, arms: dict, n_ids: int) -> list[str]:
    md = [f"{n_ids} takes. Cells are *accuracy / Cohen's κ* against the labels (κ n/a = undefined, "
          "e.g. a single category).\n"]
    hdr = ["arm", "shot size", "shot size qw-κ", "subject", "focal cell", "move", "duration ok"]
    rows = []
    for k, e in evals.items():
        if "shot_size" not in e:
            continue
        qw = e["shot_size_qw"]
        rows.append([k, _acc_k(e["shot_size"]), "n/a" if qw["kappa"] is None else f"{qw['kappa']:.2f}",
                     _acc_k(e["subject"]), _acc_k(e["focal_cell"]), _acc_k(e["move"]), _acc_k(e["duration_ok"])])
    md += ["## Per-field agreement (field values describe the take)", "", md_table(hdr, rows), ""]
    hdr = ["arm", "panel assignment acc", "verdict acc / κ (uncertain→fail)", "verdict acc / κ (uncertain excluded)",
           "% uncertain", "s / take"]
    rows = []
    for k, e in evals.items():
        base = k.split(" ")[0]
        a = arms.get(base, {})
        pa = e.get("panel") or evals.get(base, {}).get("panel")
        rows.append([k, fmt(pa["acc"]) if pa and pa.get("n") else "n/a", _acc_k(e["verdict_unc_as_fail"]),
                     _acc_k(e["verdict_unc_excluded"]),
                     "n/a" if e["uncertain_rate"] is None else f"{100 * e['uncertain_rate']:.0f}%",
                     fmt(a.get("sec_per_take")) if "floor" not in k else "″"])
    md += ["## Decisions and speed", "", md_table(hdr, rows), ""]
    return md


def render(name: str, evals: dict, arms: dict, n_ids: int, notes: list[str], pr: dict | None) -> str:
    md = [f"# RQ3 ablation — {name}", ""]
    if name == "synthetic":
        md.append("> **Synthetic validation run.** Ground truth comes from the clip generator; this checks the "
                  "evaluation code end to end and is *not* a result about real footage.\n")
    else:
        md.append("> **Preliminary.** Pilot-sized sample; per-field n is in eval/out JSON. Treat as indicative.\n")
    if evals:
        md += _arm_tables(evals, arms, n_ids)
    if pr and "skipped" not in pr:
        hdr = ["field", "accuracy (all panels)", "accuracy (typed spec specifies it)", "n specified"]
        rows = [[f, fmt(pr["accuracy"][f]), fmt(pr["accuracy_specified"][f]["acc"]),
                 fmt(pr["accuracy_specified"][f]["n"])] for f in pr["accuracy"]]
        md += [f"## Panel reading (VLM vs typed spec, {pr['n_panels']} panels, "
               f"{fmt(pr['sec_per_panel'], 1)} s/panel)", "", md_table(hdr, rows), ""]
    elif pr:
        md += ["## Panel reading", "", f"skipped: {pr['skipped']}", ""]
    if notes:
        md += ["## Notes", ""] + [f"* {n}" for n in notes] + [""]
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--project", help="project slug")
    src.add_argument("--synthetic", action="store_true", help="generate + use a labelled synthetic set")
    ap.add_argument("--labels", nargs="+", help="label CSV(s); 2+ files -> per-field consensus")
    ap.add_argument("--root", help="projects root (default data/projects)")
    ap.add_argument("--arms", default="rules,vlm,hybrid")
    ap.add_argument("--skip-vlm", action="store_true", help="skip the VLM-only arm")
    ap.add_argument("--max-takes", type=int, help="evenly subsample this many takes (all arms)")
    ap.add_argument("--remeasure", action="store_true", help="project mode: re-measure videos instead of using stored")
    ap.add_argument("--no-floor0", action="store_true", help="skip the floor=0 (proposal rule) rows")
    ap.add_argument("--typed", help="typed specs JSON for panel-reading accuracy")
    ap.add_argument("--panels-dir", help="folder with the panel images named in --typed ('file' keys)")
    ap.add_argument("--panels-only", action="store_true", help="only run panel-reading accuracy")
    ap.add_argument("--regen", action="store_true", help="synthetic: re-render clips even if present")
    ap.add_argument("--out", help="output stem in eval/out/ (default ablation[_synthetic])")
    a = ap.parse_args(argv)
    np.random.seed(SEED)

    notes: list[str] = []
    pr = None
    project_specs = None
    if a.project:
        from dejaview.store import Project

        project_specs = Project(a.project, Path(a.root) if a.root else None).panels()
    if a.typed:
        print("panel reading ...", file=sys.stderr)
        if not ollama_up():
            pr = {"skipped": "Ollama / qwen2.5vl:7b not available"}
        else:
            pr = panel_reading(load_typed(a.typed, a.panels_dir, project_specs))
    if a.panels_only:
        if pr is None:
            ap.error("--panels-only needs --typed")
        md = render("panel reading", {}, {}, 0, notes, pr)
        mp, jp = write_outputs(a.out or "panel_reading", md, {"panel_reading": pr})
        print(md)
        print(f"wrote {mp}, {jp}", file=sys.stderr)
        return

    if a.synthetic:
        ds = synthetic_dataset(OUT_DIR / "synth", regen=a.regen)
        if a.labels:
            ds.labels = consensus([read_labels(f) for f in a.labels])
    elif a.project:
        if not a.labels:
            ap.error("--labels is required with --project")
        ds = project_dataset(a.project, a.labels, a.root, OUT_DIR / f"ablation_{a.project}")
    else:
        ap.error("give --synthetic or --project (or --panels-only --typed ...)")

    ids = subsample(list(ds.paths), a.max_takes)
    if len(ids) < len(ds.paths):
        notes.append(f"subsampled {len(ids)} of {len(ds.paths)} takes (--max-takes), same takes in every arm")
    want = [x.strip() for x in a.arms.split(",") if x.strip()]
    if "vlm" in want and (a.skip_vlm or not ollama_up()):
        want.remove("vlm")
        notes.append("VLM-only arm skipped (" + ("--skip-vlm" if a.skip_vlm else "Ollama/qwen2.5vl unavailable") + ")")
    if "hybrid" in want and not ollama_up():
        notes.append("hybrid: Ollama unavailable, so the VLM tie-break never fired (CLIP + order still used)")

    from dejaview.pipeline import CheckOptions

    arms: dict = {}
    if {"rules", "hybrid"} & set(want):
        print(f"measuring {len(ids)} takes ...", file=sys.stderr)
        ms, minfo = measure_cv(ds, ids, a.remeasure)
        notes.append(f"CV measurement: {minfo['source']}" +
                     (f"; first-call model load {minfo['warmup_s']} s (excluded from s/take)" if "warmup_s" in minfo else ""))
        if "rules" in want:
            print("arm: rules", file=sys.stderr)
            arms["rules"] = run_check_arm(ds, ms, ids, CheckOptions(use_clip=False, vlm_tiebreak=False, phrase=False))
        if "hybrid" in want:
            print("arm: hybrid", file=sys.stderr)
            t = time.perf_counter()
            try:
                from dejaview.match.clip import _load

                _load()
                notes.append(f"hybrid: CLIP model load {time.perf_counter() - t:.1f} s (excluded from s/take)")
            except Exception as e:
                notes.append(f"hybrid: CLIP unavailable ({type(e).__name__}); matching without it")
            arms["hybrid"] = run_check_arm(ds, ms, ids, CheckOptions())
            n_vlm = sum(1 for x in arms["hybrid"]["assign"].values() if x.method == "vlm")
            notes.append(f"hybrid: VLM tie-break decided {n_vlm} of {len(ids)} assignments")
    if "vlm" in want:
        print("arm: vlm (slow) ...", file=sys.stderr)
        r = run_vlm_arm(ds, ids)
        if "skipped" in r:
            notes.append(f"VLM-only arm skipped: {r['skipped']}")
        else:
            arms["vlm"] = r
            tp = r["time_parts"]
            notes.append(f"vlm: model warm-up {tp['warmup_s']} s (excluded); {tp['vlm_failures']} failed VLM calls")
    order = [k for k in ("rules", "vlm", "hybrid") if k in arms]

    evals = {}
    for k in order:
        evals[k] = evaluate(arms[k], ds.labels, ds.specs)
    if not a.no_floor0:
        for k in order:
            evals[f"{k} (floor=0)"] = evaluate(arms[k], ds.labels, ds.specs, floor=0.0)
    from dejaview.score.scorer import FLOOR, TAU

    notes.append(f"pass rule: match ≥ τ={TAU}, no critical field at 0, no field below floor={FLOOR}; "
                 "'floor=0' rows drop the per-field floor (the proposal's original rule)")
    md = render(ds.name, evals, arms, len(ids), notes, pr)
    stem = a.out or ("ablation_synthetic" if a.synthetic else "ablation")
    data = {"dataset": ds.name, "n_takes": len(ids), "take_ids": ids, "notes": notes, "panel_reading": pr,
            "arms": {k: {"sec_per_take": arms[k]["sec_per_take"], "time_parts": arms[k]["time_parts"],
                         "assignments": {t: {"panel": x.panel, "method": x.method, "confidence": x.confidence}
                                         for t, x in arms[k]["assign"].items()},
                         "results": {t: {"panel": r.panel, "status": r.status, "match": r.match}
                                     for t, r in arms[k]["rs"].items()}}
                     for k in order},
            "eval": evals, "labels": {t: ds.labels.get(t) for t in ids}}
    mp, jp = write_outputs(stem, md, data)
    print(md)
    print(f"wrote {mp}, {jp}", file=sys.stderr)


if __name__ == "__main__":
    main()
