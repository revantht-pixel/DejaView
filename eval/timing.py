"""Practicality: seconds per take on this machine (target < 30 s per take).

    uv run python eval/timing.py --synthetic                 # 5 clips × 5 s, 1920×1080, 30 fps
    uv run python eval/timing.py --folder data/pilot/takes --panels data/pilot/panels/specs.json
    uv run python eval/timing.py --folder TAKES --repeat 3 --no-llm

Per take: the measurement stages recorded in TakeMeasurement.timings (probe / decode / subject /
motion / saliency / total), then the batch check() stages (clip / match / score / phrase) divided by
the number of takes. The very first take pays one-time model loading (YOLO, torch); it is reported
separately and excluded from the warm statistics. check() is run twice: cold (CLIP load, Ollama model
load) and warm (with the rephraser's memo cache cleared); the warm run is used for the per-take figure.

Outputs: eval/out/timing.md / .json (plus machine info).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from _common import OUT_DIR, fmt, machine_info, md_table, ollama_up, write_outputs  # noqa: E402

STAGES = ["probe", "decode", "subject", "motion", "saliency", "total"]
TARGET_S = 30.0


def synthetic_takes(out: Path, regen: bool = False):
    from dejaview.spec import Move, ShotSize, ShotSpec
    from dejaview.synth import ClipSpec, make_clip, make_still

    S, M = ShotSize, Move
    size = (1920, 1080)
    clips = [
        ("T1_MS_static", ClipSpec(size=size, duration_s=5, fps=30, shot_size=S.MS, subject_x=0.5, seed=31)),
        ("T2_LS_pan_right", ClipSpec(size=size, duration_s=5, fps=30, shot_size=S.LS, subject_x=2 / 3,
                                     move=M.PAN_RIGHT, move_amount=0.25, seed=32)),
        ("T3_MS_push_in", ClipSpec(size=size, duration_s=5, fps=30, shot_size=S.MS, subject_x=1 / 3,
                                   move=M.PUSH_IN, move_amount=0.25, seed=33)),
        ("T4_CU_shaky", ClipSpec(size=size, duration_s=5, fps=30, shot_size=S.CU, subject_x=0.5, shake=3.0, seed=34)),
        ("T5_MLS_tilt_down", ClipSpec(size=size, duration_s=5, fps=30, shot_size=S.MLS, subject_x=1 / 3,
                                      move=M.TILT_DOWN, move_amount=0.2, seed=35)),
    ]
    tdir, pdir = out / "takes", out / "panels"
    tdir.mkdir(parents=True, exist_ok=True)
    pdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, c in clips:
        p = tdir / f"{name}.mp4"
        if regen or not p.exists():
            print(f"  rendering {p.name}", file=sys.stderr)
            make_clip(c, p)
        paths.append(p)
    specs = []
    for i, (name, c) in enumerate(clips[:3], 1):
        img = pdir / f"panel_{i:02d}.jpg"
        if regen or not img.exists():
            make_still(c, img)
        specs.append(ShotSpec(panel=i, shot_size=c.shot_size, subject=c.subject, move=c.move, duration_s=5.0,
                              image_path=str(img)))
    return paths, specs


def load_panels(arg: str | None):
    from dejaview.spec import Move, ShotSize, ShotSpec

    if not arg:  # generic stand-in specs, no images (CLIP is then skipped by the pipeline)
        return [ShotSpec(panel=1, shot_size=ShotSize.LS, subject="center", move=Move.STATIC, duration_s=4),
                ShotSpec(panel=2, shot_size=ShotSize.MS, subject="left_third", move=Move.PUSH_IN, duration_s=5),
                ShotSpec(panel=3, shot_size=ShotSize.CU, subject="right_third", move=Move.STATIC, duration_s=3)], False
    p = Path(arg)
    if p.is_dir():
        from dejaview.video import IMAGE_EXTS, list_media

        imgs = list_media(p, IMAGE_EXTS)
        specs = load_panels(str(p / "specs.json"))[0] if (p / "specs.json").exists() else []
        for s, img in zip(specs, imgs):
            s.image_path = s.image_path or str(img)
        return specs, True
    data = json.loads(p.read_text())
    return [ShotSpec.model_validate(d) for d in (data["panels"] if isinstance(data, dict) else data)], True


def stats(xs: list[float]) -> dict:
    if not xs:
        return {"n": 0, "mean": None, "median": None, "p90": None}
    a = np.asarray(xs, float)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "p90": float(np.quantile(a, 0.9))}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--folder", help="folder of video takes")
    src.add_argument("--synthetic", action="store_true", help="render 5 clips of 5 s at 1920×1080 30 fps")
    ap.add_argument("--panels", help="specs .json or panel folder (with specs.json); default: 3 generic specs")
    ap.add_argument("--repeat", type=int, default=1, help="measure every take this many times")
    ap.add_argument("--no-llm", action="store_true", help="check() without VLM tie-break and LLM rephrasing")
    ap.add_argument("--no-clip", action="store_true", help="check() without CLIP")
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--out", default="timing")
    a = ap.parse_args(argv)

    from dejaview.measure import measure_take
    from dejaview.pipeline import CheckOptions, check
    from dejaview.video import VIDEO_EXTS, list_media, probe

    notes = []
    if a.synthetic:
        paths, specs = synthetic_takes(OUT_DIR / "timing_synth", a.regen)
        src_desc = "synthetic: 5 clips × 5 s, 1920×1080, 30 fps (mp4v)"
    else:
        paths = list_media(a.folder, VIDEO_EXTS)
        specs, has_imgs = load_panels(a.panels)
        src_desc = f"folder {a.folder} ({len(paths)} takes)"
        if not a.panels:
            notes.append("no --panels: 3 generic stand-in specs without images (CLIP stage skipped)")
    if not paths:
        raise SystemExit("no takes found")
    metas = [probe(p) for p in paths]
    footage_s = sum(m.duration_s for m in metas)
    kd = OUT_DIR / f"{a.out}_keyframes"

    samples: list[dict] = []
    first = None
    last_ms = []
    for rep in range(a.repeat):
        last_ms = []
        for p in paths:
            t = time.perf_counter()
            m = measure_take(p, take_id=p.stem, keyframe_dir=kd)
            wall = time.perf_counter() - t
            row = {"take": p.stem, "rep": rep, "wall": wall, **m.timings}
            if first is None:
                first = row
            else:
                samples.append(row)
            last_ms.append(m)
            print(f"  rep {rep} {p.name}: {m.timings['total']:.2f}s", file=sys.stderr)

    opts = CheckOptions(use_clip=not a.no_clip, vlm_tiebreak=not a.no_llm, phrase=not a.no_llm)
    if not a.no_llm and not ollama_up():
        notes.append("Ollama not reachable: VLM tie-break / rephrasing fell back instantly (times understate)")
    n = len(last_ms)
    check_runs = []
    for label in ("cold", "warm"):
        try:  # the rephraser memoises rule texts; a real new batch has new texts, so don't let the
            from dejaview.feedback import phrasing  # warm run hit that cache

            getattr(phrasing, "_cache", {}).clear()
        except Exception:
            pass
        t = time.perf_counter()
        _, assigns, tm = check(specs, last_ms, opts)
        check_runs.append({"run": label, "wall": time.perf_counter() - t, **tm,
                           "n_vlm_tiebreaks": sum(1 for x in assigns if x.method == "vlm")})
    warm = check_runs[1]

    st = {s: stats([r[s] for r in samples if s in r]) for s in STAGES}
    if not samples:  # single take, single repeat: only the cold sample exists
        st = {s: stats([first[s]]) for s in STAGES}
        notes.append("only one measurement: warm statistics include model loading")
    check_per_take = {k: warm[k] / n for k in ("clip", "match", "score", "phrase")}
    check_total_pt = warm["wall"] / n
    e2e = (st["total"]["median"] or 0) + check_total_pt
    e2e_p90 = (st["total"]["p90"] or 0) + check_total_pt
    load_s = first["total"] - (st["total"]["median"] or first["total"])
    info = machine_info()

    md = ["# Timing: seconds per take", ""]
    md.append(f"Machine: {info.get('chip')} · {info.get('ram_gb', '?')} GB RAM · {info.get('platform')} · "
              f"Python {info.get('python')} · torch {info.get('torch', '?')} (MPS: {info.get('mps', '?')})\n")
    md.append(f"Footage: {src_desc}; {len(paths)} takes, {footage_s:.1f} s total; "
              f"{metas[0].width}×{metas[0].height} @ {metas[0].fps:.0f} fps (first take). "
              f"Repeats: {a.repeat}. check options: clip={opts.use_clip}, vlm_tiebreak={opts.vlm_tiebreak}, "
              f"phrase={opts.phrase}.\n")
    rows = [[s, fmt(st[s]["mean"]), fmt(st[s]["median"]), fmt(st[s]["p90"]), fmt(first[s])] for s in STAGES]
    md += [f"## Measurement stages (s per take, warm n={st['total']['n']})", "",
           md_table(["stage", "mean", "median", "p90", "first take (cold)"], rows), ""]
    rows = [[r["run"], fmt(r["wall"]), fmt(r["clip"]), fmt(r["match"]), fmt(r["score"], 3), fmt(r["phrase"]),
             fmt(r["wall"] / n), str(r["n_vlm_tiebreaks"])] for r in check_runs]
    md += [f"## check() over the batch of {n} takes (s)", "",
           md_table(["run", "total", "clip", "match (+VLM tie-break)", "score", "phrase (LLM)", "per take",
                     "VLM tie-breaks"], rows), ""]
    verdict = "meets" if e2e_p90 < TARGET_S else "MISSES"
    md += ["## Summary", "",
           md_table(["metric", "value"], [
               ["end-to-end s / take (median measure + warm check / n)", fmt(e2e)],
               ["end-to-end s / take (p90 measure + warm check / n)", fmt(e2e_p90)],
               ["one-time model load (first take − warm median)", fmt(load_s)],
               ["cold check() extra (CLIP / Ollama load)", fmt(check_runs[0]["wall"] - warm["wall"])],
               ["processing speed (s footage per s compute, measure only)",
                fmt(footage_s / max(1e-9, sum(m.timings["total"] for m in last_ms)))],
               [f"target < {TARGET_S:.0f} s / take", verdict],
           ]), ""]
    if notes:
        md += ["## Notes", ""] + [f"* {x}" for x in notes] + [""]
    md = "\n".join(md)
    mp, jp = write_outputs(a.out, md, {"machine": info, "source": src_desc, "repeat": a.repeat,
                                       "footage_s": footage_s, "first_take": first, "samples": samples,
                                       "stage_stats": st, "check_runs": check_runs,
                                       "check_per_take": check_per_take, "e2e_median_s": e2e,
                                       "e2e_p90_s": e2e_p90, "model_load_s": load_s, "notes": notes})
    print(md)
    print(f"wrote {mp}, {jp}", file=sys.stderr)


if __name__ == "__main__":
    main()
