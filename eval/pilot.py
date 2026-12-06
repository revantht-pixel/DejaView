"""RQ2 pilot summary: per-condition descriptive statistics and effect sizes.

    uv run python eval/pilot.py --projects pilot-p1 pilot-p2
    uv run python eval/pilot.py --selftest          # fabricated projects in a temp dir

Reads each project's takes (condition stored per take at import), results, panels and event log:
'condition', 'take_imported', 'keep_it', 'panel_edited', 'export', and UI-logged 'scene_start',
'scene_end', 'reshoot', 'rating' (data: scene, condition, q1, q2, q3).

Per condition (none / generic / dejaview):
* takes per panel (more = more reshoots) and logged 'reshoot' events
* time per scene (scene_start → scene_end; falls back to the span of take imports if not logged)
* fields matched: mean per-field score of the best take per panel (pass/kept first, then match) and of
  the final take per panel, and % of panels covered (best take pass/kept)
* mean ratings q1..q3

Effect sizes (Hedges' g, Cliff's delta) for dejaview vs none and dejaview vs generic. Panel-level
metrics use panels as units, scene time and ratings use scenes. With 1–2 participants these are
**descriptive only**: no significance tests, units are not independent.

Outputs: eval/out/pilot.md / .json
"""

from __future__ import annotations

import argparse
import statistics
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import cliffs_delta, fmt, hedges_g, md_table, write_outputs  # noqa: E402

CONDS = ("none", "generic", "dejaview")
RANK = {"kept": 3, "pass": 2, "uncertain": 1, "fail": 0}


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.fmean(xs) if xs else None


def _sd(xs):
    xs = [x for x in xs if x is not None]
    return statistics.stdev(xs) if len(xs) > 1 else None


def project_units(slug: str, root: str | None) -> dict:
    """Panel-level and scene-level observations for one project (participant)."""
    from dejaview.store import Project

    p = Project(slug, Path(root) if root else None)
    meta = p.meta()
    events = p.events()
    rows = {r["take_id"]: r for r in p.take_rows()}
    results = {r.take_id: r for r in p.results()}

    switches = sorted((e["ts"], e.get("condition")) for e in events if e["kind"] == "condition" and e.get("condition"))

    def cond_at(ts: float) -> str:
        c = None
        for t, v in switches:
            if t <= ts:
                c = v
        return c or meta.get("condition", "unknown")

    def take_cond(tid: str) -> str:
        r = rows.get(tid) or {}
        return r.get("condition") or cond_at(r.get("imported_at") or 0)

    # ---- panel level
    by_panel: dict[int, list] = defaultdict(list)
    for tid, r in results.items():
        if r.panel is not None and tid in rows:
            by_panel[r.panel].append(r)
    panels = []
    for pn, rs in sorted(by_panel.items()):
        conds = [take_cond(r.take_id) for r in rs]
        cond = max(set(conds), key=conds.count)
        best = max(rs, key=lambda r: (RANK[r.status], r.match))
        final = max(rs, key=lambda r: (rows[r.take_id].get("imported_at") or 0, r.take_id))

        def fscore(r):
            return _mean([f.score for f in r.fields]) if r.fields else None

        panels.append({"project": slug, "panel": pn, "condition": cond, "mixed_conditions": len(set(conds)) > 1,
                       "n_takes": len(rs), "best_take": best.take_id, "best_status": best.status,
                       "best_field_score": fscore(best), "final_take": final.take_id,
                       "final_field_score": fscore(final), "covered": best.status in ("pass", "kept"),
                       "n_kept": sum(1 for r in rs if r.status == "kept")})

    # ---- scene level
    scenes: dict = {}
    for e in events:
        if e["kind"] in ("scene_start", "scene_end"):
            key = str(e.get("scene", "?"))
            s = scenes.setdefault(key, {"project": slug, "scene": key, "condition": None, "start": None, "end": None})
            s["condition"] = e.get("condition") or s["condition"] or cond_at(e["ts"])
            s["start" if e["kind"] == "scene_start" else "end"] = e["ts"]
    for s in scenes.values():
        s["minutes"] = (s["end"] - s["start"]) / 60 if s["start"] and s["end"] and s["end"] > s["start"] else None
        s["time_source"] = "scene events"
    if not any(s["minutes"] for s in scenes.values()):  # fallback: span of imports per condition
        imp = defaultdict(list)
        for e in events:
            if e["kind"] == "take_imported" and e.get("take_id"):
                imp[take_cond(e["take_id"])].append(e["ts"])
        for c, ts in imp.items():
            scenes[f"import-span:{c}"] = {"project": slug, "scene": f"({c})", "condition": c,
                                          "minutes": (max(ts) - min(ts)) / 60 if len(ts) > 1 else None,
                                          "time_source": "span of take imports (approx.)"}
    reshoots = defaultdict(int)
    for e in events:
        if e["kind"] == "reshoot":
            reshoots[e.get("condition") or cond_at(e["ts"])] += 1
    ratings = []
    for e in events:
        if e["kind"] == "rating":
            ratings.append({"project": slug, "scene": e.get("scene"),
                            "condition": e.get("condition") or cond_at(e["ts"]),
                            **{q: _num(e.get(q)) for q in ("q1", "q2", "q3")}})
    return {"slug": slug, "panels": panels, "scenes": list(scenes.values()), "reshoots": dict(reshoots),
            "ratings": ratings, "n_takes": len(rows), "n_events": len(events)}


def _num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def summarise(units: list[dict]) -> tuple[dict, dict]:
    panels = [p for u in units for p in u["panels"]]
    scenes = [s for u in units for s in u["scenes"]]
    ratings = [r for u in units for r in u["ratings"]]
    metrics = {  # name -> (unit list, getter, higher_is_better)
        "takes per panel": (panels, lambda p: p["n_takes"], False),
        "best-take mean field score": (panels, lambda p: p["best_field_score"], True),
        "final-take mean field score": (panels, lambda p: p["final_field_score"], True),
        "panels covered (0/1)": (panels, lambda p: float(p["covered"]), True),
        "minutes per scene": (scenes, lambda s: s["minutes"], False),
        "rating q1": (ratings, lambda r: r["q1"], True),
        "rating q2": (ratings, lambda r: r["q2"], True),
        "rating q3": (ratings, lambda r: r["q3"], True),
    }
    per_cond: dict = {}
    vals: dict = {}
    for name, (items, get, _) in metrics.items():
        for c in CONDS:
            xs = [get(i) for i in items if i["condition"] == c and get(i) is not None]
            vals[(name, c)] = xs
            per_cond.setdefault(c, {})[name] = {"n": len(xs), "mean": _mean(xs), "sd": _sd(xs)}
    for c in CONDS:
        per_cond[c]["panels"] = sum(1 for p in panels if p["condition"] == c)
        per_cond[c]["takes"] = sum(p["n_takes"] for p in panels if p["condition"] == c)
        per_cond[c]["reshoot events"] = sum(u["reshoots"].get(c, 0) for u in units)
    effects = {}
    for name, (_, _, hib) in metrics.items():
        for other in ("none", "generic"):
            x, y = vals[(name, "dejaview")], vals[(name, other)]
            effects[f"{name}: dejaview vs {other}"] = {
                "n_dejaview": len(x), "n_other": len(y), "g": hedges_g(x, y), "cliffs_delta": cliffs_delta(x, y),
                "higher_is_better": hib}
    return per_cond, effects


def render(units: list[dict], per_cond: dict, effects: dict) -> str:
    n_part = len(units)
    n_takes = sum(u["n_takes"] for u in units)
    md = ["# RQ2 pilot summary", "",
          f"> ⚠️ **PILOT — n = {n_part} participant{'s' if n_part != 1 else ''}, {n_takes} takes. "
          "DESCRIPTIVE ONLY.** No significance tests; panels and scenes from the same person are not "
          "independent; effect sizes are reported to show direction and rough size, not evidence.", ""]
    names = [k for k in per_cond["dejaview"] if isinstance(per_cond["dejaview"][k], dict)]
    rows = [["panels"] + [fmt(per_cond[c]["panels"]) for c in CONDS],
            ["takes"] + [fmt(per_cond[c]["takes"]) for c in CONDS],
            ["reshoot events (logged)"] + [fmt(per_cond[c]["reshoot events"]) for c in CONDS]]
    for nm in names:
        cells = []
        for c in CONDS:
            d = per_cond[c][nm]
            cells.append("—" if not d["n"] else f"{fmt(d['mean'])}" + (f" ± {fmt(d['sd'])}" if d["sd"] is not None else "")
                         + f" (n={d['n']})")
        rows.append([nm] + cells)
    md += ["## Per condition (mean ± SD, n units)", "", md_table(["metric"] + list(CONDS), rows), ""]
    rows = [[k, fmt(v["g"]), fmt(v["cliffs_delta"]), f"{v['n_dejaview']} vs {v['n_other']}",
             "higher" if v["higher_is_better"] else "lower"] for k, v in effects.items()]
    md += ["## Effect sizes (dejaview minus comparison)", "",
           md_table(["metric: comparison", "Hedges' g", "Cliff's δ", "n units", "better is"], rows), "",
           "g = n/a when a group has < 2 units or zero variance. Cliff's δ ∈ [−1, 1]: share of pairs where "
           "dejaview is higher minus share where it is lower.", ""]
    for u in units:
        md += [f"### {u['slug']}", "",
               md_table(["panel", "condition", "takes", "best take", "status", "best field score", "final field score"],
                        [[str(p["panel"]), p["condition"] + (" (mixed)" if p["mixed_conditions"] else ""),
                          str(p["n_takes"]), p["best_take"], p["best_status"], fmt(p["best_field_score"]),
                          fmt(p["final_field_score"])] for p in u["panels"]]), ""]
        if u["scenes"]:
            md += [md_table(["scene", "condition", "minutes", "time source"],
                            [[s["scene"], s["condition"] or "?", fmt(s["minutes"], 1), s["time_source"]]
                             for s in u["scenes"]]), ""]
    return "\n".join(md)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--projects", nargs="+", help="project slugs (one per participant, or one per scene)")
    ap.add_argument("--root", help="projects root (default data/projects)")
    ap.add_argument("--out", default="pilot")
    ap.add_argument("--selftest", action="store_true", help="fabricate 2 small projects in a temp dir and summarise")
    a = ap.parse_args(argv)
    if a.selftest:
        root = Path(tempfile.mkdtemp(prefix="dejaview_pilot_"))
        slugs = _fabricate(root)
        a.projects, a.root, a.out = slugs, str(root), "pilot_selftest"
    if not a.projects:
        ap.error("--projects is required")
    units = [project_units(s, a.root) for s in a.projects]
    per_cond, effects = summarise(units)
    md = render(units, per_cond, effects)
    mp, jp = write_outputs(a.out, md, {"projects": a.projects, "per_condition": per_cond, "effects": effects,
                                       "units": units})
    print(md)
    print(f"wrote {mp}, {jp}", file=sys.stderr)


def _fabricate(root: Path) -> list[str]:
    """Two fake participants × 3 scenes (one per condition) × 3 panels, with events; no video needed."""
    import random

    from dejaview.score.scorer import score_take
    from dejaview.spec import Move, ShotSize, ShotSpec, SubjectPos, TakeMeasurement
    from dejaview.store import Project

    rng = random.Random(0)
    slugs = []
    sizes = list(ShotSize)
    for pi in range(2):
        p = Project.create(f"selftest-p{pi + 1}", root)
        slugs.append(p.slug)
        t0 = 1_765_000_000.0 + pi * 10_000
        results, panel = [], 0
        for si, cond in enumerate(["none", "generic", "dejaview"][pi:] + ["none", "generic", "dejaview"][:pi]):
            p.log("condition", condition=cond)
            p.set_meta(condition=cond)
            p.log("scene_start", scene=si + 1, condition=cond)
            for _ in range(3):
                panel += 1
                spec = ShotSpec(panel=panel, shot_size=ShotSize.MS, subject="center", move=Move.STATIC, duration_s=3)
                p.put_panel(spec)
                n = {"none": 3, "generic": 3, "dejaview": 2}[cond] + rng.randint(0, 1)
                for k in range(n):
                    good = (k == n - 1) and (cond == "dejaview" or rng.random() < 0.5)
                    m = TakeMeasurement(take_id=f"p{pi}_s{si}_pn{panel}_t{k}", path="/dev/null",
                                        duration_s=3.2 if good else rng.choice([2.0, 3.1]), fps=30, width=640,
                                        height=360, shot_size=ShotSize.MS if good else rng.choice(sizes),
                                        subject_x=0.5 if good else rng.choice([0.33, 0.5, 0.66]),
                                        subject=SubjectPos.CENTER, move=Move.STATIC)
                    p.put_take(m, condition=cond)
                    p.log("take_imported", take_id=m.take_id, seconds=1.0)
                    if k:
                        p.log("reshoot", scene=si + 1, condition=cond)
                    results.append(score_take(spec, m))
            p.log("scene_end", scene=si + 1, condition=cond)
            p.log("rating", scene=si + 1, condition=cond, q1=rng.randint(2, 5), q2=rng.randint(2, 5),
                  q3=rng.randint(1, 5) + (1 if cond == "dejaview" else 0))
        p.put_results(results)
    return slugs


if __name__ == "__main__":
    main()
