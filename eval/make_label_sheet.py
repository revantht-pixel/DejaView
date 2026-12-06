"""Make a blank label sheet (one row per take) for a human labeler.

    uv run python eval/make_label_sheet.py --project SLUG --labeler A
    uv run python eval/make_label_sheet.py --results data/demo/results.json --labeler B

Writes eval/out/labels_<slug>_<labeler>.csv with take_id / video / keyframe pre-filled and every
judgement column blank, plus eval/out/labels_<slug>_panels.md (the plan for each panel, which the
labeler needs to decide the verdict). The sheet never shows the system's output, so labels stay blind.
See eval/LABELING.md for what to put in each column.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import OUT_DIR, write_labels  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--project", help="project slug in data/projects")
    src.add_argument("--results", help="results.json from `dejaview check --out` (for non-project data)")
    ap.add_argument("--labeler", default="A")
    ap.add_argument("--root", help="projects root (default data/projects)")
    ap.add_argument("--out", help="output CSV path (default eval/out/labels_<slug>_<labeler>.csv)")
    a = ap.parse_args(argv)

    from dejaview.spec import ShotSpec, TakeMeasurement

    if a.project:
        from dejaview.store import Project

        p = Project(a.project, Path(a.root) if a.root else None)
        slug = a.project
        specs = p.panels()
        meas = {m.take_id: m for m in p.takes()}
        rows = [(r["take_id"], r["path"], meas.get(r["take_id"])) for r in p.take_rows()]
    else:
        data = json.loads(Path(a.results).read_text())
        slug = Path(a.results).parent.name or "results"
        specs = [ShotSpec.model_validate(d) for d in data.get("panels", [])]
        ms = [TakeMeasurement.model_validate(d) for d in data.get("measurements", [])]
        rows = [(m.take_id, m.path, m) for m in ms]

    out = Path(a.out) if a.out else OUT_DIR / f"labels_{slug}_{a.labeler}.csv"
    write_labels(out, [{"take_id": tid, "labeler": a.labeler, "video": path,
                        "keyframe": (m.keyframe_path if m else "") or ""} for tid, path, m in rows])

    lines = [f"# Panels for {slug}", "", "The plan each take should match (use it for the *verdict* column).", "",
             "| panel | shot size | subject | focal cell (col,row) | move | duration (s) | notes | sketch |",
             "|---|---|---|---|---|---|---|---|"]
    for s in specs:
        v = lambda x: "—" if x is None else (x.value if hasattr(x, "value") else str(x))  # noqa: E731
        cell = "—" if s.focal_cell is None else f"{s.focal_cell[0]},{s.focal_cell[1]}"
        lines.append(f"| {s.panel} | {v(s.shot_size)} | {v(s.subject)} | {cell} | {v(s.move)} | "
                     f"{v(s.duration_s)} | {s.notes or ''} | {s.image_path or ''} |")
    pm = out.parent / f"labels_{slug}_panels.md"
    pm.write_text("\n".join(lines) + "\n")
    print(f"wrote {out} ({len(rows)} takes) and {pm}")


if __name__ == "__main__":
    main()
