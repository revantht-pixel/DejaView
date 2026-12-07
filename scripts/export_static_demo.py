"""Snapshot projects into web/demo-public/demo/ for the read-only static demo (e.g. on Vercel).

    uv run python scripts/export_static_demo.py ui-test [more-slugs...]

Writes demo/projects.json, demo/<slug>.json (the same shape GET /api/projects/<slug> returns,
plus a per-condition `views` map so the study switch works offline) and copies every file the
state points at (panels, keyframes, take videos, the latest .otio) under demo/files/<slug>/.
Build the web app with VITE_DEMO=1 to read from these instead of the API.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from pathlib import Path

from dejaview.api.app import state, view_for
from dejaview.store import CONDITIONS, Project

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web" / "demo-public" / "demo"


def _copy(src: Path, dest_rel: str, slug: str) -> str:
    dest = OUT / "files" / slug / dest_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dest)
    return f"/demo/files/{slug}/{dest_rel}"


def _local(url: str | None, p: Project) -> str | None:
    """Map a /files/<slug>/<rel> URL from state() to a copied static file."""
    if not url:
        return None
    rel = url.split(f"/files/{p.slug}/", 1)[1]
    return _copy(p.dir / rel, rel, p.slug)


def snapshot(slug: str) -> dict:
    p = Project(slug)
    s = state(p)
    results = {r.take_id: r for r in p.results()}
    measured = {m.take_id: m for m in p.takes()}
    for pan in s["panels"]:
        pan["image_url"] = _local(pan["image_url"], p)
        pan["image_path"] = None
    for t in s["takes"]:
        t["keyframe_url"] = _local(t["keyframe_url"], p)
        video = Path(measured[t["take_id"]].path)
        t["video_url"] = _copy(video, f"videos/{t['take_id']}{video.suffix}", slug)
        t["views"] = {c: view_for(results.get(t["take_id"]), c, t["take_id"]) for c in CONDITIONS}
        # Don't publish local machine paths.
        t["measurement"]["path"] = video.name
        t["measurement"]["keyframe_path"] = None
    s["exports"] = [{**e, "url": _local(e["url"], p)} for e in s["exports"][-1:]]
    for e in s["exports"]:
        # Media links in the timeline point at this machine; keep just the file names so the
        # downloaded .otio relinks against wherever the viewer keeps the clips.
        f = OUT / e["url"].removeprefix("/demo/")
        f.write_text(re.sub(r'file://[^"]*/', "", f.read_text()))
        e["path"] = e["name"]
    return s


def main(slugs: list[str]) -> None:
    if not slugs:
        sys.exit(__doc__)
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    summaries = []
    for slug in slugs:
        s = snapshot(slug)
        (OUT / f"{slug}.json").write_text(json.dumps(s, indent=1))
        summaries.append({"slug": slug, "name": s["name"], "created": None, "condition": s["condition"],
                          "n_panels": len(s["panels"]), "n_takes": len(s["takes"])})
        print(f"{slug}: {len(s['panels'])} panels, {len(s['takes'])} takes")
    (OUT / "projects.json").write_text(json.dumps(summaries, indent=1))
    texts = [f for f in OUT.rglob("*") if f.suffix in (".json", ".otio")]
    leaks = [f for f in texts if str(ROOT) in f.read_text() or "/Users/" in f.read_text()]
    if leaks:
        sys.exit(f"local paths left in {leaks}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main(sys.argv[1:])
