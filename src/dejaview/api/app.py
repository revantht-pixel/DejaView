"""FastAPI backend. Serves the built React app from web/dist at ``/``.

Run:  uv run dejaview serve            (binds 0.0.0.0:8000 so a phone on the LAN can open it)
"""

from __future__ import annotations

import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..feedback.rules import generic_tip
from ..measure import measure_take
from ..pipeline import CheckOptions, check, coverage
from ..spec import Move, ShotSize, ShotSpec, SpecSource, SubjectPos, TakeResult
from ..store import CONDITIONS, Project
from ..video import IMAGE_EXTS, VIDEO_EXTS, list_media

WEB_DIST = Path(__file__).resolve().parents[3] / "web" / "dist"

app = FastAPI(title="Déjà View", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_LOCK = threading.Lock()  # one pipeline run at a time (models are shared)
JOBS: dict[str, dict[str, Any]] = {}


# ---------------------------------------------------------------- helpers
def _project(slug: str) -> Project:
    if not Project.exists(slug):
        raise HTTPException(404, f"no project {slug!r}")
    return Project(slug)


def _url(p: Project, path: str | None) -> str | None:
    if not path:
        return None
    try:
        rel = Path(path).resolve().relative_to(p.dir.resolve())
    except ValueError:
        return None
    return f"/files/{p.slug}/{rel.as_posix()}"


def view_for(r: TakeResult | None, condition: str, take_id: str) -> dict:
    """What the participant sees under each pilot condition."""
    if r is None:
        return {"condition": condition, "show_details": False, "message": "Not checked yet."}
    if condition == "none":
        return {"condition": condition, "show_details": False, "message": "Take saved."}
    if condition == "generic":
        return {"condition": condition, "show_details": False, "message": generic_tip(take_id)}
    msg = {"pass": "Matches the panel.", "kept": "Kept as an intentional change."}.get(r.status) or r.fix_phrased or r.fix
    return {"condition": condition, "show_details": True, "message": msg}


def recheck(p: Project) -> list[TakeResult]:
    meta = p.meta()
    specs, takes = p.panels(), p.takes()
    if not specs or not takes:
        p.put_results([])
        return []
    opts = CheckOptions(tau=float(meta.get("tau", 0.8)), overrides=p.overrides(), kept=p.kept())
    with _LOCK:
        results, _, timings = check(specs, takes, opts)
    p.put_results(results)
    p.log("check", n_takes=len(takes), timings=timings)
    return results


def state(p: Project) -> dict:
    meta = p.meta()
    cond = meta.get("condition", "dejaview")
    specs = p.panels()
    results = {r.take_id: r for r in p.results()}
    rows = {r["take_id"]: r for r in p.take_rows()}
    takes = []
    for m in p.takes():
        row = rows.get(m.take_id, {})
        r = results.get(m.take_id)
        takes.append({
            "take_id": m.take_id,
            "keyframe_url": _url(p, m.keyframe_path),
            "video_url": f"/api/projects/{p.slug}/takes/{m.take_id}/video",
            "duration_s": m.duration_s,
            "panel_override": row.get("panel_override"),
            "kept": bool(row.get("kept")),
            "imported_at": row.get("imported_at"),
            "condition": row.get("condition"),
            "measurement": m.model_dump(mode="json"),
            "result": r.model_dump(mode="json") if r else None,
            "view": view_for(r, cond, m.take_id),
        })
    exports = sorted((p.dir / "exports").glob("*.otio"))
    return {
        "slug": p.slug, "name": meta.get("name", p.slug), "condition": cond, "tau": meta.get("tau", 0.8),
        "panels": [{**s.model_dump(mode="json"), "image_url": _url(p, s.image_path)} for s in specs],
        "takes": takes,
        "coverage": coverage(specs, list(results.values())),
        "exports": [{"name": e.name, "url": _url(p, str(e))} for e in exports],
    }


def _start_job(kind: str, fn, total: int) -> dict:
    jid = uuid.uuid4().hex[:10]
    job = {"id": jid, "kind": kind, "status": "running", "done": 0, "total": total, "message": "", "started": time.time()}
    JOBS[jid] = job

    def run():
        try:
            fn(job)
            job["status"] = "done"
        except Exception as e:  # surfaced to the UI
            job["status"], job["message"] = "error", f"{type(e).__name__}: {e}"
        job["finished"] = time.time()

    threading.Thread(target=run, daemon=True).start()
    return job


def _measure_and_store(p: Project, paths: list[Path], job: dict) -> None:
    cond = p.meta().get("condition", "dejaview")
    for path in paths:
        job["message"] = f"measuring {path.name}"
        with _LOCK:
            m = measure_take(path, take_id=path.stem, keyframe_dir=p.dir / "keyframes")
        p.put_take(m, condition=cond)
        p.log("take_imported", take_id=m.take_id, seconds=m.timings.get("total"))
        job["done"] += 1
    job["message"] = "matching and scoring"
    recheck(p)
    job["message"] = f"{len(paths)} take(s) checked"


def _read_panel(spec: ShotSpec) -> ShotSpec:
    try:
        from ..panels.reader import read_panel
    except ImportError:
        return spec
    with _LOCK:
        return read_panel(spec.image_path, spec.panel)


# ---------------------------------------------------------------- models
class NewProject(BaseModel):
    name: str


class Settings(BaseModel):
    condition: str | None = None
    tau: float | None = None


class PanelPatch(BaseModel):
    shot_size: ShotSize | None = None
    subject: SubjectPos | None = None
    focal_cell: tuple[int, int] | None = None
    move: Move | None = None
    duration_s: float | None = None
    notes: str | None = None
    clear: list[str] = []  # field names to set to null explicitly


class TypedPanel(BaseModel):
    panel: int | None = None
    shot_size: ShotSize | None = None
    subject: SubjectPos | None = None
    focal_cell: tuple[int, int] | None = None
    move: Move | None = None
    duration_s: float | None = None
    notes: str = ""


class FolderImport(BaseModel):
    folder: str


class TakePatch(BaseModel):
    panel_override: int | None = None
    clear_override: bool = False
    kept: bool | None = None


class Event(BaseModel):
    kind: str
    data: dict = {}


class AgentMsg(BaseModel):
    message: str


# ---------------------------------------------------------------- routes
@app.get("/api/health")
def health():
    ollama_ok = False
    try:
        import ollama

        ollama.list()
        ollama_ok = True
    except Exception:
        pass
    return {"ok": True, "ollama": ollama_ok, "web_built": WEB_DIST.exists()}


@app.get("/api/projects")
def list_projects():
    out = []
    for p in Project.list():
        m = p.meta()
        out.append({"slug": p.slug, "name": m.get("name", p.slug), "created": m.get("created"),
                    "condition": m.get("condition"), "n_panels": len(p.panels()), "n_takes": len(p.take_rows())})
    return out


@app.post("/api/projects")
def create_project(body: NewProject):
    p = Project.create(body.name)
    return state(p)


@app.get("/api/projects/{slug}")
def get_project(slug: str):
    return state(_project(slug))


@app.put("/api/projects/{slug}/settings")
def put_settings(slug: str, body: Settings):
    p = _project(slug)
    if body.condition is not None:
        if body.condition not in CONDITIONS:
            raise HTTPException(400, f"condition must be one of {CONDITIONS}")
        p.set_meta(condition=body.condition)
        p.log("condition", condition=body.condition)
    if body.tau is not None:
        p.set_meta(tau=float(body.tau))
        recheck(p)
    return state(p)


# ----- panels
@app.post("/api/projects/{slug}/panels")
async def upload_panels(slug: str, files: list[UploadFile] = File(...), read: bool = Form(True)):
    """Upload sketch images (in storyboard order). Returns a job; the VLM reads each panel."""
    p = _project(slug)
    start = p.next_panel_number()
    specs = []
    for i, f in enumerate(files):
        ext = Path(f.filename or "").suffix.lower() or ".jpg"
        if ext not in IMAGE_EXTS:
            raise HTTPException(400, f"{f.filename}: not an image")
        n = start + i
        dest = p.dir / "panels" / f"panel_{n:02d}{ext}"
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        if ext == ".heic":  # iPhone photos: OpenCV / the VLM need JPEG
            jpg = dest.with_suffix(".jpg")
            import subprocess

            r = subprocess.run(["sips", "-s", "format", "jpeg", str(dest), "--out", str(jpg)], capture_output=True)
            if r.returncode == 0:
                dest.unlink(missing_ok=True)
                dest = jpg
        spec = ShotSpec(panel=n, image_path=str(dest), source=SpecSource.TYPED)
        p.put_panel(spec)
        specs.append(spec)

    def work(job):
        for s in specs:
            if read:
                job["message"] = f"reading panel {s.panel}"
                p.put_panel(_read_panel(s))
            job["done"] += 1
        recheck(p)

    return _start_job("panels", work, len(specs))


@app.post("/api/projects/{slug}/panels/typed")
def add_typed_panel(slug: str, body: TypedPanel):
    p = _project(slug)
    n = body.panel or p.next_panel_number()
    spec = ShotSpec(**{**body.model_dump(), "panel": n, "source": SpecSource.TYPED})
    p.put_panel(spec)
    recheck(p)
    return state(p)


@app.put("/api/projects/{slug}/panels/{n}")
def edit_panel(slug: str, n: int, body: PanelPatch):
    p = _project(slug)
    spec = p.panel(n)
    if spec is None:
        raise HTTPException(404, f"no panel {n}")
    patch = {k: v for k, v in body.model_dump(exclude={"clear"}).items() if v is not None}
    for k in body.clear:
        if k in ShotSpec.model_fields and k not in ("panel", "source", "image_path"):
            patch[k] = None
    new = ShotSpec(**{**spec.model_dump(), **patch, "source": SpecSource.EDITED})
    p.put_panel(new)
    p.log("panel_edited", panel=n, patch={k: str(v) for k, v in patch.items()})
    recheck(p)
    return state(p)


@app.delete("/api/projects/{slug}/panels/{n}")
def delete_panel(slug: str, n: int):
    p = _project(slug)
    p.delete_panel(n)
    recheck(p)
    return state(p)


@app.post("/api/projects/{slug}/panels/{n}/read")
def reread_panel(slug: str, n: int):
    p = _project(slug)
    spec = p.panel(n)
    if spec is None or not spec.image_path:
        raise HTTPException(404, f"no panel image for panel {n}")
    def work(job):
        job["message"] = f"reading panel {n}"
        p.put_panel(_read_panel(spec))
        job["done"] = 1
        recheck(p)

    return _start_job("read_panel", work, 1)


# ----- takes
@app.post("/api/projects/{slug}/import")
def import_folder(slug: str, body: FolderImport):
    """Batch-import every video in a folder on this machine (only new take ids are measured)."""
    p = _project(slug)
    folder = Path(body.folder).expanduser()
    if not folder.is_dir():
        raise HTTPException(400, f"not a folder: {folder}")
    paths = [f for f in list_media(folder, VIDEO_EXTS) if not p.has_take(f.stem)]
    return _start_job("import", lambda job: _measure_and_store(p, paths, job), len(paths))


@app.post("/api/projects/{slug}/takes")
async def upload_takes(slug: str, files: list[UploadFile] = File(...)):
    """Upload videos (e.g. from a phone browser)."""
    p = _project(slug)
    paths = []
    for f in files:
        ext = Path(f.filename or "").suffix.lower()
        if ext not in VIDEO_EXTS:
            raise HTTPException(400, f"{f.filename}: not a video")
        dest = p.dir / "takes" / Path(f.filename).name
        with dest.open("wb") as out:
            shutil.copyfileobj(f.file, out)
        paths.append(dest)
    return _start_job("upload", lambda job: _measure_and_store(p, paths, job), len(paths))


@app.put("/api/projects/{slug}/takes/{take_id}")
def patch_take(slug: str, take_id: str, body: TakePatch):
    p = _project(slug)
    if not p.has_take(take_id):
        raise HTTPException(404, f"no take {take_id}")
    if body.clear_override:
        p.set_take(take_id, panel_override=None)
    elif body.panel_override is not None:
        p.set_take(take_id, panel_override=body.panel_override)
    if body.kept is not None:
        p.set_take(take_id, kept=body.kept)
        p.log("keep_it", take_id=take_id, kept=body.kept)
    recheck(p)
    return state(p)


@app.delete("/api/projects/{slug}/takes/{take_id}")
def delete_take(slug: str, take_id: str):
    p = _project(slug)
    p.delete_take(take_id)
    recheck(p)
    return state(p)


@app.get("/api/projects/{slug}/takes/{take_id}/video")
def take_video(slug: str, take_id: str):
    p = _project(slug)
    m = next((t for t in p.takes() if t.take_id == take_id), None)
    if m is None or not Path(m.path).exists():
        raise HTTPException(404)
    return FileResponse(m.path)


@app.post("/api/projects/{slug}/check")
def run_check(slug: str):
    p = _project(slug)
    recheck(p)
    return state(p)


# ----- export / agent / events
@app.post("/api/projects/{slug}/export")
def export(slug: str):
    from ..edit.otio_export import export_otio

    p = _project(slug)
    out = p.dir / "exports" / f"{p.slug}_{time.strftime('%Y%m%d-%H%M%S')}.otio"
    export_otio(p.panels(), p.takes(), p.results(), out, name=p.meta().get("name", p.slug))
    p.log("export", path=str(out))
    return {"path": str(out), "url": _url(p, str(out))}


@app.post("/api/projects/{slug}/resolve")
def send_to_resolve(slug: str):
    """Export, then try to build the timeline live in Resolve; otherwise return a console snippet."""
    from ..edit.resolve_api import build_in_resolve, console_snippet

    out = export(slug)
    try:
        name = build_in_resolve(out["path"])
        return {**out, "ok": True, "timeline": name, "snippet": None, "message": f"Timeline '{name}' built in Resolve"}
    except Exception as e:
        return {**out, "ok": False, "timeline": None, "snippet": console_snippet(out["path"]),
                "message": f"{e}. Import the .otio (File → Import → Timeline) or paste the snippet in "
                           "Workspace → Console (Py3)."}


@app.post("/api/projects/{slug}/agent")
def agent(slug: str, body: AgentMsg):
    p = _project(slug)
    try:
        from ..agents.editing import run_editing_agent
    except ImportError:
        raise HTTPException(501, "editing agent not available")
    # No outer lock: the agent's tools call recheck(), which takes _LOCK itself
    # (holding it here deadlocked and stalled imports during long LLM runs).
    return run_editing_agent(p, body.message)


@app.post("/api/projects/{slug}/events")
def log_event(slug: str, body: Event):
    p = _project(slug)
    p.log(body.kind, **body.data)
    return {"ok": True}


@app.get("/api/projects/{slug}/events")
def get_events(slug: str):
    return _project(slug).events()


@app.get("/api/jobs/{jid}")
def job(jid: str):
    if jid not in JOBS:
        raise HTTPException(404)
    return JOBS[jid]


@app.get("/files/{slug}/{path:path}")
def files(slug: str, path: str):
    p = _project(slug)
    f = (p.dir / path).resolve()
    if not f.is_relative_to(p.dir.resolve()) or not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


if WEB_DIST.exists():
    app.mount("/", StaticFiles(directory=WEB_DIST, html=True), name="web")
