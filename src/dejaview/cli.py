"""Command line.

    dejaview check PANELS TAKES [--out results.json]   PANELS: folder of sketches or specs.json
    dejaview demo OUT_DIR                               synthetic mini project with planted errors
    dejaview serve [--port 8000]                        FastAPI + React on 0.0.0.0
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import typer

from .spec import Move, ShotSize, ShotSpec, SpecSource
from .video import IMAGE_EXTS, VIDEO_EXTS, list_media

app = typer.Typer(add_completion=False, help="Déjà View: check takes against storyboard panels.")

STATUS_COLOR = {"pass": typer.colors.GREEN, "kept": typer.colors.CYAN, "uncertain": typer.colors.YELLOW,
                "fail": typer.colors.RED}


def load_specs(panels: Path, read_with_vlm: bool = True) -> list[ShotSpec]:
    if panels.is_file() and panels.suffix == ".json":
        data = json.loads(panels.read_text())
        return [ShotSpec.model_validate(d) for d in (data["panels"] if isinstance(data, dict) else data)]
    imgs = list_media(panels, IMAGE_EXTS)
    typed = panels / "specs.json"
    if typed.exists():
        specs = load_specs(typed)
        for s, img in zip(specs, imgs):
            s.image_path = s.image_path or str(img)
        return specs
    if not read_with_vlm:
        return [ShotSpec(panel=i, image_path=str(p)) for i, p in enumerate(imgs, 1)]
    from .panels.reader import read_panels

    return read_panels([str(p) for p in imgs])


@app.command("check")
def check_cmd(
    panels: Path = typer.Argument(..., help="folder of panel images (optionally with specs.json) or a specs .json"),
    takes: Path = typer.Argument(..., help="folder of video takes"),
    out: Path = typer.Option(None, help="write results JSON here"),
    keyframes: Path = typer.Option(None, help="folder for keyframes (default: <takes>/.dejaview)"),
    no_llm: bool = typer.Option(False, help="no VLM tie-break / LLM rewording"),
    no_clip: bool = typer.Option(False, help="skip CLIP similarity"),
    tau: float = typer.Option(0.8),
):
    """Measure every take, match it to a panel, and print a diff + fix."""
    import os

    if no_llm:
        os.environ["DEJAVIEW_NO_LLM"] = "1"
    from .measure import measure_take
    from .pipeline import CheckOptions, check, coverage

    t0 = time.perf_counter()
    specs = load_specs(panels, read_with_vlm=not no_llm)
    t_read = time.perf_counter() - t0
    kd = keyframes or (takes / ".dejaview")
    paths = list_media(takes, VIDEO_EXTS)
    ms = []
    for p in paths:
        m = measure_take(p, keyframe_dir=kd)
        ms.append(m)
        typer.echo(f"  measured {p.name:24s} {m.timings['total']:.2f}s", err=True)
    results, assigns, timings = check(specs, ms, CheckOptions(tau=tau, use_clip=not no_clip,
                                                                vlm_tiebreak=not no_llm, phrase=not no_llm))
    total = time.perf_counter() - t0
    for r in sorted(results, key=lambda r: (r.panel or 0, r.take_id)):
        typer.echo("")
        for line in r.diff:
            color = None
            if line.startswith("@@"):
                color = STATUS_COLOR.get(r.status)
            elif line.startswith("-"):
                color = typer.colors.RED
            elif line.startswith("+"):
                color = typer.colors.GREEN
            elif line.startswith("?"):
                color = typer.colors.YELLOW
            typer.secho(line, fg=color)
        if r.fix:
            typer.secho(f"  → {r.fix_phrased or r.fix}", bold=True)
    typer.echo("\nCoverage:")
    for c in coverage(specs, results):
        mark = "✓" if c["covered"] else "✗"
        typer.echo(f"  {mark} panel {c['panel']}: {c['best_status']:9s} best={c['best_take']} ({c['n_takes']} takes)")
    per_take = sum(m.timings["total"] for m in ms) / max(1, len(ms))
    typer.echo(f"\n{len(ms)} takes · {per_take:.2f} s/take measuring · panel reading {t_read:.1f}s · "
               f"match/score/phrase {sum(timings.values()):.1f}s · total {total:.1f}s")
    if out:
        out.write_text(json.dumps({
            "panels": [s.model_dump(mode="json") for s in specs],
            "measurements": [m.model_dump(mode="json") for m in ms],
            "results": [r.model_dump(mode="json") for r in results],
            "timings": {"total_s": total, "per_take_s": per_take, "read_panels_s": t_read, **timings},
        }, indent=2))
        typer.echo(f"wrote {out}")


@app.command("demo")
def demo_cmd(out_dir: Path = typer.Argument(Path("data/demo"))):
    """Synthetic mini project: 3 panels, 7 takes, with planted errors."""
    from .synth import ClipSpec, make_clip, make_still

    panels_dir, takes_dir = out_dir / "panels", out_dir / "takes"
    panels_dir.mkdir(parents=True, exist_ok=True)
    takes_dir.mkdir(parents=True, exist_ok=True)
    specs = [
        ShotSpec(panel=1, shot_size=ShotSize.LS, subject="left_third", move=Move.STATIC, duration_s=3,
                 notes="wide · hold 3s", source=SpecSource.TYPED),
        ShotSpec(panel=2, shot_size=ShotSize.MS, subject="right_third", move=Move.PUSH_IN, duration_s=4,
                 notes="push in · 4s", source=SpecSource.TYPED),
        ShotSpec(panel=3, shot_size=ShotSize.CU, subject="center", move=Move.STATIC, duration_s=2.5,
                 notes="CU · 2.5s", source=SpecSource.TYPED),
    ]
    truth = {1: ClipSpec(shot_size=ShotSize.LS, subject_x=1 / 3, duration_s=3, seed=1),
             2: ClipSpec(shot_size=ShotSize.MS, subject_x=2 / 3, move=Move.PUSH_IN, move_amount=0.25, duration_s=4, seed=2),
             3: ClipSpec(shot_size=ShotSize.CU, subject_x=0.5, duration_s=2.5, seed=3)}
    for s in specs:
        s.image_path = str(make_still(truth[s.panel], panels_dir / f"panel_{s.panel:02d}.jpg"))
    (panels_dir / "specs.json").write_text(json.dumps([s.model_dump(mode="json") for s in specs], indent=2))
    takes = [
        ("01_P1_centered", ClipSpec(shot_size=ShotSize.LS, subject_x=0.5, duration_s=3, seed=1)),  # wrong position
        ("02_P1_good", ClipSpec(shot_size=ShotSize.LS, subject_x=1 / 3, duration_s=3.2, seed=1)),
        ("03_P2_no_push", ClipSpec(shot_size=ShotSize.MS, subject_x=2 / 3, duration_s=4, seed=2)),  # missing move
        ("04_P2_short_wide", ClipSpec(shot_size=ShotSize.LS, subject_x=2 / 3, move=Move.PUSH_IN, move_amount=0.25,
                                      duration_s=2.2, seed=2)),  # too wide + too short
        ("05_P2_good", ClipSpec(shot_size=ShotSize.MS, subject_x=2 / 3, move=Move.PUSH_IN, move_amount=0.25,
                                duration_s=4.2, seed=2)),
        ("06_P3_short", ClipSpec(shot_size=ShotSize.CU, subject_x=0.5, duration_s=1.2, seed=3)),  # too short
        ("07_P3_good", ClipSpec(shot_size=ShotSize.CU, subject_x=0.5, duration_s=2.8, seed=3)),
    ]
    for name, c in takes:
        make_clip(c, takes_dir / f"{name}.mp4")
    typer.echo(f"demo project in {out_dir}: dejaview check {panels_dir} {takes_dir}")


@app.command("serve")
def serve_cmd(host: str = "0.0.0.0", port: int = 8000, reload: bool = False):
    """Run the API + web app (open http://<this-mac>.local:PORT on a phone)."""
    import socket

    import uvicorn

    try:
        ip = socket.gethostbyname(socket.gethostname())
    except OSError:
        ip = "localhost"
    typer.echo(f"Déjà View on http://{ip}:{port}  (and http://localhost:{port})")
    uvicorn.run("dejaview.api.app:app", host=host, port=port, reload=reload)


def main():
    app()


if __name__ == "__main__":
    main()
