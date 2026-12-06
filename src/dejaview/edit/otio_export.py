"""Rough cut as an OpenTimelineIO timeline (imports into free DaVinci Resolve).

For each panel, in storyboard order, place the best take (kept > pass > uncertain,
then highest match). A panel with no usable take becomes a gap of its planned
duration with a red marker, so the hole is visible in the edit.
"""

from __future__ import annotations

from pathlib import Path

import opentimelineio as otio

from ..pipeline import coverage
from ..spec import ShotSpec, TakeMeasurement, TakeResult

USABLE = {"kept", "pass", "uncertain"}


def _rate(fps: float) -> float:
    for std in (23.976, 24.0, 25.0, 29.97, 30.0, 50.0, 59.94, 60.0):
        if abs(fps - std) < 0.02:
            return std
    return round(fps, 3) or 30.0


def build_timeline(specs: list[ShotSpec], takes: list[TakeMeasurement], results: list[TakeResult],
                   name: str = "Déjà View rough cut", include_uncertain: bool = True,
                   trim_to_plan: bool = False) -> otio.schema.Timeline:
    by_take = {t.take_id: t for t in takes}
    res_by = {r.take_id: r for r in results}
    cov = coverage(specs, results)
    first = next((by_take[c["best_take"]] for c in cov if c["best_take"] in by_take), None)
    rate = _rate(first.fps) if first else 30.0

    tl = otio.schema.Timeline(name=name)
    tl.global_start_time = otio.opentime.RationalTime(0, rate)
    track = otio.schema.Track(name="V1", kind=otio.schema.TrackKind.Video)
    tl.tracks.append(track)

    specs_by = {s.panel: s for s in specs}
    for c in cov:
        spec = specs_by[c["panel"]]
        take = by_take.get(c["best_take"]) if c["best_take"] else None
        ok = take is not None and (c["best_status"] in USABLE) and (include_uncertain or c["best_status"] != "uncertain")
        if ok:
            r = res_by[take.take_id]
            trate = _rate(take.fps)
            dur = take.duration_s
            if trim_to_plan and spec.duration_s:
                dur = min(dur, spec.duration_s)
            ref = otio.schema.ExternalReference(
                target_url=Path(take.path).resolve().as_uri(),
                available_range=otio.opentime.TimeRange(
                    otio.opentime.RationalTime(0, trate),
                    otio.opentime.RationalTime(round(take.duration_s * trate), trate)),
            )
            clip = otio.schema.Clip(
                name=f"P{spec.panel:02d} {take.take_id}", media_reference=ref,
                source_range=otio.opentime.TimeRange(
                    otio.opentime.RationalTime(0, trate),
                    otio.opentime.RationalTime(round(dur * trate), trate)),
            )
            clip.metadata["dejaview"] = {"panel": spec.panel, "status": r.status, "match": r.match,
                                         "notes": spec.notes}
            color = otio.schema.MarkerColor.GREEN if r.status in ("pass", "kept") else otio.schema.MarkerColor.YELLOW
            clip.markers.append(otio.schema.Marker(
                name=f"Panel {spec.panel} · {r.status} · match {r.match:.2f}",
                marked_range=otio.opentime.TimeRange(otio.opentime.RationalTime(0, trate),
                                                     otio.opentime.RationalTime(1, trate)),
                color=color))
            track.append(clip)
        else:
            dur = spec.duration_s or 3.0
            gap = otio.schema.Gap(source_range=otio.opentime.TimeRange(
                otio.opentime.RationalTime(0, rate), otio.opentime.RationalTime(round(dur * rate), rate)))
            gap.markers.append(otio.schema.Marker(
                name=f"MISSING panel {spec.panel}: {spec.notes or 'no passing take'}",
                marked_range=otio.opentime.TimeRange(otio.opentime.RationalTime(0, rate),
                                                     otio.opentime.RationalTime(1, rate)),
                color=otio.schema.MarkerColor.RED))
            track.append(gap)
    return tl


def export_otio(specs, takes, results, out_path: str | Path, **kw) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tl = build_timeline(specs, takes, results, **kw)
    otio.adapters.write_to_file(tl, str(out_path))
    return out_path
