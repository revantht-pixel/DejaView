"""Optional live timeline build in DaVinci Resolve (timeboxed feature).

Strategy: export the OTIO rough cut as usual, then ask Resolve to import it via
``MediaPool.ImportTimelineFromFile``, so both paths produce the same edit.

External scripting needs Resolve running with Preferences → System → General →
"External scripting using" = Local (it may be Studio-only on some versions). When
that is unavailable, ``console_snippet`` gives a few lines to paste into
Workspace → Console (Py3), which works in the free edition.
"""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path

MAC_MODULES = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Developer/Scripting/Modules"
MAC_LIB = "/Applications/DaVinci Resolve/DaVinci Resolve.app/Contents/Libraries/Fusion/fusionscript.so"


def _resolve():
    os.environ.setdefault("RESOLVE_SCRIPT_API", str(Path(MAC_MODULES).parent))
    os.environ.setdefault("RESOLVE_SCRIPT_LIB", MAC_LIB)
    if MAC_MODULES not in sys.path:
        sys.path.append(MAC_MODULES)
    if importlib.util.find_spec("DaVinciResolveScript") is None:
        raise RuntimeError("DaVinci Resolve scripting module not found")
    import DaVinciResolveScript as dvr  # type: ignore

    r = dvr.scriptapp("Resolve")
    if r is None:
        raise RuntimeError("Resolve is not running or external scripting is disabled "
                           "(Preferences → System → General → External scripting using: Local)")
    return r


def build_in_resolve(otio_path: str | Path, timeline_name: str | None = None) -> str:
    """Import the .otio into the current Resolve project; returns the timeline name."""
    otio_path = str(Path(otio_path).resolve())
    r = _resolve()
    project = r.GetProjectManager().GetCurrentProject()
    if project is None:
        raise RuntimeError("open a project in Resolve first")
    name = timeline_name or Path(otio_path).stem
    tl = project.GetMediaPool().ImportTimelineFromFile(otio_path, {"timelineName": name, "importSourceClips": True})
    if not tl:
        raise RuntimeError("Resolve refused the timeline import")
    project.SetCurrentTimeline(tl)
    r.OpenPage("edit")
    return tl.GetName()


def console_snippet(otio_path: str | Path, timeline_name: str = "Deja View rough cut") -> str:
    """Python to paste into Resolve's Console (Py3) – works without external scripting."""
    p = str(Path(otio_path).resolve())
    return (
        "pm = resolve.GetProjectManager(); proj = pm.GetCurrentProject()\n"
        f"tl = proj.GetMediaPool().ImportTimelineFromFile({p!r}, "
        f"{{'timelineName': {timeline_name!r}, 'importSourceClips': True}})\n"
        "proj.SetCurrentTimeline(tl); resolve.OpenPage('edit')\n"
    )
