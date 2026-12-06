"""SQLite + project folder.

    data/projects/<slug>/
        project.db         one DB per project (easy to copy / archive for eval)
        panels/            uploaded sketch images
        takes/             uploaded videos (folder imports are referenced in place)
        keyframes/         one jpg per take
        exports/           .otio rough cuts
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from .spec import ShotSpec, TakeMeasurement, TakeResult

DATA_DIR = Path(os.environ.get("DEJAVIEW_DATA", Path(__file__).resolve().parents[2] / "data"))
PROJECTS_DIR = DATA_DIR / "projects"
CONDITIONS = ("none", "generic", "dejaview")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS panels (panel INTEGER PRIMARY KEY, spec TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS takes (
    take_id TEXT PRIMARY KEY, path TEXT NOT NULL, measurement TEXT,
    panel_override INTEGER, kept INTEGER DEFAULT 0, imported_at REAL, condition TEXT);
CREATE TABLE IF NOT EXISTS results (take_id TEXT PRIMARY KEY, result TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, kind TEXT, payload TEXT);
"""


def slugify(name: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "-", name.strip().lower()).strip("-")
    return s or f"project-{int(time.time())}"


class Project:
    def __init__(self, slug: str, root: Path | None = None):
        self.slug = slug
        self.dir = (root or PROJECTS_DIR) / slug
        for sub in ("panels", "takes", "keyframes", "exports"):
            (self.dir / sub).mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "project.db"
        with self._db() as db:
            db.executescript(SCHEMA)

    # ---------- plumbing ----------
    @contextmanager
    def _db(self):
        con = sqlite3.connect(self.db_path, timeout=30)
        con.row_factory = sqlite3.Row
        try:
            yield con
            con.commit()
        finally:
            con.close()

    @classmethod
    def create(cls, name: str, root: Path | None = None) -> "Project":
        slug = slugify(name)
        base = root or PROJECTS_DIR
        i = 2
        while (base / slug).exists():
            slug = f"{slugify(name)}-{i}"
            i += 1
        p = cls(slug, root)
        p.set_meta(name=name, created=time.time(), condition="dejaview", tau=0.8)
        return p

    @classmethod
    def list(cls, root: Path | None = None) -> list["Project"]:
        base = root or PROJECTS_DIR
        if not base.exists():
            return []
        return [cls(d.name, root) for d in sorted(base.iterdir()) if (d / "project.db").exists()]

    @classmethod
    def exists(cls, slug: str, root: Path | None = None) -> bool:
        return ((root or PROJECTS_DIR) / slug / "project.db").exists()

    # ---------- meta ----------
    def set_meta(self, **kv) -> None:
        with self._db() as db:
            for k, v in kv.items():
                db.execute("INSERT OR REPLACE INTO meta VALUES (?, ?)", (k, json.dumps(v)))

    def meta(self) -> dict:
        with self._db() as db:
            return {r["key"]: json.loads(r["value"]) for r in db.execute("SELECT * FROM meta")}

    # ---------- panels ----------
    def put_panel(self, spec: ShotSpec) -> None:
        with self._db() as db:
            db.execute("INSERT OR REPLACE INTO panels VALUES (?, ?)", (spec.panel, spec.model_dump_json()))

    def panels(self) -> list[ShotSpec]:
        with self._db() as db:
            return [ShotSpec.model_validate_json(r["spec"]) for r in db.execute("SELECT spec FROM panels ORDER BY panel")]

    def panel(self, n: int) -> ShotSpec | None:
        with self._db() as db:
            r = db.execute("SELECT spec FROM panels WHERE panel=?", (n,)).fetchone()
        return ShotSpec.model_validate_json(r["spec"]) if r else None

    def delete_panel(self, n: int) -> None:
        with self._db() as db:
            db.execute("DELETE FROM panels WHERE panel=?", (n,))

    def next_panel_number(self) -> int:
        with self._db() as db:
            r = db.execute("SELECT MAX(panel) AS m FROM panels").fetchone()
        return (r["m"] or 0) + 1

    # ---------- takes ----------
    def put_take(self, m: TakeMeasurement, condition: str | None = None) -> None:
        with self._db() as db:
            old = db.execute("SELECT panel_override, kept, imported_at, condition FROM takes WHERE take_id=?",
                             (m.take_id,)).fetchone()
            db.execute("INSERT OR REPLACE INTO takes VALUES (?, ?, ?, ?, ?, ?, ?)", (
                m.take_id, m.path, m.model_dump_json(),
                old["panel_override"] if old else None, old["kept"] if old else 0,
                old["imported_at"] if old else time.time(),
                (old["condition"] if old else None) or condition))

    def has_take(self, take_id: str) -> bool:
        with self._db() as db:
            return db.execute("SELECT 1 FROM takes WHERE take_id=?", (take_id,)).fetchone() is not None

    def takes(self) -> list[TakeMeasurement]:
        with self._db() as db:
            rows = db.execute("SELECT measurement FROM takes WHERE measurement IS NOT NULL ORDER BY imported_at, take_id")
            return [TakeMeasurement.model_validate_json(r["measurement"]) for r in rows]

    def take_rows(self) -> list[dict]:
        with self._db() as db:
            return [dict(r) for r in db.execute("SELECT take_id, path, panel_override, kept, imported_at, condition "
                                                "FROM takes ORDER BY imported_at, take_id")]

    def set_take(self, take_id: str, panel_override: int | None = ..., kept: bool | None = None) -> None:
        with self._db() as db:
            if panel_override is not ...:
                db.execute("UPDATE takes SET panel_override=? WHERE take_id=?", (panel_override, take_id))
            if kept is not None:
                db.execute("UPDATE takes SET kept=? WHERE take_id=?", (int(kept), take_id))

    def delete_take(self, take_id: str) -> None:
        with self._db() as db:
            db.execute("DELETE FROM takes WHERE take_id=?", (take_id,))
            db.execute("DELETE FROM results WHERE take_id=?", (take_id,))

    def overrides(self) -> dict[str, int]:
        return {r["take_id"]: r["panel_override"] for r in self.take_rows() if r["panel_override"] is not None}

    def kept(self) -> set[str]:
        return {r["take_id"] for r in self.take_rows() if r["kept"]}

    # ---------- results ----------
    def put_results(self, results: list[TakeResult]) -> None:
        with self._db() as db:
            db.execute("DELETE FROM results")
            db.executemany("INSERT INTO results VALUES (?, ?)", [(r.take_id, r.model_dump_json()) for r in results])

    def results(self) -> list[TakeResult]:
        with self._db() as db:
            return [TakeResult.model_validate_json(r["result"]) for r in db.execute("SELECT result FROM results")]

    # ---------- events (pilot log) ----------
    def log(self, kind: str, **payload) -> None:
        with self._db() as db:
            db.execute("INSERT INTO events (ts, kind, payload) VALUES (?, ?, ?)",
                       (time.time(), kind, json.dumps(payload, default=str)))

    def events(self) -> list[dict]:
        with self._db() as db:
            return [{"ts": r["ts"], "kind": r["kind"], **json.loads(r["payload"])}
                    for r in db.execute("SELECT * FROM events ORDER BY id")]
