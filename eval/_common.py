"""Shared helpers for the evaluation scripts (label I/O, value normalisation, Cohen's kappa,
effect sizes, markdown tables). Imported by the scripts in this folder as ``_common``.

Nothing here touches the core package's behaviour; it only reads its types.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EVAL_DIR = ROOT / "eval"
OUT_DIR = EVAL_DIR / "out"
SEED = 0

# make `import dejaview` work even when the package is not installed in editable mode
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

SIZES = ["ECU", "CU", "MCU", "MS", "MLS", "LS", "ELS"]
SUBJECTS = ["left_third", "center", "right_third"]
CELLS = [f"{c},{r}" for r in range(3) for c in range(3)]
MOVES = ["static", "pan_left", "pan_right", "tilt_up", "tilt_down", "push_in", "pull_out"]
YESNO = ["yes", "no"]
VERDICTS = ["pass", "fail"]
NONE = "none"  # system produced no value (e.g. no person found)

#: Label-sheet columns, in order.
LABEL_COLUMNS = ["take_id", "labeler", "video", "keyframe", "panel", "shot_size", "subject",
                 "focal_cell", "move", "duration_ok", "verdict", "notes"]
#: Fields compared between raters / system, in report order.
FIELDS = ["panel", "shot_size", "subject", "focal_cell", "move", "duration_ok", "verdict"]
#: A take is "long enough" when actual >= DURATION_OK_RATIO * planned (system side). Labelers are
#: told "at least as long as planned, give or take a fraction of a second".
DURATION_OK_RATIO = 0.9


# --------------------------------------------------------------------------- normalisation

def _blank(v) -> bool:
    return v is None or (isinstance(v, float) and math.isnan(v)) or str(v).strip() in ("", "-", "?", "n/a", "na")


def norm(field: str, v) -> str | None:
    """Canonical string for a label / system value, or None if blank / unparseable."""
    if _blank(v):
        return None
    s = str(v).strip()
    lo = s.lower().replace("-", "_").replace(" ", "_")
    if field == "panel":
        try:
            return str(int(float(s)))
        except ValueError:
            return None
    if field == "shot_size":
        u = s.upper().replace(" ", "")
        u = {"XCU": "ECU", "BCU": "ECU", "WS": "LS", "FS": "LS", "EWS": "ELS", "XLS": "ELS", "XWS": "ELS"}.get(u, u)
        return u if u in SIZES else (NONE if lo == NONE else None)
    if field == "subject":
        lo = {"left": "left_third", "l": "left_third", "right": "right_third", "r": "right_third",
              "centre": "center", "c": "center", "middle": "center", "centered": "center"}.get(lo, lo)
        return lo if lo in SUBJECTS else (NONE if lo == NONE else None)
    if field == "focal_cell":
        digits = [ch for ch in s if ch.isdigit()]
        if len(digits) == 2 and all(0 <= int(d) <= 2 for d in digits):
            return f"{digits[0]},{digits[1]}"
        return NONE if lo == NONE else None
    if field == "move":
        lo = {"push": "push_in", "pushin": "push_in", "dolly_in": "push_in", "zoom_in": "push_in",
              "pull": "pull_out", "pullout": "pull_out", "dolly_out": "pull_out", "zoom_out": "pull_out",
              "none": "static", "still": "static", "locked": "static"}.get(lo, lo)
        return lo if lo in MOVES else None
    if field == "duration_ok":
        if lo in ("yes", "y", "true", "1", "ok"):
            return "yes"
        if lo in ("no", "n", "false", "0", "short", "too_short"):
            return "no"
        return None
    if field == "verdict":
        if lo in ("pass", "accept", "yes", "y", "ok", "good", "kept", "keep"):
            return "pass"
        if lo in ("fail", "reject", "no", "n", "bad"):
            return "fail"
        if lo == "uncertain":
            return "uncertain"
        return None
    return lo


# --------------------------------------------------------------------------- labels

def read_labels(path: str | os.PathLike) -> dict[str, dict]:
    """take_id -> {field: canonical value or None, 'labeler': str, 'notes': str}."""
    out: dict[str, dict] = {}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if not (r.get("take_id") or "").startswith("#")]
    for r in rows:
        tid = (r.get("take_id") or "").strip()
        if not tid:
            continue
        out[tid] = {k: norm(k, r.get(k)) for k in FIELDS}
        out[tid]["labeler"] = (r.get("labeler") or Path(path).stem).strip()
        out[tid]["notes"] = (r.get("notes") or "").strip()
    return out


def consensus(label_sets: Sequence[dict[str, dict]]) -> dict[str, dict]:
    """Per take and field: the shared value if every labeler gave the same non-blank value, else None."""
    if len(label_sets) == 1:
        return {t: dict(v) for t, v in label_sets[0].items()}
    ids = set(label_sets[0]).intersection(*label_sets[1:])
    out = {}
    for t in sorted(ids):
        row = {}
        for f in FIELDS:
            vals = [ls[t].get(f) for ls in label_sets]
            row[f] = vals[0] if (vals[0] is not None and all(v == vals[0] for v in vals)) else None
        out[t] = row
    return out


def write_labels(path: str | os.PathLike, rows: Iterable[dict]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in LABEL_COLUMNS})
    return path


# --------------------------------------------------------------------------- system values

def system_values(m, r) -> dict[str, str | None]:
    """What the system says about a take, in label vocabulary.

    ``m`` is a TakeMeasurement (or None), ``r`` the TakeResult (or None). Field values come from
    the measurement (what the take *is*); panel / duration_ok / verdict come from the result.
    """
    out: dict[str, str | None] = {f: None for f in FIELDS}
    if m is not None:
        out["shot_size"] = m.shot_size.value if m.shot_size is not None else NONE
        out["subject"] = m.subject.value if m.subject is not None else NONE
        out["focal_cell"] = f"{m.focal_cell[0]},{m.focal_cell[1]}" if m.focal_cell is not None else NONE
        out["move"] = m.move.value if m.move is not None else NONE
    if r is not None:
        out["panel"] = str(r.panel) if r.panel is not None else None
        d = next((s for s in r.fields if s.field.value == "duration_s"), None)
        if d is not None:
            out["duration_ok"] = "yes" if d.score >= DURATION_OK_RATIO else "no"
        out["verdict"] = {"pass": "pass", "kept": "pass", "fail": "fail", "uncertain": "uncertain"}[r.status]
    return out


def load_system(project: str | None = None, results_json: str | None = None, root: str | None = None,
                fresh: bool = True):
    """(specs, measurements by id, results by id, info) from a project DB or a CLI results JSON.

    With ``fresh`` (project mode), the stored measurements are re-checked automatically with no manual
    overrides and no "keep it" marks, so the numbers reflect the system's own judgement.
    """
    from dejaview.spec import ShotSpec, TakeMeasurement, TakeResult

    info: dict = {}
    if results_json:
        data = json.loads(Path(results_json).read_text())
        specs = [ShotSpec.model_validate(d) for d in data.get("panels", [])]
        ms = {d["take_id"]: TakeMeasurement.model_validate(d) for d in data.get("measurements", [])}
        rs = {d["take_id"]: TakeResult.model_validate(d) for d in data.get("results", [])}
        info["source"] = str(results_json)
        return specs, ms, rs, info
    if not project:
        raise SystemExit("give --project SLUG or --results results.json")
    from dejaview.store import Project

    p = Project(project, Path(root) if root else None)
    specs = p.panels()
    takes = p.takes()
    ms = {m.take_id: m for m in takes}
    info.update(source=f"project:{project}", n_overrides=len(p.overrides()), n_kept=len(p.kept()))
    if fresh:
        from dejaview.pipeline import CheckOptions, check

        res, _, _ = check(specs, takes, CheckOptions(phrase=False))
        info["results"] = "fresh automatic check (no overrides / keep-it)"
    else:
        res = p.results()
        info["results"] = "stored results (include manual overrides / keep-it)"
    return specs, ms, {r.take_id: r for r in res}, info


# --------------------------------------------------------------------------- agreement

def cohen_kappa(a: Sequence, b: Sequence, labels: Sequence | None = None,
                weights: str | None = None) -> float | None:
    """Cohen's kappa between two raters; ``weights`` in (None, 'linear', 'quadratic').

    ``labels`` fixes the category order (needed for weighted kappa on an ordinal scale).
    Returns None when kappa is undefined (no items, or chance agreement is already perfect,
    e.g. both raters used one and the same category).
    """
    if len(a) != len(b):
        raise ValueError("rater sequences differ in length")
    n = len(a)
    if n == 0:
        return None
    cats = list(labels) if labels is not None else sorted(set(a) | set(b), key=str)
    idx = {c: i for i, c in enumerate(cats)}
    if any(x not in idx for x in a) or any(x not in idx for x in b):
        raise ValueError("value outside labels")
    k = len(cats)
    O = np.zeros((k, k))
    for x, y in zip(a, b):
        O[idx[x], idx[y]] += 1
    E = np.outer(O.sum(1), O.sum(0)) / n
    i, j = np.indices((k, k))
    if weights is None:
        W = (i != j).astype(float)
    elif weights == "linear":
        W = np.abs(i - j) / max(1, k - 1)
    elif weights == "quadratic":
        W = ((i - j) / max(1, k - 1)) ** 2
    else:
        raise ValueError(weights)
    denom = float((W * E).sum())
    if denom <= 1e-12:
        return None
    return float(1.0 - (W * O).sum() / denom)


def bootstrap_ci(a: Sequence, b: Sequence, stat, n_boot: int = 1000, seed: int = SEED,
                 alpha: float = 0.05) -> tuple[float, float] | None:
    """Percentile bootstrap CI of ``stat(a, b)`` over items (skips resamples where stat is undefined)."""
    n = len(a)
    if n < 3:
        return None
    rng = np.random.default_rng(seed)
    a, b = list(a), list(b)
    vals = []
    for _ in range(n_boot):
        ix = rng.integers(0, n, n)
        v = stat([a[k] for k in ix], [b[k] for k in ix])
        if v is not None:
            vals.append(v)
    if len(vals) < n_boot // 2:
        return None
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def agreement(pairs: list[tuple[str, str]], labels: Sequence | None = None, weights: str | None = None,
              ci: bool = True) -> dict:
    """n, raw accuracy, kappa (+ 95% bootstrap CI) for a list of (rater1, rater2) values."""
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    n = len(pairs)
    out = {"n": n, "acc": (sum(x == y for x, y in pairs) / n) if n else None,
           "kappa": None, "ci": None, "categories": sorted(set(a) | set(b), key=str)}
    if n:
        out["kappa"] = cohen_kappa(a, b, labels, weights)
        if ci and out["kappa"] is not None:
            out["ci"] = bootstrap_ci(a, b, lambda x, y: cohen_kappa(x, y, labels, weights))
    return out


def pairs_for(field: str, r1: dict[str, dict], r2: dict[str, dict], ids: Iterable[str] | None = None,
              drop: Iterable[str] = ()) -> list[tuple[str, str]]:
    """Value pairs for ``field`` over takes both sides labelled (blank on either side = skipped)."""
    drop = set(drop)
    ids = ids if ids is not None else sorted(set(r1) & set(r2))
    out = []
    for t in ids:
        x, y = (r1.get(t) or {}).get(field), (r2.get(t) or {}).get(field)
        if x is None or y is None or x in drop or y in drop:
            continue
        out.append((x, y))
    return out


# --------------------------------------------------------------------------- effect sizes

def hedges_g(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Bias-corrected standardised mean difference (x - y)/s_pooled * J. None if undefined."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return None
    sp = math.sqrt(((n1 - 1) * x.var(ddof=1) + (n2 - 1) * y.var(ddof=1)) / (n1 + n2 - 2))
    if sp <= 1e-12:
        return None
    j = 1 - 3 / (4 * (n1 + n2) - 9)
    return float((x.mean() - y.mean()) / sp * j)


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float | None:
    """P(X > Y) - P(X < Y). None if either group is empty."""
    if not len(x) or not len(y):
        return None
    gt = sum(1 for a in x for b in y if a > b)
    lt = sum(1 for a in x for b in y if a < b)
    return (gt - lt) / (len(x) * len(y))


# --------------------------------------------------------------------------- output

def fmt(v, nd: int = 2) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        if math.isnan(v):
            return "n/a"
        return f"{v:.{nd}f}"
    return str(v)


def fmt_kappa(a: dict) -> str:
    if a.get("kappa") is None:
        return "n/a"
    s = f"{a['kappa']:.2f}"
    if a.get("ci"):
        s += f" [{a['ci'][0]:.2f}, {a['ci'][1]:.2f}]"
    return s


def md_table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(c if isinstance(c, str) else fmt(c) for c in r) + " |")
    return "\n".join(lines)


def write_outputs(stem: str, md: str, data: dict, out_dir: Path = OUT_DIR) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    mp, jp = out_dir / f"{stem}.md", out_dir / f"{stem}.json"
    mp.write_text(md)
    jp.write_text(json.dumps(data, indent=2, default=_json_default))
    return mp, jp


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (set, tuple)):
        return list(o)
    if hasattr(o, "model_dump"):
        return o.model_dump(mode="json")
    return str(o)


def machine_info() -> dict:
    import platform
    import subprocess

    def sysctl(k):
        try:
            return subprocess.run(["sysctl", "-n", k], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            return ""

    info = {"platform": platform.platform(), "python": platform.python_version(),
            "machine": platform.machine(), "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
            "cpu_cores": os.cpu_count()}
    mem = sysctl("hw.memsize")
    if mem.isdigit():
        info["ram_gb"] = round(int(mem) / 2**30, 1)
    try:
        import torch

        info["torch"] = torch.__version__
        info["mps"] = bool(torch.backends.mps.is_available())
    except Exception:
        pass
    return info


def ollama_up(model: str = "qwen2.5vl:7b") -> bool:
    """True if a local Ollama answers and has ``model`` pulled."""
    try:
        import urllib.request

        with urllib.request.urlopen("http://localhost:11434/api/tags", timeout=2) as r:
            tags = json.loads(r.read())
        return any(t.get("name") == model or t.get("model") == model for t in tags.get("models", []))
    except Exception:
        return False
