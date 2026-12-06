"""Git-style diff of a take against its panel.

    @@ panel 4 · take C0012 · match 0.57 · FAIL @@
    - shot_size: MS
    + shot_size: LS                (0.33)
      subject: left_third ✓
    - move: push_in               [critical]
    + move: static                (0.00)
    ? focal_cell: (0,1) → (1,1)   uncertain: no single dominant focal point
"""

from __future__ import annotations

from ..spec import TakeResult

OK = 0.95  # at or above this a field is shown as matching


def render_diff(res: TakeResult) -> list[str]:
    lines = [f"@@ panel {res.panel} · take {res.take_id} · match {res.match:.2f} · {res.status.upper()} @@"]
    for s in res.fields:
        name = s.field.value
        if s.uncertain and s.score < OK:
            lines.append(f"? {name}: {s.planned} → {s.measured}   uncertain: {s.reason}")
        elif s.score >= OK:
            lines.append(f"  {name}: {s.planned} ✓")
        else:
            lines.append(f"- {name}: {s.planned}" + ("   [critical]" if s.critical else ""))
            lines.append(f"+ {name}: {s.measured}   ({s.score:.2f})")
    return lines


def diff_text(res: TakeResult) -> str:
    return "\n".join(res.diff or render_diff(res))
