"""Duration measurement and scoring."""

from __future__ import annotations


def duration_score(actual_s: float, planned_s: float | None) -> float:
    """Only takes that are too short are penalised: min(1, actual / planned)."""
    if not planned_s:
        return 1.0
    return float(max(0.0, min(1.0, actual_s / planned_s)))
