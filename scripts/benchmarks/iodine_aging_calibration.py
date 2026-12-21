"""Joint residuals for a single iodine aging trajectory.

Use the main MPPT trace and the dynamic scans from the same protocol.  Each
channel contributes the same weight regardless of sampling cadence.  Power,
efficiency and threshold crossing times are reserved for separate checks.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeAlias

import numpy as np
from numpy.typing import NDArray

Row: TypeAlias = Mapping[str, Any]
Vector: TypeAlias = NDArray[np.float64]


@dataclass(frozen=True)
class AgingScales:
    """Positive residual scales in V, mA/cm² and FF percentage points."""

    vmp_V: float
    jmp_mA_cm2: float
    voc_V: float
    jsc_mA_cm2: float
    ff_pct: float

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")


def _column(rows: Sequence[Row], key: str) -> Vector:
    if not rows:
        raise ValueError(f"No data for {key} in the requested window")
    values = np.array([row[key] for row in rows], dtype=np.float64)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite scalars for {key}")
    return values


def _times(rows: Sequence[Row]) -> Vector:
    times = _column(rows, "t_h")
    if np.any(np.diff(times) <= 0):
        raise ValueError("Times must be strictly increasing within each series")
    return times


def _scan_indices(
    times: Vector, checkpoints: Vector, tolerance: float
) -> NDArray[np.intp]:
    # Do not silently extrapolate, interpolate between scans or count a scan twice.
    distances = np.abs(times[:, None] - checkpoints[None, :])
    matches = distances <= tolerance
    if np.any(matches.sum(axis=1) != 1) or np.any(matches.sum(axis=0) > 1):
        raise ValueError("Expected a unique checkpoint for every measured scan")
    return np.argmax(matches, axis=1)


def joint_aging_residuals(
    simulation: Row,
    observations: Row,
    scales: AgingScales,
    *,
    through_h: float,
    after_h: float | None = None,
    scan_tolerance_h: float = 0.0,
) -> Vector:
    """Return model minus measurement residuals for one time window.

    Select measurements by their recorded times in (after_h, through_h].
    Interpolate simulated MPPT at observed times. Match each valid scan to
    exactly one dynamic probe within the caller's explicit time tolerance.
    The norm is the root mean of five scaled mean-squared errors, with equal
    weights for forward and reverse scans within each of Voc, Jsc and FF.
    """
    if simulation["probe_mode"] not in ("both", "dynamic_jv_scan"):
        raise ValueError("Joint calibration requires dynamic J-V probes")
    if not math.isfinite(through_h) or (
        after_h is not None and (not math.isfinite(after_h) or after_h >= through_h)
    ):
        raise ValueError("Invalid time window")
    if not math.isfinite(scan_tolerance_h) or scan_tolerance_h < 0:
        raise ValueError("Invalid scan tolerance")

    def select(rows: Sequence[Row]) -> list[Row]:
        times = _times(rows)
        return [
            row
            for row, t in zip(rows, times, strict=True)
            if (after_h is None or t > after_h) and t <= through_h
        ]

    measured = select(observations["mppt_hourly"])
    main = simulation["mppt_main"]
    target = _times(measured)
    source = _times(main)
    if target[0] < source[0] or target[-1] > source[-1]:
        raise ValueError("Measured MPPT times extend beyond the simulated trace")
    blocks = []
    for expected, actual, scale in (
        ("v_term_V", "vmp_V", scales.vmp_V),
        ("j_term_mA_cm2", "jmp_mA_cm2", scales.jmp_mA_cm2),
    ):
        difference = np.interp(target, source, _column(main, expected)) - _column(
            measured, actual
        )
        blocks.append(difference / (scale * math.sqrt(5 * target.size)))

    checks = simulation["checkpoints"]
    times = _times(checks)
    scans = {}
    for direction in ("rev", "fwd"):
        rows = select(observations[f"jv_{direction}"])
        if any(not isinstance(row["valid"], (bool, np.bool_)) for row in rows):
            raise ValueError("Scan validity must be a boolean")
        valid = [row for row in rows if row["valid"]]
        indices = _scan_indices(_times(valid), times, scan_tolerance_h)
        scans[direction] = ([checks[i][direction] for i in indices], valid)

    for name, scale in (
        ("voc_V", scales.voc_V),
        ("jsc_mA_cm2", scales.jsc_mA_cm2),
        ("ff_pct", scales.ff_pct),
    ):
        for predicted, observed in scans.values():
            values = _column(observed, "ff" if name == "ff_pct" else name)
            if name == "ff_pct":
                if np.any((values < 0.0) | (values > 1.0)):
                    raise ValueError("Measured ff must be a fraction")
                values = 100.0 * values
            # Excluding incomplete *predictions* would silently change the
            # least-squares dimension and reward failed trial points.
            if any(row.get(name) is None for row in predicted):
                raise ValueError(f"Missing simulated {name} for a valid scan")
            delta = _column(predicted, name) - values
            blocks.append(delta / (scale * math.sqrt(10 * values.size)))
    return np.concatenate(blocks)
