"""Non-destructive frozen-chemistry and dynamic-scan J-V probes for 1D iodine devices.

Shared by constant-bias multi-stage aging (:mod:`solarlab.experiments.iodine_aging`)
and periodic MPPT tracking (:mod:`solarlab.experiments.iodine.mppt`).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from solarlab.contracts import ContractError, Vector, frozen_array
from solarlab.equations.assembly.iodine_1d import (
    AssembledIodine1DProblem,
    iodine_system,
)
from solarlab.equations.iodine_1d import CompiledIodineDevice1D, IodineState1D
from solarlab.experiments.iodine.stepping import (
    IodineAgingError,
    default_aging_bdf_options,
)
from solarlab.experiments.jv.steady import SteadyJVMetrics, steady_jv_metrics
from solarlab.solvers.nonlinear.iodine_1d import solve_frozen_chemistry_electronic_1d
from solarlab.solvers.time.bdf import BDFOptions
from solarlab.solvers.time.iodine_bdf import (
    IodineStepAccounting,
    solve_iodine_bdf_transient,
)

__all__ = [
    "DynamicJVScanProbeResult",
    "FrozenChemistryJVProbeResult",
    "IodineProbeMode",
    "IodineProbeSpec",
    "measure_dynamic_jv_scan",
    "measure_frozen_chemistry_jv",
    "run_dynamic_jv_scan_with_end_state",
]

IodineProbeMode = Literal["none", "frozen_chemistry_jv", "dynamic_jv_scan", "both"]


def _default_probe_voltages() -> tuple[float, ...]:
    return tuple(float(v) for v in np.linspace(0.0, 1.25, 26))


@dataclass(frozen=True, slots=True)
class IodineProbeSpec:
    """Non-destructive J-V characterization specification at aging checkpoints."""

    mode: IodineProbeMode = "frozen_chemistry_jv"
    voltages_V: tuple[float, ...] = field(default_factory=_default_probe_voltages)
    scan_rate_V_s: float = 1.0
    generation_scale: float = 1.0
    incident_power_W_m2: float = 1000.0

    def __post_init__(self) -> None:
        if self.mode not in ("none", "frozen_chemistry_jv", "dynamic_jv_scan", "both"):
            raise ContractError("invalid_iodine_probe_mode")
        v_tuple = tuple(float(v) for v in self.voltages_V)
        if self.mode != "none":
            if len(v_tuple) < 2 or not all(math.isfinite(v) for v in v_tuple):
                raise ContractError(
                    "probe_voltages_V_requires_at_least_two_finite_points"
                )
            if len(set(v_tuple)) != len(v_tuple):
                raise ContractError("probe_voltages_V_must_be_distinct")
        rate = float(self.scan_rate_V_s)
        g = float(self.generation_scale)
        p_in = float(self.incident_power_W_m2)
        if not math.isfinite(rate) or rate <= 0.0:
            raise ContractError("scan_rate_V_s_must_be_finite_positive")
        if not math.isfinite(g) or g < 0.0:
            raise ContractError("probe_generation_scale_must_be_finite_nonnegative")
        if not math.isfinite(p_in) or p_in <= 0.0:
            raise ContractError("incident_power_W_m2_must_be_finite_positive")
        object.__setattr__(self, "voltages_V", tuple(sorted(v_tuple)))
        object.__setattr__(self, "scan_rate_V_s", rate)
        object.__setattr__(self, "generation_scale", g)
        object.__setattr__(self, "incident_power_W_m2", p_in)


@dataclass(frozen=True, slots=True)
class FrozenChemistryJVProbeResult:
    """Stationary electronic J-V curve with frozen spatial iodine profiles."""

    voltages_V: Vector
    output_current_A_m2: Vector
    metrics: SteadyJVMetrics


@dataclass(frozen=True, slots=True)
class DynamicJVScanProbeResult:
    """Transient reverse (V_max -> V_min) and forward (V_min -> V_max) J-V scan."""

    voltages_V: Vector
    scan_rate_V_s: float
    reverse_output_current_A_m2: Vector
    forward_output_current_A_m2: Vector
    reverse_metrics: SteadyJVMetrics
    forward_metrics: SteadyJVMetrics
    hysteresis_index: float | None


def measure_frozen_chemistry_jv(
    device: CompiledIodineDevice1D,
    state: IodineState1D,
    voltages_V: ArrayLike,
    *,
    generation_scale: float = 1.0,
    incident_power_W_m2: float = 1000.0,
) -> FrozenChemistryJVProbeResult:
    """Sweep stationary electronic J-V at exact 0-ULP frozen chemical species."""
    if state.device_sha256 != device.identity:
        raise ContractError("state_device_mismatch")
    v_grid = np.sort(np.asarray(voltages_V, dtype=np.float64))
    if v_grid.ndim != 1 or v_grid.size < 2 or np.unique(v_grid).size != v_grid.size:
        raise ContractError("voltages_V_must_be_1d_distinct_sorted_array")

    binding = iodine_system(device, constrained_steady=False)
    n_elec = 3 * device.node_count
    chem_ref = state.u[n_elec:].copy()
    polarity = float(device.electronic_component.voltage_polarity)

    u_cur = state.u
    prev_v = state.electronic_state.voltage_V
    j_out = np.empty(v_grid.size, dtype=np.float64)
    for idx, v_val in enumerate(v_grid):
        u_cur, j_mean = solve_frozen_chemistry_electronic_1d(
            device,
            u_cur,
            voltage_V=float(v_val),
            generation_scale=generation_scale,
            prev_voltage_V=prev_v,
            binding=binding,
        )
        if not np.array_equal(u_cur[n_elec:], chem_ref):
            raise IodineAgingError("frozen-chemistry J-V mutated chemical coordinates")
        j_out[idx] = -polarity * j_mean
        prev_v = float(v_val)

    metrics = steady_jv_metrics(
        v_grid, j_out, incident_power_W_m2=incident_power_W_m2
    )
    return FrozenChemistryJVProbeResult(
        voltages_V=frozen_array(v_grid),
        output_current_A_m2=frozen_array(j_out),
        metrics=metrics,
    )


def run_dynamic_jv_scan_with_end_state(
    device: CompiledIodineDevice1D,
    state: IodineState1D,
    voltages_V: ArrayLike,
    *,
    scan_rate_V_s: float = 1.0,
    generation_scale: float = 1.0,
    incident_power_W_m2: float = 1000.0,
    bdf_options: BDFOptions | None = None,
) -> tuple[DynamicJVScanProbeResult, Vector, tuple[IodineStepAccounting, ...]]:
    """Execute coupled reverse + forward transient J-V scan and return end state."""
    if state.device_sha256 != device.identity:
        raise ContractError("state_device_mismatch")
    v_sorted = np.sort(np.asarray(voltages_V, dtype=np.float64))
    if v_sorted.ndim != 1 or v_sorted.size < 2:
        raise ContractError("voltages_V_requires_at_least_two_points")
    rate = float(scan_rate_V_s)
    v_min = float(v_sorted[0])
    v_max = float(v_sorted[-1])
    span_v = v_max - v_min
    leg_dur_s = span_v / rate
    min_dv_s = float(np.min(np.diff(v_sorted))) / rate

    binding = iodine_system(device, constrained_steady=False)
    # Pre-position electronics cleanly at v_max without altering chemical inventory
    u_start_rev, _ = solve_frozen_chemistry_electronic_1d(
        device,
        state.u,
        voltage_V=v_max,
        generation_scale=generation_scale,
        prev_voltage_V=state.electronic_state.voltage_V,
        binding=binding,
    )

    base_opts = default_aging_bdf_options() if bdf_options is None else bdf_options
    scan_opts = replace(
        base_opts,
        initial_step_s=min(base_opts.initial_step_s, max(leg_dur_s * 1.0e-3, 1.0e-9)),
        max_step_s=min(
            base_opts.max_step_s, min_dv_s, max(leg_dur_s / 40.0, 1.0e-6)
        ),
    )

    rev_bdf, rev_ledger = solve_iodine_bdf_transient(
        device,
        u_start_rev,
        (0.0, leg_dur_s),
        voltage_fn=lambda t: v_max - rate * t,
        generation_fn=lambda _t: generation_scale,
        options=scan_opts,
    )
    if not rev_bdf.completed or not rev_ledger:
        raise IodineAgingError(
            f"Dynamic reverse J-V scan failed: {rev_bdf.termination}"
        )

    u_turn = rev_bdf.accepted_coordinates[-1]
    fwd_bdf, fwd_ledger = solve_iodine_bdf_transient(
        device,
        u_turn,
        (0.0, leg_dur_s),
        voltage_fn=lambda t: v_min + rate * t,
        generation_fn=lambda _t: generation_scale,
        options=scan_opts,
    )
    if not fwd_bdf.completed or not fwd_ledger:
        raise IodineAgingError(
            f"Dynamic forward J-V scan failed: {fwd_bdf.termination}"
        )

    pol = device.electronic_component.voltage_polarity
    # Reverse leg trajectory ordered in ascending voltage (end of leg = v_min -> start = v_max)
    prob_vmax = AssembledIodine1DProblem(
        device=device,
        voltage_V=v_max,
        generation_scale=generation_scale,
        binding=binding,
    )
    j0_rev = float(-pol * prob_vmax.steady_current_density_A_m2(rev_bdf.initial_u))
    t_rev_traj = np.array([0.0] + [s.end_s for s in rev_ledger], dtype=np.float64)
    v_rev_desc = v_max - rate * t_rev_traj
    j_rev_desc = np.array(
        [j0_rev] + [float(-pol * s.terminal_current_A_m2) for s in rev_ledger],
        dtype=np.float64,
    )
    rev_j_asc = np.interp(v_sorted, v_rev_desc[::-1], j_rev_desc[::-1])

    prob_vmin = AssembledIodine1DProblem(
        device=device,
        voltage_V=v_min,
        generation_scale=generation_scale,
        binding=binding,
    )
    j0_fwd = float(-pol * prob_vmin.steady_current_density_A_m2(fwd_bdf.initial_u))
    t_fwd_traj = np.array([0.0] + [s.end_s for s in fwd_ledger], dtype=np.float64)
    v_fwd_asc = v_min + rate * t_fwd_traj
    j_fwd_asc = np.array(
        [j0_fwd] + [float(-pol * s.terminal_current_A_m2) for s in fwd_ledger],
        dtype=np.float64,
    )
    fwd_j_asc = np.interp(v_sorted, v_fwd_asc, j_fwd_asc)

    rev_metrics = steady_jv_metrics(
        v_sorted, rev_j_asc, incident_power_W_m2=incident_power_W_m2
    )
    fwd_metrics = steady_jv_metrics(
        v_sorted, fwd_j_asc, incident_power_W_m2=incident_power_W_m2
    )
    hi: float | None = None
    if (
        rev_metrics.maximum_power_W_m2 is not None
        and fwd_metrics.maximum_power_W_m2 is not None
        and rev_metrics.maximum_power_W_m2 > 0.0
    ):
        hi = float(
            (rev_metrics.maximum_power_W_m2 - fwd_metrics.maximum_power_W_m2)
            / rev_metrics.maximum_power_W_m2
        )

    probe_res = DynamicJVScanProbeResult(
        voltages_V=frozen_array(v_sorted),
        scan_rate_V_s=rate,
        reverse_output_current_A_m2=frozen_array(rev_j_asc),
        forward_output_current_A_m2=frozen_array(fwd_j_asc),
        reverse_metrics=rev_metrics,
        forward_metrics=fwd_metrics,
        hysteresis_index=hi,
    )
    return probe_res, fwd_bdf.accepted_coordinates[-1], (*rev_ledger, *fwd_ledger)


def measure_dynamic_jv_scan(
    device: CompiledIodineDevice1D,
    state: IodineState1D,
    voltages_V: ArrayLike,
    *,
    scan_rate_V_s: float = 1.0,
    generation_scale: float = 1.0,
    incident_power_W_m2: float = 1000.0,
    bdf_options: BDFOptions | None = None,
) -> DynamicJVScanProbeResult:
    """Execute non-destructive coupled reverse + forward transient J-V scan."""
    probe_res, _, _ = run_dynamic_jv_scan_with_end_state(
        device,
        state,
        voltages_V,
        scan_rate_V_s=scan_rate_V_s,
        generation_scale=generation_scale,
        incident_power_W_m2=incident_power_W_m2,
        bdf_options=bdf_options,
    )
    return probe_res
