"""Periodic maximum-power-point tracking (MPPT) and J-V aging protocol for 1D iodine devices.

Orchestrates piecewise closed-loop MPPT operation coupled with periodic
forward/reverse J-V characterization and optional external-circuit series/shunt
resistance evolution (:mod:`solarlab.experiments.external_circuit`).

Strictly honors SolarLab's layered architecture:
- Uses only :mod:`solarlab.experiments.iodine.stepping`,
  :mod:`solarlab.experiments.iodine_aging`,
  :mod:`solarlab.experiments.external_circuit`, and
  :mod:`solarlab.solvers.time.iodine_bdf` / :mod:`solarlab.solvers.nonlinear.iodine_1d`.
- Dimension-agnostic across 3-species and future 4-species chemical states.
- Never mutates core drift-diffusion contact boundaries for external ``R_s(t)``.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
import hashlib
import json
import math
import time
from typing import Any

import numpy as np

from numpy.typing import NDArray

from solarlab.contracts import ContractError, Vector, frozen_array
from solarlab.equations.assembly.iodine_1d import IodineSystem, iodine_system
from solarlab.equations.iodine_1d import CompiledIodineDevice1D, IodineState1D
from solarlab.experiments.external_circuit import (
    ExternalCircuitJVResult,
    ExternalCircuitProtocol,
    ExternalCircuitSteadyResult,
    apply_external_circuit,
    apply_external_circuit_steady,
)
from solarlab.experiments.iodine.diagnostics import (
    IodineCarrierTransportDiagnostics,
    diagnose_iodine_carrier_transport,
)
from solarlab.experiments.iodine.probes import (
    DynamicJVScanProbeResult,
    FrozenChemistryJVProbeResult,
    IodineProbeSpec,
    measure_frozen_chemistry_jv,
    run_dynamic_jv_scan_with_end_state,
)
from solarlab.experiments.iodine.stepping import (
    IodineAgingError,
    IodineConservationTracker,
    advance_iodine_interval,
    default_aging_bdf_options,
    initialize_iodine_aging_state,
)
from solarlab.solvers.nonlinear.iodine_1d import solve_frozen_chemistry_electronic_1d
from solarlab.solvers.nonlinear.steady_1d import SteadyStateError
from solarlab.solvers.time.bdf import BDFOptions
from solarlab.solvers.time.iodine_bdf import IodineStepAccounting

__all__ = [
    "IODINE_MPPT_SCHEMA",
    "IodineExternalCircuitContext",
    "IodineMPPTCheckpoint",
    "IodineMPPTPoint",
    "IodineMPPTProtocol",
    "IodineMPPTResult",
    "find_frozen_chemistry_mpp",
    "run_iodine_mppt_protocol",
]

IODINE_MPPT_SCHEMA = "solarlab.iodine_mppt.v1"
_INV_PHI = 0.5 * (math.sqrt(5.0) - 1.0)
_ZERO_CIRCUIT = ExternalCircuitProtocol()


@dataclass(frozen=True, slots=True)
class IodineExternalCircuitContext:
    """Immutable inventory context passed to protocol-level ``R_s(t)`` laws."""

    time_s: float
    cycle_index: int
    reference_iodine_inventory_m2: float
    in_device_iodine_m2: float
    cumulative_escaped_iodine_atoms_m2: float
    cumulative_immobilized_iodine_atoms_m2: float
    fractional_iodine_loss: float


ExternalCircuitLaw = Callable[[IodineExternalCircuitContext], ExternalCircuitProtocol]
GenerationScaleLaw = Callable[[IodineExternalCircuitContext], float]


@dataclass(frozen=True, slots=True)
class IodineMPPTPoint:
    """Single MPPT operating-point observation along the aging trajectory."""

    time_s: float
    cycle_index: int
    generation_scale: float
    junction_voltage_V: float
    terminal_voltage_V: float
    device_current_A_m2: float
    terminal_current_A_m2: float
    power_W_m2: float
    efficiency: float
    series_resistance_ohm_m2: float
    shunt_resistance_ohm_m2: float | None
    in_device_iodine_m2: float
    cumulative_escaped_iodine_atoms_m2: float
    cumulative_immobilized_iodine_atoms_m2: float


@dataclass(frozen=True, slots=True)
class IodineMPPTCheckpoint:
    """Periodic cycle checkpoint with conservation ledger and J-V probes."""

    cycle_index: int
    time_s: float
    stage_name: str
    state: IodineState1D
    in_device_iodine_m2: float
    cumulative_escaped_iodine_atoms_m2: float
    cumulative_immobilized_iodine_atoms_m2: float
    conservation_residual_m2: float
    external_circuit: ExternalCircuitProtocol
    frozen_jv: FrozenChemistryJVProbeResult | None = None
    dynamic_jv: DynamicJVScanProbeResult | None = None
    external_frozen_jv: ExternalCircuitSteadyResult | None = None
    external_dynamic_jv: ExternalCircuitJVResult | None = None
    diagnostics: IodineCarrierTransportDiagnostics | None = None
    generation_scale: float = 1.0


@dataclass(frozen=True, slots=True)
class IodineMPPTProtocol:
    """Periodic MPPT aging + J-V characterization protocol specification."""

    cycle_duration_s: float
    n_cycles: int = 1
    mppt_update_interval_s: float | None = None
    generation_scale: float = 1.0
    generation_fn: Callable[[float], float] | None = None
    generation_law: GenerationScaleLaw | None = None
    generation_law_id: str | None = None
    dark_voltage_V: float = 0.0
    v_min_V: float = 0.0
    v_max_V: float = 1.35
    coarse_grid_points: int = 15
    mpp_voltage_tolerance_V: float = 1.0e-3
    local_bracket_half_width_V: float = 0.06
    incident_power_W_m2: float = 1000.0
    max_step_s: float = 200.0
    probe: IodineProbeSpec = field(default_factory=IodineProbeSpec)
    propagate_probe_state: bool = False
    external_circuit: ExternalCircuitProtocol | None = None
    external_circuit_law: ExternalCircuitLaw | None = None
    external_circuit_law_id: str | None = None
    bdf_options: BDFOptions = field(default_factory=default_aging_bdf_options)
    collect_diagnostics: bool = False

    def __post_init__(self) -> None:
        if type(self.n_cycles) is not int or self.n_cycles < 1:
            raise ContractError("n_cycles_must_be_positive_integer")
        if type(self.coarse_grid_points) is not int or self.coarse_grid_points < 5:
            raise ContractError("coarse_grid_points_must_be_at_least_five")

        for name in (
            "cycle_duration_s",
            "mpp_voltage_tolerance_V",
            "local_bracket_half_width_V",
            "incident_power_W_m2",
            "max_step_s",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val <= 0.0:
                raise ContractError(f"{name}_must_be_finite_positive")
            object.__setattr__(self, name, val)

        update_dt = (
            self.cycle_duration_s
            if self.mppt_update_interval_s is None
            else float(self.mppt_update_interval_s)
        )
        if not math.isfinite(update_dt) or update_dt <= 0.0:
            raise ContractError("mppt_update_interval_s_must_be_finite_positive")
        object.__setattr__(self, "mppt_update_interval_s", update_dt)

        g_scale = float(self.generation_scale)
        if not math.isfinite(g_scale) or g_scale < 0.0:
            raise ContractError("generation_scale_must_be_finite_nonnegative")
        object.__setattr__(self, "generation_scale", g_scale)

        for name in ("dark_voltage_V", "v_min_V", "v_max_V"):
            val = float(getattr(self, name))
            if not math.isfinite(val):
                raise ContractError(f"{name}_must_be_finite")
            object.__setattr__(self, name, val)
        if self.v_max_V <= self.v_min_V:
            raise ContractError("v_max_V_must_exceed_v_min_V")

        if self.external_circuit is not None and self.external_circuit_law is not None:
            raise ContractError(
                "external_circuit_and_external_circuit_law_are_mutually_exclusive"
            )
        if self.external_circuit is not None and not isinstance(
            self.external_circuit, ExternalCircuitProtocol
        ):
            raise ContractError("external_circuit_must_be_ExternalCircuitProtocol")
        if self.external_circuit_law is not None and not callable(
            self.external_circuit_law
        ):
            raise ContractError("external_circuit_law_must_be_callable")
        if self.generation_fn is not None and not callable(self.generation_fn):
            raise ContractError("generation_fn_must_be_callable")
        if self.generation_law is not None and not callable(self.generation_law):
            raise ContractError("generation_law_must_be_callable")

    @property
    def total_duration_s(self) -> float:
        return float(self.n_cycles) * self.cycle_duration_s

    @property
    def sha256(self) -> str:
        ext_doc: dict[str, Any] | None
        if self.external_circuit is not None:
            ext_doc = {
                "kind": "static",
                "series_resistance_ohm_m2": self.external_circuit.series_resistance_ohm_m2,
                "shunt_resistance_ohm_m2": self.external_circuit.shunt_resistance_ohm_m2,
            }
        elif self.external_circuit_law is not None:
            ext_doc = {
                "kind": "law",
                "law_id": (
                    self.external_circuit_law_id
                    if self.external_circuit_law_id is not None
                    else getattr(
                        self.external_circuit_law,
                        "__qualname__",
                        type(self.external_circuit_law).__qualname__,
                    )
                ),
            }
        else:
            ext_doc = None

        doc = {
            "schema": IODINE_MPPT_SCHEMA,
            "cycle_duration_s": self.cycle_duration_s,
            "n_cycles": self.n_cycles,
            "mppt_update_interval_s": self.mppt_update_interval_s,
            "generation_scale": self.generation_scale,
            "has_generation_fn": self.generation_fn is not None,
            "dark_voltage_V": self.dark_voltage_V,
            "v_min_V": self.v_min_V,
            "v_max_V": self.v_max_V,
            "coarse_grid_points": self.coarse_grid_points,
            "mpp_voltage_tolerance_V": self.mpp_voltage_tolerance_V,
            "local_bracket_half_width_V": self.local_bracket_half_width_V,
            "incident_power_W_m2": self.incident_power_W_m2,
            "max_step_s": self.max_step_s,
            "propagate_probe_state": self.propagate_probe_state,
            "external_circuit": ext_doc,
            "probe": {
                "mode": self.probe.mode,
                "voltages_V": list(self.probe.voltages_V),
                "scan_rate_V_s": self.probe.scan_rate_V_s,
                "generation_scale": self.probe.generation_scale,
                "incident_power_W_m2": self.probe.incident_power_W_m2,
            },
        }
        if self.generation_law is not None:
            doc["generation_law"] = {
                "kind": "law",
                "law_id": (
                    self.generation_law_id
                    if self.generation_law_id is not None
                    else getattr(
                        self.generation_law,
                        "__qualname__",
                        type(self.generation_law).__qualname__,
                    )
                ),
            }
        if self.collect_diagnostics:
            doc["collect_diagnostics"] = True
        encoded = json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class IodineMPPTResult:
    """Complete periodic MPPT trajectory, cycle checkpoints, and conservation ledger."""

    protocol_sha256: str
    device_sha256: str
    reference_iodine_inventory_m2: float
    mppt_points: tuple[IodineMPPTPoint, ...]
    checkpoints: tuple[IodineMPPTCheckpoint, ...]
    step_ledger: tuple[IodineStepAccounting, ...]
    max_relative_conservation_error: float
    completed: bool
    wall_s: float
    scientific_qualification: bool = False


def _terminal_operating_point(
    v_junc: float,
    j_dev: float,
    circuit: ExternalCircuitProtocol,
) -> tuple[float, float, float]:
    """Return ``(V_terminal, J_terminal, P_terminal)`` under photovoltaic output-positive sign."""
    j_shunt = (
        0.0
        if circuit.shunt_resistance_ohm_m2 is None
        else v_junc / circuit.shunt_resistance_ohm_m2
    )
    j_term = j_dev - j_shunt
    v_term = v_junc - j_term * circuit.series_resistance_ohm_m2
    power = v_term * j_term
    return v_term, j_term, power


def _find_frozen_chemistry_mpp_with_state(
    device: CompiledIodineDevice1D,
    u: Vector,
    *,
    generation_scale: float = 1.0,
    v_min_V: float = 0.0,
    v_max_V: float = 1.35,
    coarse_grid_points: int = 15,
    voltage_tolerance_V: float = 1.0e-3,
    local_bracket_half_width_V: float = 0.06,
    hint_junction_voltage_V: float | None = None,
    dark_voltage_V: float = 0.0,
    incident_power_W_m2: float = 1000.0,
    external_circuit: ExternalCircuitProtocol | None = None,
    binding: IodineSystem | None = None,
) -> tuple[float, float, float, float, float, float, Vector]:
    """Locate MPP at 0-ULP frozen chemistry and return relaxed state ``u_best``."""
    circuit = _ZERO_CIRCUIT if external_circuit is None else external_circuit
    n_elec = 3 * device.node_count
    chem_ref = u[n_elec:].copy()
    polarity = float(device.electronic_component.voltage_polarity)
    sys_bind = (
        iodine_system(device, constrained_steady=False) if binding is None else binding
    )

    if generation_scale <= 0.0:
        try:
            u_dark, j_mean = solve_frozen_chemistry_electronic_1d(
                device,
                u,
                voltage_V=dark_voltage_V,
                generation_scale=0.0,
                binding=sys_bind,
            )
        except SteadyStateError:
            u_reset = frozen_array(
                np.concatenate(
                    (device.initial_coordinates(voltage_V=0.0)[:n_elec], chem_ref)
                )
            )
            u_dark, j_mean = solve_frozen_chemistry_electronic_1d(
                device,
                u_reset,
                voltage_V=dark_voltage_V,
                generation_scale=0.0,
                prev_voltage_V=0.0,
                binding=sys_bind,
            )
        if not np.array_equal(u_dark[n_elec:], chem_ref):
            raise IodineAgingError("frozen-chemistry MPP solve mutated chemical state")
        j_dev = -polarity * j_mean
        v_term, j_term, power = _terminal_operating_point(dark_voltage_V, j_dev, circuit)
        return dark_voltage_V, v_term, j_dev, j_term, power, 0.0, u_dark

    # Cache of evaluated junction voltages: (u_sol, j_dev, v_term, j_term, power)
    cache: dict[float, tuple[Vector, float, float, float, float]] = {}

    def _eval(v_junc: float) -> tuple[float, float, float, float]:
        key = round(float(v_junc), 12)
        cached = cache.get(key)
        if cached is not None:
            _, j_dev, v_term, j_term, power = cached
            return j_dev, v_term, j_term, power
        if cache:
            near_v = min(cache, key=lambda k: abs(k - key))
            u_seed = cache[near_v][0]
            prev_v: float | None = near_v
        else:
            u_seed = u
            prev_v = None
        try:
            u_sol, j_mean = solve_frozen_chemistry_electronic_1d(
                device,
                u_seed,
                voltage_V=float(v_junc),
                generation_scale=generation_scale,
                prev_voltage_V=prev_v,
                binding=sys_bind,
            )
        except SteadyStateError:
            u_reset = frozen_array(
                np.concatenate(
                    (device.initial_coordinates(voltage_V=0.0)[:n_elec], chem_ref)
                )
            )
            u_sol, j_mean = solve_frozen_chemistry_electronic_1d(
                device,
                u_reset,
                voltage_V=float(v_junc),
                generation_scale=generation_scale,
                prev_voltage_V=0.0,
                binding=sys_bind,
            )
        if not np.array_equal(u_sol[n_elec:], chem_ref):
            raise IodineAgingError("frozen-chemistry MPP solve mutated chemical state")
        j_dev = -polarity * j_mean
        v_term, j_term, power = _terminal_operating_point(float(v_junc), j_dev, circuit)
        cache[key] = (u_sol, j_dev, v_term, j_term, power)
        return j_dev, v_term, j_term, power

    def _objective(v_junc: float) -> float:
        _, v_term, j_term, power = _eval(v_junc)
        if v_term >= 0.0 and j_term >= 0.0:
            return power
        return -abs(power) - 1.0e-12

    # Attempt fast local 3-point bracketing around previous MPP first
    bracket: tuple[float, float] | None = None
    if hint_junction_voltage_V is not None:
        v_mid = min(max(float(hint_junction_voltage_V), v_min_V), v_max_V)
        v_lo = max(v_min_V, v_mid - local_bracket_half_width_V)
        v_hi = min(v_max_V, v_mid + local_bracket_half_width_V)
        if v_lo < v_mid < v_hi:
            p_mid = _objective(v_mid)
            p_lo = _objective(v_lo)
            p_hi = _objective(v_hi)
            if p_mid > 0.0 and p_mid >= p_lo and p_mid >= p_hi:
                bracket = (v_lo, v_hi)

    # Fall back to full coarse sweep if local stencil did not strictly bracket a peak
    if bracket is None:
        grid: NDArray[np.float64] = np.linspace(
            v_min_V, v_max_V, coarse_grid_points, dtype=np.float64
        )
        eval_vs: list[float] = []
        eval_objs: list[float] = []
        saw_positive_power = False
        for v_val in grid:
            vf = float(v_val)
            _, v_term, j_term, power = _eval(vf)
            obj = (
                power if (v_term >= 0.0 and j_term >= 0.0) else -abs(power) - 1.0e-12
            )
            eval_vs.append(vf)
            eval_objs.append(obj)
            if obj > 0.0:
                saw_positive_power = True
            elif saw_positive_power and j_term < 0.0:
                # Crossed V_oc into negative-power forward injection; peak is bracketed.
                break
        best_idx = int(np.argmax(eval_objs))
        lo_idx = max(0, best_idx - 1)
        hi_idx = min(len(eval_vs) - 1, best_idx + 1)
        bracket = (eval_vs[lo_idx], eval_vs[hi_idx])

    a, b = bracket
    c = b - _INV_PHI * (b - a)
    d = a + _INV_PHI * (b - a)
    fc = _objective(c)
    fd = _objective(d)
    max_iters = 64
    for _ in range(max_iters):
        if (b - a) <= voltage_tolerance_V:
            break
        if fc >= fd:
            b, d, fd = d, c, fc
            c = b - _INV_PHI * (b - a)
            fc = _objective(c)
        else:
            a, c, fc = c, d, fd
            d = a + _INV_PHI * (b - a)
            fd = _objective(d)

    # Select best evaluated point (including refined midpoint)
    v_mid_final = 0.5 * (a + b)
    _objective(v_mid_final)
    best_v = max(cache, key=lambda k: (
        cache[k][4] if (cache[k][2] >= 0.0 and cache[k][3] >= 0.0) else -abs(cache[k][4]) - 1.0e-12
    ))
    best_u, best_j_dev, best_v_term, best_j_term, best_power = cache[best_v]
    eff = (
        max(best_power, 0.0) / incident_power_W_m2
        if incident_power_W_m2 > 0.0
        else 0.0
    )
    return best_v, best_v_term, best_j_dev, best_j_term, best_power, eff, best_u


def find_frozen_chemistry_mpp(
    device: CompiledIodineDevice1D,
    u: Vector,
    *,
    generation_scale: float = 1.0,
    v_min_V: float = 0.0,
    v_max_V: float = 1.35,
    coarse_grid_points: int = 15,
    voltage_tolerance_V: float = 1.0e-3,
    local_bracket_half_width_V: float = 0.06,
    hint_junction_voltage_V: float | None = None,
    dark_voltage_V: float = 0.0,
    incident_power_W_m2: float = 1000.0,
    external_circuit: ExternalCircuitProtocol | None = None,
    binding: IodineSystem | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Locate the maximum external terminal power point at exact 0-ULP frozen chemistry.

    Optimizes directly over junction voltage ``V_junc`` using warm-started
    frozen-chemistry electronic solves and golden-section refinement, returning
    ``(V_junc, V_term, J_dev, J_term, P_term_W_m2, efficiency)``.
    """
    v_j, v_t, j_d, j_t, p_w, eff, _ = _find_frozen_chemistry_mpp_with_state(
        device,
        u,
        generation_scale=generation_scale,
        v_min_V=v_min_V,
        v_max_V=v_max_V,
        coarse_grid_points=coarse_grid_points,
        voltage_tolerance_V=voltage_tolerance_V,
        local_bracket_half_width_V=local_bracket_half_width_V,
        hint_junction_voltage_V=hint_junction_voltage_V,
        dark_voltage_V=dark_voltage_V,
        incident_power_W_m2=incident_power_W_m2,
        external_circuit=external_circuit,
        binding=binding,
    )
    return v_j, v_t, j_d, j_t, p_w, eff


def _build_inventory_context(
    *,
    time_s: float,
    cycle_index: int,
    state: IodineState1D,
    tracker: IodineConservationTracker,
) -> IodineExternalCircuitContext:
    return IodineExternalCircuitContext(
        time_s=time_s,
        cycle_index=cycle_index,
        reference_iodine_inventory_m2=tracker.reference_iodine_inventory_m2,
        in_device_iodine_m2=state.total_iodine_inventory_m2,
        cumulative_escaped_iodine_atoms_m2=(
            tracker.cumulative_escaped_iodine_atoms_m2
        ),
        cumulative_immobilized_iodine_atoms_m2=(
            tracker.cumulative_immobilized_iodine_atoms_m2
        ),
        fractional_iodine_loss=tracker.fractional_iodine_loss,
    )


def _resolve_external_circuit(
    protocol: IodineMPPTProtocol,
    *,
    time_s: float,
    cycle_index: int,
    state: IodineState1D,
    tracker: IodineConservationTracker,
) -> ExternalCircuitProtocol:
    if protocol.external_circuit is not None:
        return protocol.external_circuit
    if protocol.external_circuit_law is not None:
        ctx = _build_inventory_context(
            time_s=time_s,
            cycle_index=cycle_index,
            state=state,
            tracker=tracker,
        )
        circuit = protocol.external_circuit_law(ctx)
        if not isinstance(circuit, ExternalCircuitProtocol):
            raise ContractError(
                "external_circuit_law_must_return_ExternalCircuitProtocol"
            )
        return circuit
    return _ZERO_CIRCUIT


def _resolve_generation_retention(
    protocol: IodineMPPTProtocol,
    *,
    time_s: float,
    cycle_index: int,
    state: IodineState1D,
    tracker: IodineConservationTracker,
) -> float:
    """Return multiplicative state-coupled optical generation retention factor."""
    if protocol.generation_law is None:
        return 1.0
    ctx = _build_inventory_context(
        time_s=time_s,
        cycle_index=cycle_index,
        state=state,
        tracker=tracker,
    )
    val = float(protocol.generation_law(ctx))
    if not math.isfinite(val) or val < 0.0:
        raise IodineAgingError(
            f"generation_law returned invalid value {val!r} at t={time_s:.6g} s"
        )
    return val


def _has_external_parasitics(circuit: ExternalCircuitProtocol) -> bool:
    return (
        circuit.series_resistance_ohm_m2 > 0.0
        or circuit.shunt_resistance_ohm_m2 is not None
    )


def _cycle_subgrid(
    t_start: float, t_end: float, dt_update: float
) -> list[tuple[float, float]]:
    """Partition one cycle ``[t_start, t_end]`` into tracking sub-intervals."""
    span = t_end - t_start
    if dt_update >= span * (1.0 - 1.0e-12):
        return [(t_start, t_end)]
    intervals: list[tuple[float, float]] = []
    cur = t_start
    tol = span * 1.0e-12
    while cur < t_end - tol:
        nxt = min(cur + dt_update, t_end)
        if t_end - nxt < tol:
            nxt = t_end
        intervals.append((cur, nxt))
        cur = nxt
    return intervals


def _eval_generation(protocol: IodineMPPTProtocol, t_s: float) -> float:
    if protocol.generation_fn is None:
        return protocol.generation_scale
    val = float(protocol.generation_fn(t_s))
    if not math.isfinite(val) or val < 0.0:
        raise IodineAgingError(
            f"generation_fn returned invalid value {val!r} at t={t_s:.6g} s"
        )
    return val


def _evaluate_mppt_checkpoint(
    device: CompiledIodineDevice1D,
    state: IodineState1D,
    protocol: IodineMPPTProtocol,
    circuit: ExternalCircuitProtocol,
    *,
    cycle_index: int,
    time_s: float,
    stage_name: str,
    cons_res: float,
    tracker: IodineConservationTracker,
    generation_retention: float = 1.0,
    diagnostics_generation_scale: float = 0.0,
    binding: IodineSystem | None = None,
) -> tuple[IodineMPPTCheckpoint, Vector | None]:
    probe = protocol.probe
    probe_generation_scale = probe.generation_scale * generation_retention
    frozen_jv: FrozenChemistryJVProbeResult | None = None
    dynamic_jv: DynamicJVScanProbeResult | None = None
    ext_frozen: ExternalCircuitSteadyResult | None = None
    ext_dynamic: ExternalCircuitJVResult | None = None
    propagated_u: Vector | None = None

    if probe.mode in ("frozen_chemistry_jv", "both"):
        frozen_jv = measure_frozen_chemistry_jv(
            device,
            state,
            probe.voltages_V,
            generation_scale=probe_generation_scale,
            incident_power_W_m2=probe.incident_power_W_m2,
        )
        if _has_external_parasitics(circuit):
            ext_frozen = apply_external_circuit_steady(
                (frozen_jv.voltages_V, frozen_jv.output_current_A_m2),
                circuit,
                incident_power_W_m2=probe.incident_power_W_m2,
            )

    if probe.mode in ("dynamic_jv_scan", "both"):
        dynamic_jv, u_end_scan, scan_ledger = run_dynamic_jv_scan_with_end_state(
            device,
            state,
            probe.voltages_V,
            scan_rate_V_s=probe.scan_rate_V_s,
            generation_scale=probe_generation_scale,
            incident_power_W_m2=probe.incident_power_W_m2,
            bdf_options=protocol.bdf_options,
        )
        if _has_external_parasitics(circuit):
            ext_dynamic = apply_external_circuit(
                (
                    dynamic_jv.voltages_V,
                    dynamic_jv.forward_output_current_A_m2,
                    dynamic_jv.voltages_V[::-1],
                    dynamic_jv.reverse_output_current_A_m2[::-1],
                ),
                circuit,
                incident_power_W_m2=probe.incident_power_W_m2,
            )
        if protocol.propagate_probe_state:
            # Keep main step_ledger timestamps monotonic while conserving mass ledger
            tracker.record_steps(scan_ledger, append_to_ledger=False)
            propagated_u = u_end_scan
            state = device.state(u_end_scan, voltage_V=float(probe.voltages_V[-1]))
            cons_res = tracker.checkpoint_residual(state)

    diag_res = (
        diagnose_iodine_carrier_transport(
            device,
            state,
            generation_scale=diagnostics_generation_scale,
            binding=binding,
        )
        if protocol.collect_diagnostics
        else None
    )

    ckpt = IodineMPPTCheckpoint(
        cycle_index=cycle_index,
        time_s=time_s,
        stage_name=stage_name,
        state=state,
        in_device_iodine_m2=state.total_iodine_inventory_m2,
        cumulative_escaped_iodine_atoms_m2=tracker.cumulative_escaped_iodine_atoms_m2,
        cumulative_immobilized_iodine_atoms_m2=(
            tracker.cumulative_immobilized_iodine_atoms_m2
        ),
        conservation_residual_m2=cons_res,
        external_circuit=circuit,
        frozen_jv=frozen_jv,
        dynamic_jv=dynamic_jv,
        external_frozen_jv=ext_frozen,
        external_dynamic_jv=ext_dynamic,
        diagnostics=diag_res,
        generation_scale=generation_retention,
    )
    return ckpt, propagated_u


def run_iodine_mppt_protocol(
    device: CompiledIodineDevice1D,
    protocol: IodineMPPTProtocol,
    *,
    initial_u: Vector | None = None,
) -> IodineMPPTResult:
    """Execute periodic MPPT tracking with cycle-boundary J-V characterization."""
    t_wall_start = time.monotonic()
    binding = iodine_system(device, constrained_steady=False)

    u_curr, state_curr = initialize_iodine_aging_state(device, initial_u=initial_u)
    inv_0 = state_curr.total_iodine_inventory_m2
    tracker = IodineConservationTracker.for_device(device, state_curr)

    mppt_points: list[IodineMPPTPoint] = []
    checkpoints: list[IodineMPPTCheckpoint] = []

    # Cycle 0 initial characterization checkpoint at t = 0
    circuit_0 = _resolve_external_circuit(
        protocol, time_s=0.0, cycle_index=0, state=state_curr, tracker=tracker
    )
    g_ret_0 = _resolve_generation_retention(
        protocol, time_s=0.0, cycle_index=0, state=state_curr, tracker=tracker
    )
    ckpt_0, prop_u0 = _evaluate_mppt_checkpoint(
        device,
        state_curr,
        protocol,
        circuit_0,
        cycle_index=0,
        time_s=0.0,
        stage_name="initial",
        cons_res=0.0,
        tracker=tracker,
        generation_retention=g_ret_0,
        diagnostics_generation_scale=0.0,
        binding=binding,
    )
    checkpoints.append(ckpt_0)
    if prop_u0 is not None:
        u_curr = prop_u0
        state_curr = ckpt_0.state

    hint_v_junc: float | None = None
    assert protocol.mppt_update_interval_s is not None
    dt_update = float(protocol.mppt_update_interval_s)

    for cycle_idx in range(protocol.n_cycles):
        t_cyc_start = cycle_idx * protocol.cycle_duration_s
        t_cyc_end = (cycle_idx + 1) * protocol.cycle_duration_s
        stage_name = f"mppt_cycle_{cycle_idx + 1}"
        sub_intervals = _cycle_subgrid(t_cyc_start, t_cyc_end, dt_update)

        g_last = 0.0
        for sub_a, sub_b in sub_intervals:
            g_ret_k = _resolve_generation_retention(
                protocol,
                time_s=sub_a,
                cycle_index=cycle_idx,
                state=state_curr,
                tracker=tracker,
            )
            g_k = _eval_generation(protocol, sub_a) * g_ret_k
            g_last = g_k
            circuit_k = _resolve_external_circuit(
                protocol,
                time_s=sub_a,
                cycle_index=cycle_idx,
                state=state_curr,
                tracker=tracker,
            )
            v_junc, v_term, j_dev, j_term, power, eff, u_mpp = (
                _find_frozen_chemistry_mpp_with_state(
                    device,
                    u_curr,
                    generation_scale=g_k,
                    v_min_V=protocol.v_min_V,
                    v_max_V=protocol.v_max_V,
                    coarse_grid_points=protocol.coarse_grid_points,
                    voltage_tolerance_V=protocol.mpp_voltage_tolerance_V,
                    local_bracket_half_width_V=protocol.local_bracket_half_width_V,
                    hint_junction_voltage_V=hint_v_junc,
                    dark_voltage_V=protocol.dark_voltage_V,
                    incident_power_W_m2=protocol.incident_power_W_m2,
                    external_circuit=circuit_k,
                    binding=binding,
                )
            )
            hint_v_junc = v_junc
            mppt_points.append(
                IodineMPPTPoint(
                    time_s=sub_a,
                    cycle_index=cycle_idx,
                    generation_scale=g_k,
                    junction_voltage_V=v_junc,
                    terminal_voltage_V=v_term,
                    device_current_A_m2=j_dev,
                    terminal_current_A_m2=j_term,
                    power_W_m2=power,
                    efficiency=eff,
                    series_resistance_ohm_m2=circuit_k.series_resistance_ohm_m2,
                    shunt_resistance_ohm_m2=circuit_k.shunt_resistance_ohm_m2,
                    in_device_iodine_m2=state_curr.total_iodine_inventory_m2,
                    cumulative_escaped_iodine_atoms_m2=(
                        tracker.cumulative_escaped_iodine_atoms_m2
                    ),
                    cumulative_immobilized_iodine_atoms_m2=(
                        tracker.cumulative_immobilized_iodine_atoms_m2
                    ),
                )
            )

            def _v_hold(_t: float, _v: float = v_junc) -> float:
                return _v

            def _g_hold(_t: float, _g: float = g_k) -> float:
                return _g

            u_curr, state_curr, cons_res, _ = advance_iodine_interval(
                device,
                u_mpp,
                start_s=sub_a,
                end_s=sub_b,
                voltage_fn=_v_hold,
                generation_fn=_g_hold,
                bdf_options=protocol.bdf_options,
                max_step_s=protocol.max_step_s,
                stage_name=stage_name,
                tracker=tracker,
            )

        circuit_end = _resolve_external_circuit(
            protocol,
            time_s=t_cyc_end,
            cycle_index=cycle_idx + 1,
            state=state_curr,
            tracker=tracker,
        )
        g_ret_end = _resolve_generation_retention(
            protocol,
            time_s=t_cyc_end,
            cycle_index=cycle_idx + 1,
            state=state_curr,
            tracker=tracker,
        )
        ckpt_end, prop_u = _evaluate_mppt_checkpoint(
            device,
            state_curr,
            protocol,
            circuit_end,
            cycle_index=cycle_idx + 1,
            time_s=t_cyc_end,
            stage_name=stage_name,
            cons_res=cons_res,
            tracker=tracker,
            generation_retention=g_ret_end,
            diagnostics_generation_scale=g_last,
            binding=binding,
        )
        checkpoints.append(ckpt_end)
        if prop_u is not None:
            u_curr = prop_u
            state_curr = ckpt_end.state

    # Record closing MPPT operating point at total_duration_s
    t_final = protocol.total_duration_s
    g_ret_final = _resolve_generation_retention(
        protocol,
        time_s=t_final,
        cycle_index=protocol.n_cycles,
        state=state_curr,
        tracker=tracker,
    )
    g_final = _eval_generation(protocol, t_final) * g_ret_final
    circuit_final = _resolve_external_circuit(
        protocol,
        time_s=t_final,
        cycle_index=protocol.n_cycles,
        state=state_curr,
        tracker=tracker,
    )
    v_j_f, v_t_f, j_d_f, j_t_f, p_f, eff_f = find_frozen_chemistry_mpp(
        device,
        u_curr,
        generation_scale=g_final,
        v_min_V=protocol.v_min_V,
        v_max_V=protocol.v_max_V,
        coarse_grid_points=protocol.coarse_grid_points,
        voltage_tolerance_V=protocol.mpp_voltage_tolerance_V,
        local_bracket_half_width_V=protocol.local_bracket_half_width_V,
        hint_junction_voltage_V=hint_v_junc,
        dark_voltage_V=protocol.dark_voltage_V,
        incident_power_W_m2=protocol.incident_power_W_m2,
        external_circuit=circuit_final,
        binding=binding,
    )
    mppt_points.append(
        IodineMPPTPoint(
            time_s=t_final,
            cycle_index=protocol.n_cycles,
            generation_scale=g_final,
            junction_voltage_V=v_j_f,
            terminal_voltage_V=v_t_f,
            device_current_A_m2=j_d_f,
            terminal_current_A_m2=j_t_f,
            power_W_m2=p_f,
            efficiency=eff_f,
            series_resistance_ohm_m2=circuit_final.series_resistance_ohm_m2,
            shunt_resistance_ohm_m2=circuit_final.shunt_resistance_ohm_m2,
            in_device_iodine_m2=state_curr.total_iodine_inventory_m2,
            cumulative_escaped_iodine_atoms_m2=(
                tracker.cumulative_escaped_iodine_atoms_m2
            ),
            cumulative_immobilized_iodine_atoms_m2=(
                tracker.cumulative_immobilized_iodine_atoms_m2
            ),
        )
    )

    return IodineMPPTResult(
        protocol_sha256=protocol.sha256,
        device_sha256=device.identity,
        reference_iodine_inventory_m2=inv_0,
        mppt_points=tuple(mppt_points),
        checkpoints=tuple(checkpoints),
        step_ledger=tuple(tracker.step_ledger),
        max_relative_conservation_error=tracker.max_relative_conservation_error,
        completed=True,
        wall_s=time.monotonic() - t_wall_start,
        scientific_qualification=False,
    )
