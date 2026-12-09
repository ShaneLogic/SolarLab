"""Shared interval stepping, initialization, and conservation tracking for 1D iodine aging.

Provides dimension-agnostic (3-species and future 4-species) execution
primitives shared between constant-bias multi-stage aging
(:mod:`solarlab.experiments.iodine_aging`) and periodic MPPT tracking
(:mod:`solarlab.experiments.iodine.mppt`) without duplicating BDF stepping
or iodine mass-balance bookkeeping.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace

from solarlab.contracts import Vector, frozen_array
from solarlab.equations.iodine_1d import CompiledIodineDevice1D, IodineState1D
from solarlab.solvers.nonlinear.iodine_1d import (
    solve_frozen_chemistry_electronic_1d,
    solve_iodine_steady_state,
)
from solarlab.solvers.time.bdf import BDFOptions
from solarlab.solvers.time.iodine_bdf import (
    IodineStepAccounting,
    solve_iodine_bdf_transient,
)

__all__ = [
    "IodineAgingError",
    "IodineConservationTracker",
    "advance_iodine_interval",
    "default_aging_bdf_options",
    "initialize_iodine_aging_state",
]


class IodineAgingError(RuntimeError):
    """Raised when an aging trajectory stage or probe fails physical/solver gates."""


def default_aging_bdf_options() -> BDFOptions:
    """Default adaptive BDF options for multi-stage iodine aging protocols."""
    return BDFOptions(
        initial_step_s=1.0e-6,
        min_step_s=1.0e-14,
        max_step_s=200.0,
        relative_tolerance=1.0e-3,
        absolute_tolerance=1.0e11,
        max_steps=800,
    )


@dataclass(slots=True)
class IodineConservationTracker:
    """Cumulative iodine / signed net-stoichiometry inventory accumulator."""

    reference_iodine_inventory_m2: float
    reference_vacancy_inventory_m2: float | None = None
    dynamic_vacancy_generation: bool = False
    cumulative_escaped_iodine_atoms_m2: float = 0.0
    cumulative_immobilized_iodine_atoms_m2: float = 0.0
    max_relative_conservation_error: float = 0.0
    step_ledger: list[IodineStepAccounting] = field(default_factory=list)

    @classmethod
    def for_device(
        cls, device: CompiledIodineDevice1D, initial_state: IodineState1D
    ) -> IodineConservationTracker:
        """Bind conservation auditing to either M1 elemental or M2 net stoichiometry."""
        return cls(
            reference_iodine_inventory_m2=initial_state.total_iodine_inventory_m2,
            reference_vacancy_inventory_m2=initial_state.total_vacancy_inventory_m2,
            dynamic_vacancy_generation=device.has_dynamic_vacancy_generation,
        )

    @property
    def inventory_scale_m2(self) -> float:
        if self.dynamic_vacancy_generation and self.reference_vacancy_inventory_m2 is not None:
            return max(
                self.reference_iodine_inventory_m2,
                self.reference_vacancy_inventory_m2,
                1.0,
            )
        return max(self.reference_iodine_inventory_m2, 1.0)

    @property
    def total_removed_iodine_atoms_m2(self) -> float:
        return (
            self.cumulative_escaped_iodine_atoms_m2
            + self.cumulative_immobilized_iodine_atoms_m2
        )

    @property
    def fractional_iodine_loss(self) -> float:
        return self.total_removed_iodine_atoms_m2 / self.inventory_scale_m2

    def record_steps(
        self,
        steps: Sequence[IodineStepAccounting],
        *,
        append_to_ledger: bool = True,
    ) -> None:
        """Accumulate escaped/immobilized atoms and audit per-step residuals."""
        inv_0 = self.reference_iodine_inventory_m2
        vac_0 = self.reference_vacancy_inventory_m2 or 0.0
        inv_scale = self.inventory_scale_m2
        for acc in steps:
            self.cumulative_escaped_iodine_atoms_m2 += acc.step_escaped_iodine_atoms_m2
            self.cumulative_immobilized_iodine_atoms_m2 += (
                acc.step_immobilized_iodine_atoms_m2
            )
            if self.dynamic_vacancy_generation:
                vac_in = (
                    acc.in_device_vacancy_m2
                    if acc.in_device_vacancy_m2 is not None
                    else vac_0
                )
                tot_res = (
                    (acc.in_device_iodine_m2 - vac_in)
                    + self.cumulative_escaped_iodine_atoms_m2
                    + self.cumulative_immobilized_iodine_atoms_m2
                ) - (inv_0 - vac_0)
                step_res = acc.step_net_stoichiometry_residual_m2
            else:
                tot_res = (
                    acc.in_device_iodine_m2
                    + self.cumulative_escaped_iodine_atoms_m2
                    + self.cumulative_immobilized_iodine_atoms_m2
                ) - inv_0
                step_res = acc.step_conservation_residual_m2
            self.max_relative_conservation_error = max(
                self.max_relative_conservation_error,
                abs(tot_res) / inv_scale,
                abs(step_res) / inv_scale,
            )
            if append_to_ledger:
                self.step_ledger.append(acc)

    def checkpoint_residual(self, state: IodineState1D) -> float:
        """Return elemental iodine or signed net-stoichiometry closure residual."""
        if self.dynamic_vacancy_generation:
            vac_0 = self.reference_vacancy_inventory_m2 or 0.0
            vac_in = (
                state.total_vacancy_inventory_m2
                if state.total_vacancy_inventory_m2 is not None
                else vac_0
            )
            cons_res = (
                (state.total_iodine_inventory_m2 - vac_in)
                + self.cumulative_escaped_iodine_atoms_m2
                + self.cumulative_immobilized_iodine_atoms_m2
            ) - (self.reference_iodine_inventory_m2 - vac_0)
        else:
            cons_res = (
                state.total_iodine_inventory_m2
                + self.cumulative_escaped_iodine_atoms_m2
                + self.cumulative_immobilized_iodine_atoms_m2
            ) - self.reference_iodine_inventory_m2
        self.max_relative_conservation_error = max(
            self.max_relative_conservation_error,
            abs(cons_res) / self.inventory_scale_m2,
        )
        return cons_res


def initialize_iodine_aging_state(
    device: CompiledIodineDevice1D,
    *,
    initial_u: Vector | None = None,
    initial_voltage_V: float = 0.0,
) -> tuple[Vector, IodineState1D]:
    """Prepare the dark-equilibrium or relaxed open-boundary starting state."""
    if initial_u is None:
        if not device.has_open_iodine_loss:
            eq = solve_iodine_steady_state(device, voltage_V=0.0, generation_scale=0.0)
            if not eq.converged or eq.state is None:
                raise IodineAgingError(
                    f"Initial dark equilibrium failed: {eq.termination}"
                )
            u_curr = eq.state.u
            v_curr = 0.0
        else:
            u_base = device.initial_coordinates(voltage_V=0.0)
            u_curr, _ = solve_frozen_chemistry_electronic_1d(
                device,
                u_base,
                voltage_V=0.0,
                generation_scale=0.0,
                prev_voltage_V=0.0,
            )
            v_curr = 0.0
    else:
        u_curr = frozen_array(initial_u)
        v_curr = float(initial_voltage_V)

    state_0 = device.state(u_curr, voltage_V=v_curr)
    return u_curr, state_0


def advance_iodine_interval(
    device: CompiledIodineDevice1D,
    u_curr: Vector,
    *,
    start_s: float,
    end_s: float,
    voltage_fn: Callable[[float], float],
    generation_fn: Callable[[float], float],
    bdf_options: BDFOptions,
    max_step_s: float,
    stage_name: str,
    tracker: IodineConservationTracker,
) -> tuple[Vector, IodineState1D, float, tuple[IodineStepAccounting, ...]]:
    """Advance one aging sub-interval via BDF and update conservation accounting."""
    t0 = float(start_s)
    t1 = float(end_s)
    dt_span = t1 - t0
    if dt_span <= 0.0:
        raise IodineAgingError(
            f"Aging stage {stage_name!r} received non-positive span "
            f"[{start_s:.3g}, {end_s:.3g}] s"
        )
    stg_opts = replace(
        bdf_options,
        initial_step_s=min(bdf_options.initial_step_s, dt_span * 0.5),
        max_step_s=min(bdf_options.max_step_s, float(max_step_s), dt_span),
    )
    # Integrate in local elapsed time tau in [0, dt_span] so fast picosecond
    # chemical restart steps never underflow float64 ULP at multi-hour t0.
    if t0 == 0.0:
        local_v_fn = voltage_fn
        local_g_fn = generation_fn
    else:

        def local_v_fn(tau: float) -> float:
            return voltage_fn(t0 + tau)

        def local_g_fn(tau: float) -> float:
            return generation_fn(t0 + tau)

    bdf_res, raw_ledger = solve_iodine_bdf_transient(
        device,
        u_curr,
        (0.0, dt_span),
        voltage_fn=local_v_fn,
        generation_fn=local_g_fn,
        options=stg_opts,
    )
    if not bdf_res.completed:
        raise IodineAgingError(
            f"Aging stage {stage_name!r} failed on [{start_s:.3g}, {end_s:.3g}] s: "
            f"{bdf_res.termination}"
        )
    if t0 == 0.0:
        sub_ledger = raw_ledger
    else:
        sub_ledger = tuple(
            replace(acc, start_s=t0 + acc.start_s, end_s=t0 + acc.end_s)
            for acc in raw_ledger
        )
    tracker.record_steps(sub_ledger)
    u_next = bdf_res.accepted_coordinates[-1]
    st_end = device.state(u_next, voltage_V=float(voltage_fn(t1)))
    cons_res = tracker.checkpoint_residual(st_end)
    return u_next, st_end, cons_res, sub_ledger
