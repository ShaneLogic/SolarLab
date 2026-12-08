"""Adaptive physical-storage BDF1/2 time integration for 1D iodine aging systems.

Reuses SolarLab's shared :func:`~solarlab.solvers.time.bdf.solve_bdf` and
:func:`~solarlab.solvers.nonlinear.newton.solve_newton` drivers while keeping
iodine transient stepping cleanly separated from steady-state nonlinear solves
and experiment-layer protocol orchestration.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace as _dc_replace
import math

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import diags

from solarlab.contracts import Vector, frozen_array
from solarlab.contracts.units import ELEMENTARY_CHARGE_C as Q
from solarlab.equations.assembly.iodine_1d import (
    AssembledIodine1DProblem,
    iodine_system,
)
from solarlab.equations.iodine_1d import IODIDE_VACANCY, CompiledIodineDevice1D
from solarlab.solvers.nonlinear._iodine_common import (
    carrier_density_basin_lift,
    harmonic_voltage_lift,
    inferred_voltage_V,
    iodine_convergence_norm,
    poisson_weights_with_ions,
    positive_species_gate,
    solve_frozen_chemistry_electronic_1d,
)
from solarlab.solvers.nonlinear.newton import NewtonSettings, factorize, solve_newton
from solarlab.solvers.nonlinear.problem import (
    CallableProblem,
    GateOutcome,
    ResidualScaling,
    SolveBudget,
    SteadyProblem,
    StepControl,
)
from solarlab.solvers.time.bdf import (
    Assessment,
    BDFEvent,
    BDFOptions,
    BDFResult,
    BDFStep,
    solve_bdf,
)

__all__ = [
    "IodineStepAccounting",
    "iodine_bdf_newton_settings",
    "iodine_bdf_seed",
    "iodine_step_accounting",
    "solve_iodine_bdf_transient",
]


@dataclass(frozen=True, slots=True)
class IodineStepAccounting:
    """Per-step conservation and Maxwell current diagnostics."""

    start_s: float
    end_s: float
    dt_s: float
    in_device_iodine_m2: float
    step_escaped_iodine_atoms_m2: float
    step_immobilized_iodine_atoms_m2: float
    step_conservation_residual_m2: float
    terminal_current_A_m2: float
    max_total_current_spread_A_m2: float
    in_device_vacancy_m2: float | None = None
    step_vacancy_conservation_residual_m2: float = 0.0
    step_net_stoichiometry_residual_m2: float = 0.0


def iodine_bdf_newton_settings(
    step: BDFStep,
    *,
    poisson_tolerance: float = 5.0e-9,
    continuity_tolerance_A_m2: float = 2.0e-6,
    chem_flux_tolerance_A_m2: float = 2.0e-8,
    inventory_relative_tolerance: float = 1.0e-10,
    potential_step_V: float = 0.15,
    quasi_fermi_step: float = 2.5,
    chem_coordinate_step: float = 40.0,
    max_iterations: int = 80,
) -> NewtonSettings:
    if not isinstance(step.endpoint, AssembledIodine1DProblem):
        raise TypeError("iodine_bdf_newton_settings requires AssembledIodine1DProblem")
    device = step.endpoint.device
    comp = device.electronic_component
    n_count = device.node_count
    m_count = device.chem_node_count
    chem_slices = device.chem_slices
    n_chem_blocks = len(chem_slices)
    dt_s = max(step.dt_s, 1.0e-30)

    weights: NDArray[np.float64] = np.empty(device.state_size, dtype=np.float64)
    weights[:n_count] = poisson_weights_with_ions(device) / poisson_tolerance
    w_cont = 2.0 * n_count * Q / continuity_tolerance_A_m2
    old_c_s = float(
        np.sum(np.abs(step.history[0].storage_value[n_count : 3 * n_count]))
    )
    carrier_s_ref = max(old_c_s, 1.0e14)
    w_c_step = (2.0 * n_count * dt_s) / (1.0e-9 * carrier_s_ref)
    weights[n_count : 3 * n_count] = min(w_cont, max(w_c_step, 1.0e-20))
    for carrier, offset in (("n", n_count), ("p", 2 * n_count)):
        for side, node in (("left", 0), ("right", n_count - 1)):
            if comp.channel(carrier, side).kind == "fixed_reservoir":
                weights[offset + node] = 1.0e11

    inv_ref = max(
        device.reference_iodine_inventory_m2,
        device.reference_vacancy_inventory_m2
        if device.has_dynamic_vacancy_generation
        else 0.0,
        1.0,
    )
    # Per-species diagonal flux scaling aligned with merit = 0.5 * ||scaled||_2^2:
    # monomer rows stay >=20x above PVK fast-redox ULP (~1.6e-12 A/m^2), while trace I_2
    # enforces 1e-13 A/m^2 (~75x above I_2 ULP) so outgassing equilibrates at every step.
    if step.endpoint.generation_scale > 0.0:
        w_flux = m_count * Q / chem_flux_tolerance_A_m2
        w_step = (m_count * dt_s) / (inventory_relative_tolerance * inv_ref)
        weights[3 * n_count :] = min(w_flux, max(w_step, 1.0e-20))
        assert device.volumetric_mol_escape_s_1 is not None
        vol_mask = device.volumetric_mol_escape_s_1 > 0.0
        if np.any(vol_mask):
            w_vol = min(
                3.0 * m_count * Q / min(chem_flux_tolerance_A_m2, 5.0e-13),
                max(w_step * 4.0e3, 1.0e-20),
            )
            mol_slice = chem_slices["iodine_molecule"]
            weights[mol_slice][vol_mask] = np.maximum(
                weights[mol_slice][vol_mask], w_vol
            )
    else:
        w_flux = 3.0 * m_count * Q / 1.0e-12
        w_step = (6.0 * m_count * dt_s) / (inventory_relative_tolerance * inv_ref)
        weights[3 * n_count :] = min(w_flux, max(w_step, 1.0e-20))

    iodide_step = (
        10.0 if device.steric_site_limit_m3 is not None else chem_coordinate_step
    )
    step_parts = [
        np.full(n_count, potential_step_V),
        np.full(2 * n_count, quasi_fermi_step),
        np.full(m_count, iodide_step),
        np.full(2 * m_count, chem_coordinate_step),
    ]
    if device.has_mobile_vacancy:
        vac_step = (
            10.0 if device.vacancy_site_limit_m3 is not None else chem_coordinate_step
        )
        step_parts.append(np.full(m_count, vac_step))
    max_step = np.concatenate(step_parts)
    lower = np.concatenate(
        (
            np.full(3 * n_count, -math.inf),
            np.full(n_chem_blocks * m_count, -220.0),
        )
    )
    return NewtonSettings(
        scaling=ResidualScaling(weights),
        tolerance=1.0,
        step_control=StepControl(max_step, lower=lower),
        budget=SolveBudget(
            max_iterations=max_iterations,
            max_residual_evaluations=max_iterations * 18,
            max_jacobian_evaluations=max_iterations + 2,
            max_backtracks=16,
        ),
        gates=(positive_species_gate(device, step.endpoint.voltage_V),),
        reuse_jacobian=False,
    )


def _chem_density_basin_lift(
    problem: SteadyProblem,
    device: CompiledIodineDevice1D,
    u: Vector,
    voltage_V: float,
    *,
    freeze_iodide: bool = False,
) -> Vector:
    """Linear-density chemical seed eliminating trace-species Softplus stagnation."""
    n_elec = 3 * device.node_count
    m = device.chem_node_count
    u_cur = np.array(u, dtype=np.float64, copy=True)
    for _ in range(8):
        try:
            _, _, _, cm, c0, c2, mm, m0, m2 = device.fields_and_tangents(
                u_cur, voltage_V=voltage_V
            )
            f_chem = problem.residual(u_cur)[n_elec : n_elec + 3 * m]
            if float(np.max(np.abs(f_chem))) * Q < 1.0e-8:
                break
            if freeze_iodide:
                inv_tan_n = 1.0 / np.concatenate((m0, m2))
                j_neut = problem.jacobian(u_cur)[
                    n_elec + m : n_elec + 3 * m, n_elec + m : n_elec + 3 * m
                ] @ diags(inv_tan_n)
                dc_neut = factorize(j_neut.tocsc()).solve(-f_chem[m:])
                dc = np.concatenate((np.zeros(m, dtype=np.float64), dc_neut))
            else:
                inv_tan = 1.0 / np.concatenate((mm, m0, m2))
                j_chem = problem.jacobian(u_cur)[
                    n_elec : n_elec + 3 * m, n_elec : n_elec + 3 * m
                ] @ diags(inv_tan)
                dc = factorize(j_chem.tocsc()).solve(-f_chem)
        except Exception:
            break
        if not np.all(np.isfinite(dc)):
            break
        cm_n = cm if freeze_iodide else np.maximum(cm + dc[:m], 0.1 * cm)
        c0_n = np.maximum(c0 + dc[m : 2 * m], 0.1 * c0)
        c2_n = np.maximum(c2 + dc[2 * m :], 0.1 * c2)
        if device.steric_site_limit_m3 is not None:
            cm_n = np.minimum(cm_n, 0.999999 * device.steric_site_limit_m3)
        u_cur[n_elec : n_elec + 3 * m] = np.maximum(
            np.concatenate(
                (
                    device.iodide_map.coordinate_from_density(cm_n),
                    device.atom_map.coordinate_from_density(c0_n),
                    device.mol_map.coordinate_from_density(c2_n),
                )
            ),
            -115.0,
        )
    return frozen_array(u_cur)


def iodine_bdf_seed(step: BDFStep) -> Vector:
    """Harmonic potential & BDF-step homotopy lift across voltage/light jumps."""
    if not isinstance(step.endpoint, AssembledIodine1DProblem):
        raise TypeError("iodine_bdf_seed requires AssembledIodine1DProblem")
    prev = step.history[0]
    u_cur = np.array(prev.u, dtype=np.float64, copy=True)
    dev = step.endpoint.device
    u_cur[3 * dev.node_count :] = np.maximum(u_cur[3 * dev.node_count :], -115.0)
    v_prev = inferred_voltage_V(dev, u_cur)
    v_next = step.endpoint.voltage_V
    if abs(v_next - v_prev) > 1.0e-13:
        u_cur = np.array(
            harmonic_voltage_lift(dev, u_cur, v_prev, v_next),
            dtype=np.float64,
            copy=True,
        )

    bdf_norm = iodine_convergence_norm(dev, constrained_steady=False)
    row_norm = iodine_convergence_norm(
        dev, constrained_steady=False, include_net_stoich_sum=False
    )
    base_settings = iodine_bdf_newton_settings(step)
    f_try = step.residual(u_cur)
    scaled_try = base_settings.scaling.scaled(f_try)
    if float(np.max(np.abs(scaled_try[3 * dev.node_count :]))) > 10.0:
        p_comp = dev.electronic_component.parameters
        undoped_bl = (
            max(float(p_comp.donor_density_m3[0]), float(p_comp.acceptor_density_m3[0]))
            < 1.0e22
            and max(
                float(p_comp.donor_density_m3[-1]),
                float(p_comp.acceptor_density_m3[-1]),
            )
            < 1.0e22
        )
        u_cur = np.array(
            _chem_density_basin_lift(
                CallableProblem(step.residual, step.jacobian),
                dev,
                u_cur,
                v_next,
                freeze_iodide=undoped_bl and abs(v_next - v_prev) <= 1.0e-12,
            ),
            dtype=np.float64,
            copy=True,
        )
        f_try = step.residual(u_cur)
        scaled_try = base_settings.scaling.scaled(f_try)

    # Full-Jacobian elemental conservation polish when BDF steps accumulate
    # open outgassing / contact oxidation below the per-row monomer ULP flux cap.
    # Evaluate base row norm (excluding the 2000x net-stoichiometry amplifier) so
    # M2 dynamic-vacancy open-loss steps still enter the polish instead of stalling.
    if (
        dev.has_open_iodine_loss
        and row_norm(scaled_try) <= 1.2
        and (step.dt_s >= 1.0 or bdf_norm(scaled_try) > 1.0)
    ):
        slices = dev.chem_slices
        inv_ref = max(
            dev.reference_iodine_inventory_m2,
            dev.reference_vacancy_inventory_m2 if dev.has_dynamic_vacancy_generation else 0.0,
            1.0,
        )

        def _net_imbalance(f_vec: NDArray[np.float64]) -> float:
            tot = (
                f_vec[slices["iodide"]]
                + f_vec[slices["iodine_atom"]]
                + 2.0 * f_vec[slices["iodine_molecule"]]
            )
            if dev.has_dynamic_vacancy_generation:
                tot = tot - f_vec[slices[IODIDE_VACANCY]]
            return abs(math.fsum(tot.tolist()))

        tot_imb = _net_imbalance(f_try)
        if tot_imb * step.dt_s > 5.0e-11 * inv_ref or bdf_norm(scaled_try) > 1.0:
            for _ in range(2):
                try:
                    du_p = factorize(step.jacobian(u_cur).tocsc()).solve(-f_try)
                except Exception:
                    break
                if not np.all(np.isfinite(du_p)):
                    break
                alpha_p = base_settings.step_control.step_fraction(u_cur, du_p)
                u_next = u_cur + alpha_p * du_p
                if not base_settings.step_control.feasible(u_next):
                    break
                try:
                    f_next = step.residual(u_next)
                except Exception:
                    break
                if not np.all(np.isfinite(f_next)):
                    break
                u_cur = u_next
                f_try = f_next
                tot_imb = _net_imbalance(f_try)
                scaled_try = base_settings.scaling.scaled(f_try)
                if tot_imb * step.dt_s <= 1.0e-11 * inv_ref and bdf_norm(scaled_try) <= 0.8:
                    break
            scaled_try = base_settings.scaling.scaled(f_try)
    scaled_norm = bdf_norm(scaled_try)
    if len(step.history) > 1 or abs(v_next - v_prev) <= 0.05 or scaled_norm <= 1.0e4:
        return frozen_array(u_cur)

    # Discontinuous drive step: homotopy from (0 V, 0 Sun) -> (0 V, g_next) -> (v_next, g_next)
    # on the exact BDFStep while keeping step.history completely untouched!
    g_next = step.endpoint.generation_scale
    cur_v = v_next
    if abs(cur_v) > 1.0e-13:
        u_cur = np.array(
            harmonic_voltage_lift(dev, u_cur, cur_v, 0.0),
            dtype=np.float64,
            copy=True,
        )
        cur_v = 0.0
    cur_g = 0.0
    stages: list[tuple[float, float]] = [(0.0, 0.0)]
    if g_next > 0.0:
        for frac in (1.0e-5, 1.0e-3, 0.03, 0.25, 1.0):
            stages.append((0.0, g_next * frac))
    if abs(v_next) > 1.0e-13:
        n_v = max(1, int(math.ceil(abs(v_next) / 0.08)))
        for k in range(1, n_v + 1):
            stages.append((v_next * (k / n_v), g_next))

    queue: list[tuple[float, float, int]] = [
        (v_s, g_s, 0) for v_s, g_s in reversed(stages)
    ]
    while queue:
        v_s, g_s, depth = queue.pop()
        sub_end = AssembledIodine1DProblem(
            device=dev,
            voltage_V=v_s,
            generation_scale=g_s,
            binding=step.endpoint.binding,
        )
        sub_step = BDFStep(sub_end, step.history, step.end_s, step.order)
        u_try = u_cur
        if abs(v_s - cur_v) > 1.0e-13:
            u_try = np.array(
                harmonic_voltage_lift(dev, u_try, cur_v, v_s),
                dtype=np.float64,
                copy=True,
            )
        if g_s > cur_g:
            u_try = np.array(
                carrier_density_basin_lift(
                    CallableProblem(sub_step.residual, sub_step.jacobian),
                    dev,
                    u_try,
                    v_s,
                ),
                dtype=np.float64,
                copy=True,
            )
        sub_res = solve_newton(
            CallableProblem(sub_step.residual, sub_step.jacobian),
            u_try,
            iodine_bdf_newton_settings(sub_step),
            convergence_norm=bdf_norm,
        )
        if sub_res.accepted:
            u_cur = np.array(sub_res.state, dtype=np.float64, copy=True)
            cur_v, cur_g = v_s, g_s
        elif depth < 6 and (
            abs(v_s - cur_v) > 2.0e-3 or abs(g_s - cur_g) > 1.0e-8
        ):
            v_mid = 0.5 * (cur_v + v_s)
            g_mid = (
                math.sqrt(cur_g * g_s)
                if (cur_g > 0.0 and g_s / cur_g > 4.0)
                else 0.5 * (cur_g + g_s)
            )
            queue.append((v_s, g_s, depth + 1))
            queue.append((v_mid, g_mid, depth + 1))
        else:
            break
    if abs(v_next - cur_v) > 1.0e-13:
        u_cur = np.array(
            harmonic_voltage_lift(dev, u_cur, cur_v, v_next),
            dtype=np.float64,
            copy=True,
        )
    return frozen_array(u_cur)


def iodine_step_accounting(step: BDFStep, u: Vector) -> IodineStepAccounting:
    """Compute exact BDF step iodine inventory balance and Maxwell current spread."""
    if not isinstance(step.endpoint, AssembledIodine1DProblem):
        raise TypeError("iodine_step_accounting requires AssembledIodine1DProblem")
    endpoint = step.endpoint
    device = endpoint.device
    old = step.history[0]
    if not isinstance(old.problem, AssembledIodine1DProblem):
        raise TypeError("history problem must be AssembledIodine1DProblem")

    phys_rate = (
        step.coefficients[0] * endpoint.physical_increment(u, old.problem, old.u) / step.dt_s
    )
    if step.order == 2:
        older = step.history[1]
        assert isinstance(older.problem, AssembledIodine1DProblem)
        phys_rate -= (
            step.coefficients[2]
            * old.problem.physical_increment(old.u, older.problem, older.u)
            / step.dt_s
        )

    slices = device.chem_slices
    d_cm_dt = phys_rate[slices["iodide"]]
    d_c0_dt = phys_rate[slices["iodine_atom"]]
    d_c2_dt = phys_rate[slices["iodine_molecule"]]
    d_iodine_rate_m2_s = math.fsum((d_cm_dt + d_c0_dt + 2.0 * d_c2_dt).tolist())

    brates = endpoint.boundary_rates_m2_s(u)
    esc_atoms_rate = 2.0 * (
        brates["mol_escape_left_m2_s"]
        + brates["mol_escape_right_m2_s"]
        + brates["volumetric_mol_escape_m2_s"]
    )
    immob_rate = 0.0
    if device.left_boundary.contact_reaction_mode in (
        "immobilized_product_sheet",
        "metal_faradaic_corrosion",
    ):
        immob_rate += brates["contact_oxidation_left_m2_s"]
    if device.right_boundary.contact_reaction_mode in (
        "immobilized_product_sheet",
        "metal_faradaic_corrosion",
    ):
        immob_rate += brates["contact_oxidation_right_m2_s"]

    # Discrete BDF balance:
    # - M1 / static: dM_I/dt + esc + immob == 0 and dM_V/dt == 0 separately
    # - M2 (dynamic vacancy generation): d(M_I - M_V)/dt + esc + immob == 0
    step_iodine_res_m2 = (d_iodine_rate_m2_s + esc_atoms_rate + immob_rate) * step.dt_s
    step_vac_res_m2 = 0.0
    d_vac_rate_m2_s = 0.0
    if device.has_mobile_vacancy:
        d_cv_dt = phys_rate[slices[IODIDE_VACANCY]]
        d_vac_rate_m2_s = math.fsum(d_cv_dt.tolist())
        step_vac_res_m2 = d_vac_rate_m2_s * step.dt_s
    step_net_stoich_res_m2 = (
        (d_iodine_rate_m2_s - d_vac_rate_m2_s + esc_atoms_rate + immob_rate) * step.dt_s
        if device.has_mobile_vacancy
        else step_iodine_res_m2
    )
    step_cons_res_m2 = (
        step_net_stoich_res_m2
        if device.has_dynamic_vacancy_generation
        else step_iodine_res_m2
    )

    # Maxwell total current across every interior face: J_cond + dD_face/dt
    j_cond = endpoint.face_conduction_current_A_m2(u)
    cap = device.electronic_component.poisson.face_capacitance_F_m2
    n_count = device.node_count
    dphi_new = np.diff(u[:n_count])
    dphi_old = np.diff(old.u[:n_count])
    dd_dt = step.coefficients[0] * (-cap * (dphi_new - dphi_old)) / step.dt_s
    if step.order == 2:
        dphi_older = np.diff(step.history[1].u[:n_count])
        dd_dt -= step.coefficients[2] * (-cap * (dphi_old - dphi_older)) / step.dt_s
    j_total_faces = j_cond + dd_dt
    dx = np.diff(device.electronic_component.nodes_m)
    j_term = float(math.fsum((dx * j_total_faces).tolist()) / math.fsum(dx.tolist()))
    spread = float(np.max(j_total_faces) - np.min(j_total_faces))

    state = device.state(u, voltage_V=endpoint.voltage_V)
    return IodineStepAccounting(
        start_s=old.time_s,
        end_s=step.end_s,
        dt_s=step.dt_s,
        in_device_iodine_m2=state.total_iodine_inventory_m2,
        step_escaped_iodine_atoms_m2=esc_atoms_rate * step.dt_s,
        step_immobilized_iodine_atoms_m2=immob_rate * step.dt_s,
        step_conservation_residual_m2=step_cons_res_m2,
        terminal_current_A_m2=j_term,
        max_total_current_spread_A_m2=spread,
        in_device_vacancy_m2=state.total_vacancy_inventory_m2,
        step_vacancy_conservation_residual_m2=step_vac_res_m2,
        step_net_stoichiometry_residual_m2=step_net_stoich_res_m2,
    )


def solve_iodine_bdf_transient(
    device: CompiledIodineDevice1D,
    initial_u: Vector,
    interval_s: tuple[float, float],
    *,
    voltage_fn: Callable[[float], float],
    generation_fn: Callable[[float], float],
    options: BDFOptions,
    output_times_s: Sequence[float] | Vector | None = None,
    breakpoints_s: tuple[float, ...] = (),
    events: tuple[BDFEvent, ...] = (),
) -> tuple[BDFResult, tuple[IodineStepAccounting, ...]]:
    """Integrate the assembled 1D iodine system via adaptive BDF1/2."""
    binding = iodine_system(device, constrained_steady=False)
    step_ledger: list[IodineStepAccounting] = []

    start_s = float(interval_s[0])
    v_u0 = inferred_voltage_V(device, initial_u)
    v_start_target = float(voltage_fn(start_s))
    g_start_target = float(generation_fn(start_s))
    all_events = list(events)
    has_start_event = any(ev.time_s == start_s for ev in all_events)
    n_c = device.node_count
    probe_right = AssembledIodine1DProblem(
        device=device,
        voltage_V=v_start_target,
        generation_scale=g_start_target,
        binding=binding,
    )
    elec_jump = False
    if abs(v_u0 - v_start_target) > 1.0e-12:
        elec_jump = True
    else:
        f_e0 = probe_right.residual(initial_u)[n_c : 3 * n_c]
        if float(np.max(np.abs(f_e0))) * Q > 1.0e-3:
            elec_jump = True
    use_auto_start_jump = not has_start_event and elec_jump

    def factory(t_s: float, side: str) -> AssembledIodine1DProblem:
        if use_auto_start_jump and t_s == start_s and side == "left":
            return AssembledIodine1DProblem(
                device=device,
                voltage_V=v_u0,
                generation_scale=0.0,
                binding=binding,
            )
        return AssembledIodine1DProblem(
            device=device,
            voltage_V=float(voltage_fn(t_s)),
            generation_scale=float(generation_fn(t_s)),
            binding=binding,
        )

    if use_auto_start_jump:
        def _start_restart(
            _old_p: object, _new_p: object, left_u: Vector
        ) -> tuple[Vector, Assessment]:
            relaxed_u, _ = solve_frozen_chemistry_electronic_1d(
                device,
                left_u,
                voltage_V=v_start_target,
                generation_scale=g_start_target,
                prev_voltage_V=v_u0,
                binding=binding,
            )
            chem_unchanged = bool(np.array_equal(relaxed_u[3 * n_c :], left_u[3 * n_c :]))
            return relaxed_u, Assessment(
                accounting={
                    "voltage_jump_V": v_start_target - v_u0,
                    "g_jump": g_start_target,
                },
                checks=(
                    GateOutcome(
                        "frozen_chemistry_start_relaxation",
                        chem_unchanged,
                        0.0 if chem_unchanged else 1.0,
                        0.5,
                    ),
                ),
            )

        all_events.insert(
            0, BDFEvent(time_s=start_s, restart=_start_restart, name="initial_drive_step")
        )

    def assess(step: BDFStep, u: Vector) -> Assessment:
        acct = iodine_step_accounting(step, u)
        checks: list[GateOutcome] = []
        if device.has_dynamic_vacancy_generation:
            stoich_ref = max(
                device.reference_iodine_inventory_m2,
                device.reference_vacancy_inventory_m2,
                1.0,
            )
            rel_err = abs(acct.step_net_stoichiometry_residual_m2) / stoich_ref
            step_lim = 1.0e-9
            if (
                isinstance(step.endpoint, AssembledIodine1DProblem)
                and step.endpoint.generation_scale > 0.0
            ):
                step_lim = max(1.0e-9, (6.0e-8 / Q) * step.dt_s / stoich_ref)
            checks.append(
                GateOutcome(
                    "step_net_stoichiometry_conservation",
                    rel_err <= step_lim,
                    rel_err,
                    step_lim,
                )
            )
        else:
            inv_ref = max(device.reference_iodine_inventory_m2, 1.0)
            rel_err = abs(acct.step_conservation_residual_m2) / inv_ref
            step_lim = 1.0e-9
            if (
                isinstance(step.endpoint, AssembledIodine1DProblem)
                and step.endpoint.generation_scale > 0.0
            ):
                step_lim = max(1.0e-9, (6.0e-8 / Q) * step.dt_s / inv_ref)
            checks.append(
                GateOutcome(
                    "step_iodine_conservation", rel_err <= step_lim, rel_err, step_lim
                )
            )
            if device.has_mobile_vacancy:
                vac_ref = max(device.reference_vacancy_inventory_m2, 1.0)
                vac_rel = abs(acct.step_vacancy_conservation_residual_m2) / vac_ref
                vac_lim = max(1.0e-9, (6.0e-8 / Q) * step.dt_s / vac_ref)
                checks.append(
                    GateOutcome(
                        "step_vacancy_conservation", vac_rel <= vac_lim, vac_rel, vac_lim
                    )
                )
        acct_dict: dict[str, float] = {
            "in_device_iodine_m2": acct.in_device_iodine_m2,
            "step_escaped_iodine_atoms_m2": acct.step_escaped_iodine_atoms_m2,
            "step_immobilized_iodine_atoms_m2": acct.step_immobilized_iodine_atoms_m2,
            "step_conservation_residual_m2": acct.step_conservation_residual_m2,
            "terminal_current_A_m2": acct.terminal_current_A_m2,
            "max_total_current_spread_A_m2": acct.max_total_current_spread_A_m2,
            "step_vacancy_conservation_residual_m2": (
                acct.step_vacancy_conservation_residual_m2
            ),
            "step_net_stoichiometry_residual_m2": (
                acct.step_net_stoichiometry_residual_m2
            ),
        }
        if acct.in_device_vacancy_m2 is not None:
            acct_dict["in_device_vacancy_m2"] = acct.in_device_vacancy_m2
        return Assessment(
            accounting=acct_dict,
            checks=tuple(checks),
        )

    out_arr: NDArray[np.float64] | None = (
        None
        if output_times_s is None
        else np.asarray(output_times_s, dtype=np.float64)
    )
    eff_options = options
    if use_auto_start_jump and not device.is_unreactive_limit:
        # Match initial step to fastest active electron-capture rate k_c * n + k_b
        # so step-doubling accepts immediately without burning rejection budget.
        kin = device.kinetics
        comp_f = device.electronic_component
        n_est = max(
            float(
                np.max(comp_f.parameters.conduction_dos_m3[device.chem_node_indices])
            )
            * 1.0e-3,
            1.0e21,
        )
        fast_rate = float(np.max(kin.k_b_s_1 + kin.k_c_m3_s * n_est))
        if fast_rate > 0.0:
            stop_s = float(interval_s[1])
            ulp_floor = (
                16.0 * math.ulp(max(abs(start_s), abs(stop_s), 1.0))
                if start_s != 0.0
                else 0.0
            )
            auto_h0 = max(options.min_step_s * 10.0, ulp_floor, 0.02 / fast_rate)
            if auto_h0 < options.initial_step_s:
                eff_options = _dc_replace(options, initial_step_s=auto_h0)

    bdf_res = solve_bdf(
        factory,
        initial_u,
        interval_s,
        options=eff_options,
        settings=iodine_bdf_newton_settings,
        assess=assess,
        seed=iodine_bdf_seed,
        breakpoints_s=breakpoints_s,
        events=tuple(all_events),
        output_times_s=out_arr,
        convergence_norm=iodine_convergence_norm(device, constrained_steady=False),
    )
    prev_esc_step = 0.0
    prev_immob_step = 0.0
    for attempt in bdf_res.accepted_steps:
        assert attempt.assessment is not None
        acc = attempt.assessment.accounting
        c0_bdf = float(attempt.coefficients[0])
        c2_bdf = float(attempt.coefficients[2]) if attempt.order == 2 else 0.0
        raw_esc = float(acc["step_escaped_iodine_atoms_m2"])
        raw_immob = float(acc["step_immobilized_iodine_atoms_m2"])
        # Exact BDF1/2 flux-storage consistent step increments:
        eff_esc = (c2_bdf * prev_esc_step + raw_esc) / c0_bdf
        eff_immob = (c2_bdf * prev_immob_step + raw_immob) / c0_bdf
        prev_esc_step = eff_esc
        prev_immob_step = eff_immob
        step_ledger.append(
            IodineStepAccounting(
                start_s=attempt.start_s,
                end_s=attempt.end_s,
                dt_s=attempt.end_s - attempt.start_s,
                in_device_iodine_m2=float(acc["in_device_iodine_m2"]),
                step_escaped_iodine_atoms_m2=eff_esc,
                step_immobilized_iodine_atoms_m2=eff_immob,
                step_conservation_residual_m2=float(
                    acc["step_conservation_residual_m2"]
                ),
                terminal_current_A_m2=float(acc["terminal_current_A_m2"]),
                max_total_current_spread_A_m2=float(
                    acc["max_total_current_spread_A_m2"]
                ),
                in_device_vacancy_m2=(
                    float(acc["in_device_vacancy_m2"])
                    if "in_device_vacancy_m2" in acc
                    else None
                ),
                step_vacancy_conservation_residual_m2=float(
                    acc.get("step_vacancy_conservation_residual_m2", 0.0)
                ),
                step_net_stoichiometry_residual_m2=float(
                    acc.get("step_net_stoichiometry_residual_m2", 0.0)
                ),
            )
        )
    return bdf_res, tuple(step_ledger)
