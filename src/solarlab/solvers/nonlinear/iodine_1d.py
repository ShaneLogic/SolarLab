"""Steady-state and frozen-chemistry nonlinear adapters for 1D iodine aging systems.

Adaptive BDF1/2 time integration lives in
:mod:`solarlab.solvers.time.iodine_bdf` and is thinly re-exported here to
preserve backwards-compatible public imports.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray

from solarlab.contracts import Vector, frozen_array
from solarlab.contracts.units import ELEMENTARY_CHARGE_C as Q
from solarlab.equations.assembly.iodine_1d import (
    AssembledConstrainedIodine1DProblem,
    AssembledIodine1DProblem,
    iodine_system,
)
from solarlab.equations.iodine_1d import (
    IODIDE_VACANCY,
    CompiledIodineDevice1D,
    IodineState1D,
)
from solarlab.solvers.nonlinear._iodine_common import (
    carrier_density_basin_lift,
    harmonic_voltage_lift,
    iodine_convergence_norm,
    poisson_weights_with_ions,
    positive_species_gate,
    solve_frozen_chemistry_electronic_1d,
)
from solarlab.solvers.nonlinear.newton import (
    NewtonResult,
    NewtonSettings,
    Termination,
    solve_newton,
)
from solarlab.solvers.nonlinear.problem import (
    CallableProblem,
    ResidualScaling,
    SolveBudget,
    StepControl,
)
from solarlab.solvers.nonlinear.production import POISSON_CONTACT_BALANCE_V1
from solarlab.solvers.nonlinear.steady_1d import SteadyOptions, solve_equilibrium
from solarlab.solvers.time.bdf import BDFOptions, solve_bdf
from solarlab.solvers.time.iodine_bdf import (
    IodineStepAccounting,
    iodine_bdf_newton_settings,
    iodine_bdf_seed,
    iodine_step_accounting,
    solve_iodine_bdf_transient,
)

__all__ = [
    "IodineSteadyOptions",
    "IodineSteadyResult",
    "IodineStepAccounting",
    "iodine_bdf_newton_settings",
    "iodine_bdf_seed",
    "iodine_convergence_norm",
    "iodine_steady_newton_settings",
    "iodine_step_accounting",
    "solve_frozen_chemistry_electronic_1d",
    "solve_iodine_bdf_transient",
    "solve_iodine_steady_state",
]


@dataclass(frozen=True, slots=True)
class IodineSteadyOptions:
    """Controls for closed-domain 1D iodine steady-state solves."""

    poisson_tolerance: float = 5.0e-9
    continuity_tolerance_A_m2: float = 2.0e-6
    chem_flux_tolerance_A_m2: float = 5.0e-9
    inventory_relative_tolerance: float = 1.0e-12
    contact_log_tolerance: float = 1.0e-11
    potential_step_V: float = 0.15
    quasi_fermi_step: float = 2.5
    chem_coordinate_step: float = 40.0
    max_iterations: int = 120
    max_backtracks: int = 16
    wall_s: float = 30.0
    continuation_steps: int = 6


@dataclass(frozen=True, slots=True)
class IodineSteadyResult:
    """Converged or failed closed-domain 1D iodine steady-state result."""

    converged: bool
    state: IodineState1D | None
    current_density_A_m2: float
    termination: str
    scaled_residual: float
    iterations: int
    newton: NewtonResult


def iodine_steady_newton_settings(
    device: CompiledIodineDevice1D,
    *,
    voltage_V: float,
    inventory_node: int = 0,
    options: IodineSteadyOptions = IodineSteadyOptions(),
) -> NewtonSettings:
    comp = device.electronic_component
    n_count = device.node_count
    m_count = device.chem_node_count
    slices = device.chem_slices
    n_chem_blocks = len(slices)
    weights: NDArray[np.float64] = np.empty(device.state_size, dtype=np.float64)

    weights[:n_count] = poisson_weights_with_ions(device) / options.poisson_tolerance
    weights[n_count : 3 * n_count] = (
        2.0 * n_count * Q / options.continuity_tolerance_A_m2
    )
    for carrier, offset in (("n", n_count), ("p", 2 * n_count)):
        for side, node in (("left", 0), ("right", n_count - 1)):
            if comp.channel(carrier, side).kind == "fixed_reservoir":
                weights[offset + node] = 1.0 / options.contact_log_tolerance

    chem_w = m_count * Q / options.chem_flux_tolerance_A_m2
    weights[3 * n_count :] = chem_w

    inv_ref = max(device.reference_iodine_inventory_m2, 1.0)
    if device.has_dynamic_vacancy_generation:
        stoich_ref = max(
            device.reference_iodine_inventory_m2,
            device.reference_vacancy_inventory_m2,
            1.0,
        )
        weights[slices["iodide"].start + inventory_node] = 1.0 / (
            options.inventory_relative_tolerance * stoich_ref
        )
    elif device.is_unreactive_limit:
        sp_refs = device.reference_species_inventories_m2
        for sp, sl in slices.items():
            if sp == IODIDE_VACANCY:
                continue
            ref_sp = max(sp_refs[sp], 1.0)
            weights[sl.start + inventory_node] = 1.0 / (
                options.inventory_relative_tolerance * ref_sp
            )
    else:
        weights[slices["iodide"].start + inventory_node] = 1.0 / (
            options.inventory_relative_tolerance * inv_ref
        )

    if device.has_mobile_vacancy and not device.has_dynamic_vacancy_generation:
        assert (
            device.vacancy_diffusivity_faces_m2_s is not None
            and device.initial_vacancy_m3 is not None
        )
        vac_sl = slices[IODIDE_VACANCY]
        if np.all(device.vacancy_diffusivity_faces_m2_s == 0.0):
            ref_cv = np.maximum(device.initial_vacancy_m3, 1.0)
            weights[vac_sl] = 1.0 / (options.inventory_relative_tolerance * ref_cv)
        else:
            vac_ref = max(device.reference_vacancy_inventory_m2, 1.0)
            weights[vac_sl.start + inventory_node] = 1.0 / (
                options.inventory_relative_tolerance * vac_ref
            )

    iodide_step = (
        10.0 if device.steric_site_limit_m3 is not None else options.chem_coordinate_step
    )
    step_parts = [
        np.full(n_count, options.potential_step_V),
        np.full(2 * n_count, options.quasi_fermi_step),
        np.full(m_count, iodide_step),
        np.full(2 * m_count, options.chem_coordinate_step),
    ]
    if device.has_mobile_vacancy:
        vac_step = (
            10.0
            if device.vacancy_site_limit_m3 is not None
            else options.chem_coordinate_step
        )
        step_parts.append(np.full(m_count, vac_step))
    max_step = np.concatenate(step_parts)
    budget = SolveBudget(
        max_iterations=options.max_iterations,
        max_residual_evaluations=options.max_iterations * (options.max_backtracks + 2),
        max_jacobian_evaluations=options.max_iterations + 2,
        max_backtracks=options.max_backtracks,
    )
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
        budget=budget,
        gates=(positive_species_gate(device, voltage_V),),
        reuse_jacobian=False,
    )


def _local_steady_iodine_coordinates(
    device: CompiledIodineDevice1D,
    elec_u: Vector,
    voltage_V: float,
    *,
    cell_total_iodine_m3: Vector | None = None,
) -> Vector:
    """Closed-form local photochemical steady seed conserving cell iodine."""
    if device.is_unreactive_limit:
        return device.initial_coordinates(voltage_V=voltage_V, electronic_u=elec_u)
    _, n_full, p_full = device.electronic_component.fields(elec_u, voltage_V=voltage_V)
    idx = device.chem_node_indices
    n = n_full[idx]
    p = p_full[idx]
    kin = device.kinetics
    assert kin.n_1_iodine_m3 is not None and kin.k_e_3body_m6_s is not None
    reversible = kin.thermodynamic_mode == "wegscheider_detailed_balance"
    n1 = kin.n_1_iodine_m3 if reversible else np.zeros_like(n)
    k_diss = kin.K_diss_m3

    # Monomer quasi-steady ratio r0 = c_0 / c_-
    denom_0 = kin.k_b_s_1 + kin.k_c_m3_s * n
    r0 = np.where(
        denom_0 > 0.0,
        (kin.k_a_m3_s * p + kin.k_c_m3_s * n1) / np.maximum(denom_0, 1.0e-30),
        0.0,
    )

    # Dimer quasi-steady quadratic coefficient q2 = c_2 / c_-^2
    if kin.reaction_e_order == "bimolecular_n":
        if reversible:
            ke_eff = kin.k_e_m3_s / np.maximum(n + kin.n_e_star_m3, 1.0e-30)
            ke_fwd = ke_eff * (n * n)
        else:
            ke_eff = np.zeros_like(n)
            ke_fwd = kin.k_e_m3_s * n
    else:
        ke_eff = kin.k_e_3body_m6_s if reversible else np.zeros_like(n)
        ke_fwd = kin.k_e_3body_m6_s * (n * n)

    assert device.volumetric_mol_escape_s_1 is not None
    alpha_e = (n1 * n1) / k_diss if reversible else np.zeros_like(n)
    num_2 = kin.k_d_m3_s * (r0 * r0) + ke_eff * alpha_e
    den_2 = (
        (kin.k_d_m3_s * k_diss if reversible else 0.0)
        + ke_fwd
        + device.volumetric_mol_escape_s_1
    )
    q2 = np.where(den_2 > 0.0, num_2 / np.maximum(den_2, 1.0e-30), 0.0)

    c_tot = (
        device.initial_total_iodine_atoms_m3
        if cell_total_iodine_m3 is None
        else cell_total_iodine_m3
    )
    lin_b = 1.0 + r0
    disc = np.sqrt(lin_b * lin_b + 8.0 * q2 * c_tot)
    cm = (2.0 * c_tot) / (lin_b + disc)
    # Clamp trace c0, c2 at vacuum_floor_m3 so coordinates stay O(1) while
    # keeping residual << 1.0 and adjusting cm to conserve c_tot!
    floor_0 = getattr(device.atom_map, "vacuum_floor_m3", 1.0)
    floor_2 = getattr(device.mol_map, "vacuum_floor_m3", 1.0)
    c0 = np.maximum(r0 * cm, floor_0 * 1.0e-3)
    c2 = np.maximum(q2 * (cm * cm), floor_2 * 1.0e-3)
    cm = np.maximum(c_tot - c0 - 2.0 * c2, c_tot * 0.5)

    chem_parts = [
        device.iodide_map.coordinate_from_density(cm),
        device.atom_map.coordinate_from_density(c0),
        device.mol_map.coordinate_from_density(c2),
    ]
    if device.has_mobile_vacancy:
        assert device.vacancy_map is not None and device.initial_vacancy_m3 is not None
        chem_parts.append(
            device.vacancy_map.coordinate_from_density(device.initial_vacancy_m3)
        )
    u_chem = np.concatenate(chem_parts)
    return frozen_array(np.concatenate((elec_u, u_chem)))


def _poisson_boltzmann_dark_seed_dynamic_vacancy(
    device: CompiledIodineDevice1D,
) -> Vector:
    """Exact coupled 1D PB + Wegscheider dark equilibrium seed for M2 Frenkel stacks."""
    comp = device.electronic_component
    n_count = device.node_count
    idx = device.chem_node_indices
    w_chem = device.chem_geometry.cell_measures_m
    w_e = comp.geometry.cell_measures_m
    vt = comp.thermal_voltage_V
    l_pot, r_pot = comp.contact_potentials(0.0)
    phi = l_pot + (r_pot - l_pot) * (
        (comp.nodes_m - comp.nodes_m[0]) / comp.geometry.extent_m
    )
    k_part_m = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_minus_faces)))
    )
    k_part_0 = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_atom_faces)))
    )
    k_part_2 = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_mol_faces)))
    )
    assert (
        device.log_partition_vacancy_faces is not None
        and device.vacancy_map is not None
        and device.kinetics.k_f_s_1 is not None
        and device.kinetics.k_minus_f_m3_s is not None
        and device.kinetics.N_lat_m3 is not None
    )
    k_part_v = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_vacancy_faces)))
    )
    kin = device.kinetics
    assert (
        kin.k_f_s_1 is not None
        and kin.k_minus_f_m3_s is not None
        and kin.N_lat_m3 is not None
    )
    kf_arr = kin.k_f_s_1
    kmf_arr = kin.k_minus_f_m3_s
    n_lat = kin.N_lat_m3
    act_fr = (kf_arr > 0.0) & (kmf_arr > 0.0) & (n_lat > 0.0)
    ref_fr = int(np.flatnonzero(act_fr)[len(np.flatnonzero(act_fr)) // 2])
    finite_depl = kin.frenkel_lattice_closure == "finite_site_depletion"
    kappa_ref = float(kf_arr[ref_fr] / kmf_arr[ref_fr])
    k_fr_ref = kappa_ref * float(n_lat[ref_fr])
    q_net_0 = device.reference_net_stoichiometry_m2
    use_weg = (
        kin.n_1_iodine_m3 is not None and bool(np.any(kin.n_1_iodine_m3 > 0.0))
    )
    j_disp = comp.poisson.jacobian().toarray()
    ratio = device.chem_weight_ratio

    def _eval_populations(
        phi_in: NDArray[np.float64],
    ) -> tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        float,
        float,
        float,
    ]:
        u_e_loc = np.concatenate((phi_in, np.zeros(2 * n_count)))
        _, n_loc, p_loc = comp.fields(u_e_loc, voltage_V=0.0)
        phi_max = float(np.max(phi_in[idx]))
        bm_loc = k_part_m * np.exp((phi_in[idx] - phi_max) / vt)
        if use_weg:
            assert kin.n_1_iodine_m3 is not None
            act = kin.n_1_iodine_m3 > 0.0
            fa = ref_fr if bool(act[ref_fr]) else int(np.flatnonzero(act)[0])
            b0_unit = float(
                (bm_loc[fa] * kin.n_1_iodine_m3[fa])
                / (n_loc[idx[fa]] * k_part_0[fa])
            )
            b0_loc = b0_unit * k_part_0
            kd0 = float(kin.K_diss_m3[fa]) / ((k_part_0[fa] ** 2) / k_part_2[fa])
            b2_loc = ((b0_unit * b0_unit) / kd0) * k_part_2
        else:
            b0_loc = np.zeros_like(bm_loc)
            b2_loc = np.zeros_like(bm_loc)

        a1 = float(np.sum(w_chem * (bm_loc + b0_loc)))
        q2 = float(np.sum(2.0 * w_chem * b2_loc))
        bv_tilde = (
            k_fr_ref
            * k_part_v
            / (float(k_part_m[ref_fr]) * float(k_part_v[ref_fr]))
        ) * np.exp(-(phi_in[idx] - phi_max) / vt)
        a_v = float(np.sum(w_chem * bv_tilde))

        disc0 = math.sqrt(q_net_0 * q_net_0 + 4.0 * a1 * a_v)
        alpha_seed = (
            (q_net_0 + disc0) / (2.0 * a1)
            if q_net_0 >= 0.0
            else (2.0 * a_v) / max(disc0 - q_net_0, 1.0e-300)
        )
        log_a = math.log(max(alpha_seed, 1.0e-300))
        for _ in range(40):
            alpha_val = math.exp(log_a)
            if finite_depl:
                cv_loc = (n_lat * kappa_ref) / (kappa_ref + alpha_val * bm_loc)
                cv_eff_loc = cv_loc * (1.0 - cv_loc / np.maximum(n_lat, 1.0))
            else:
                cv_loc = bv_tilde / alpha_val
                cv_eff_loc = cv_loc
            g_val = (
                q2 * (alpha_val * alpha_val)
                + a1 * alpha_val
                - float(np.sum(w_chem * cv_loc))
                - q_net_0
            )
            dg_dlog = (
                2.0 * q2 * (alpha_val * alpha_val)
                + a1 * alpha_val
                + float(np.sum(w_chem * cv_eff_loc))
            )
            scale = max(abs(q_net_0), a1 * alpha_val, float(np.sum(w_chem * cv_loc)), 1.0)
            if abs(g_val) <= 1.0e-14 * scale:
                break
            log_a += max(-5.0, min(5.0, -g_val / max(dg_dlog, 1.0e-300)))
        alpha_val = math.exp(log_a)
        cm_loc = alpha_val * bm_loc
        c0_loc = alpha_val * b0_loc
        c2_loc = (alpha_val * alpha_val) * b2_loc
        if finite_depl:
            cv_loc = (n_lat * kappa_ref) / (kappa_ref + cm_loc)
            cv_eff_loc = cv_loc * (1.0 - cv_loc / np.maximum(n_lat, 1.0))
        else:
            cv_loc = bv_tilde / alpha_val
            cv_eff_loc = cv_loc
        dg_dalpha = (
            2.0 * q2 * alpha_val
            + a1
            + float(np.sum(w_chem * cv_eff_loc)) / alpha_val
        )
        return (
            n_loc,
            p_loc,
            cm_loc,
            c0_loc,
            c2_loc,
            cv_loc,
            cv_eff_loc,
            alpha_val,
            dg_dalpha,
            phi_max,
        )

    for _ in range(120):
        n, p, cm, _, _, cv, cv_eff, alpha, dg_dalpha, _ = _eval_populations(phi)
        rho = device.charge_ledger(n, p, cm, c_vacancy_m3=cv).space_charge_C_m3()
        f_phi = comp.poisson.residual(phi, rho, l_pot, r_pot)
        if float(np.max(np.abs(f_phi[1:-1]))) < 1.0e-13:
            break
        j_pb = j_disp.copy()
        diag_sc = -Q * w_e * (n + p) / vt
        diag_sc[idx] -= Q * w_e[idx] * ratio * (cm + cv_eff) / vt
        diag_sc[0] = 0.0
        diag_sc[-1] = 0.0
        j_pb += np.diag(diag_sc)
        d_alpha_dphi = -(w_chem * (cm + cv_eff)) / (vt * max(dg_dalpha, 1.0e-300))
        row_vec = -Q * w_e[idx] * ratio * ((cm + cv_eff) / max(alpha, 1.0e-300))
        if int(idx[0]) == 0:
            row_vec[0] = 0.0
        if int(idx[-1]) == n_count - 1:
            row_vec[-1] = 0.0
        j_pb[np.ix_(idx, idx)] += np.outer(row_vec, d_alpha_dphi)
        dphi = -np.linalg.solve(j_pb, f_phi)
        norm0 = float(np.linalg.norm(f_phi[1:-1]))
        step = min(1.0, (2.0 * vt) / max(float(np.max(np.abs(dphi))), 1.0e-30))
        for _ in range(12):
            phi_try = phi + step * dphi
            n_t, p_t, cm_t, _, _, cv_t, _, _, _, _ = _eval_populations(phi_try)
            rho_t = device.charge_ledger(
                n_t, p_t, cm_t, c_vacancy_m3=cv_t
            ).space_charge_C_m3()
            f_t = comp.poisson.residual(phi_try, rho_t, l_pot, r_pot)
            if float(np.linalg.norm(f_t[1:-1])) < norm0:
                break
            step *= 0.5
        phi = phi + step * dphi

    _, _, cm, c0, c2, cv, _, _, _, _ = _eval_populations(phi)
    u_e = np.concatenate((phi, np.zeros(2 * n_count)))
    cm = np.maximum(cm, 1.0)
    c0 = np.maximum(c0 if use_weg else device.initial_atom_m3, 1.0)
    c2 = np.maximum(c2 if use_weg else device.initial_mol_m3, 1.0)
    cv = np.maximum(cv, 1.0)
    return frozen_array(
        np.concatenate(
            (
                u_e,
                device.iodide_map.coordinate_from_density(cm),
                device.atom_map.coordinate_from_density(c0),
                device.mol_map.coordinate_from_density(c2),
                device.vacancy_map.coordinate_from_density(cv),
            )
        )
    )


def _poisson_boltzmann_dark_seed(device: CompiledIodineDevice1D) -> Vector:
    """Grand-canonical 1D Poisson-Boltzmann + Wegscheider dark equilibrium seed."""
    if (
        device.has_dynamic_vacancy_generation
        and device.kinetics.thermodynamic_mode == "wegscheider_detailed_balance"
        and device.kinetics.k_f_s_1 is not None
        and device.kinetics.k_minus_f_m3_s is not None
        and device.kinetics.N_lat_m3 is not None
        and bool(
            np.any(
                (device.kinetics.k_f_s_1 > 0.0)
                & (device.kinetics.k_minus_f_m3_s > 0.0)
                & (device.kinetics.N_lat_m3 > 0.0)
            )
        )
    ):
        return _poisson_boltzmann_dark_seed_dynamic_vacancy(device)
    comp = device.electronic_component
    n_count = device.node_count
    idx = device.chem_node_indices
    w_chem = device.chem_geometry.cell_measures_m
    w_e = comp.geometry.cell_measures_m
    vt = comp.thermal_voltage_V
    l_pot, r_pot = comp.contact_potentials(0.0)
    phi = l_pot + (r_pot - l_pot) * (
        (comp.nodes_m - comp.nodes_m[0]) / comp.geometry.extent_m
    )
    k_part_m = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_minus_faces)))
    )
    k_part_0 = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_atom_faces)))
    )
    k_part_2 = np.exp(
        np.concatenate(([0.0], np.cumsum(device.log_partition_mol_faces)))
    )
    mobile_vac = device.has_mobile_vacancy
    vac_diffuses = False
    k_part_v: NDArray[np.float64] = np.ones_like(k_part_m)
    m_vac = 0.0
    cv_fixed: NDArray[np.float64] | None = None
    if mobile_vac:
        assert (
            device.vacancy_diffusivity_faces_m2_s is not None
            and device.log_partition_vacancy_faces is not None
            and device.vacancy_map is not None
            and device.initial_vacancy_m3 is not None
        )
        vac_diffuses = bool(np.all(device.vacancy_diffusivity_faces_m2_s > 0.0))
        k_part_v = np.exp(
            np.concatenate(([0.0], np.cumsum(device.log_partition_vacancy_faces)))
        )
        m_vac = device.reference_vacancy_inventory_m2
        u_ref = device.initial_chem_coordinates()
        m_c = device.chem_node_count
        cv_fixed = np.asarray(
            device.vacancy_map.density_m3(u_ref[3 * m_c : 4 * m_c]), dtype=np.float64
        )

    m_tot = device.reference_iodine_inventory_m2
    m_minus_only = device.reference_species_inventories_m2["iodide"]
    j_disp = comp.poisson.jacobian().toarray()
    ratio = device.chem_weight_ratio
    kin = device.kinetics
    use_weg = (
        kin.thermodynamic_mode == "wegscheider_detailed_balance"
        and not device.is_unreactive_limit
        and kin.n_1_iodine_m3 is not None
        and bool(np.any(kin.n_1_iodine_m3 > 0.0))
    )

    for _ in range(120):
        u_e = np.concatenate((phi, np.zeros(2 * n_count)))
        _, n, p = comp.fields(u_e, voltage_V=0.0)
        phi_ref_max = float(np.max(phi[idx]))
        bm = k_part_m * np.exp((phi[idx] - phi_ref_max) / vt)
        if use_weg:
            assert kin.n_1_iodine_m3 is not None
            act = kin.n_1_iodine_m3 > 0.0
            first_act = int(np.flatnonzero(act)[0])
            b0_unit = float(
                (bm[first_act] * kin.n_1_iodine_m3[first_act])
                / (n[idx[first_act]] * k_part_0[first_act])
            )
            b0 = b0_unit * k_part_0
            kdiss_0 = float(kin.K_diss_m3[first_act]) / (
                (k_part_0[first_act] ** 2) / k_part_2[first_act]
            )
            b2 = ((b0_unit * b0_unit) / kdiss_0) * k_part_2
            a1 = float(np.sum(w_chem * (bm + b0)))
            q2 = float(np.sum(2.0 * w_chem * b2))
            disc = math.sqrt(a1 * a1 + 4.0 * q2 * m_tot)
            alpha = (2.0 * m_tot) / (a1 + disc) if (a1 + disc) > 0.0 else 0.0
            d_alpha_dphi = -(alpha / max(a1 + 2.0 * q2 * alpha, 1.0e-30)) * (
                w_chem * bm / vt
            )
        else:
            z_norm = max(float(np.sum(w_chem * bm)), 1.0e-30)
            alpha = m_minus_only / z_norm
            d_alpha_dphi = -(alpha / z_norm) * (w_chem * bm / vt)
        cm = alpha * bm

        cv: NDArray[np.float64] | None = None
        bv: NDArray[np.float64] | None = None
        d_alpha_v_dphi: NDArray[np.float64] | None = None
        if mobile_vac:
            if vac_diffuses:
                phi_ref_min = float(np.min(phi[idx]))
                bv = k_part_v * np.exp(-(phi[idx] - phi_ref_min) / vt)
                zv_norm = max(float(np.sum(w_chem * bv)), 1.0e-30)
                alpha_v = m_vac / zv_norm
                cv = alpha_v * bv
                d_alpha_v_dphi = (alpha_v / zv_norm) * (w_chem * bv / vt)
            else:
                assert cv_fixed is not None
                cv = cv_fixed

        rho = device.charge_ledger(n, p, cm, c_vacancy_m3=cv).space_charge_C_m3()
        f_phi = comp.poisson.residual(phi, rho, l_pot, r_pot)
        if float(np.max(np.abs(f_phi[1:-1]))) < 1.0e-13:
            break
        j_pb = j_disp.copy()
        diag_sc = -Q * w_e * (n + p) / vt
        diag_sc[idx] -= Q * w_e[idx] * ratio * cm / vt
        if mobile_vac and vac_diffuses and cv is not None:
            diag_sc[idx] -= Q * w_e[idx] * ratio * cv / vt
        diag_sc[0] = 0.0
        diag_sc[-1] = 0.0
        j_pb += np.diag(diag_sc)
        row_vec = -Q * w_e[idx] * ratio * bm
        if int(idx[0]) == 0:
            row_vec[0] = 0.0
        if int(idx[-1]) == n_count - 1:
            row_vec[-1] = 0.0
        j_pb[np.ix_(idx, idx)] += np.outer(row_vec, d_alpha_dphi)
        if (
            mobile_vac
            and vac_diffuses
            and bv is not None
            and d_alpha_v_dphi is not None
        ):
            row_vec_v = Q * w_e[idx] * ratio * bv
            if int(idx[0]) == 0:
                row_vec_v[0] = 0.0
            if int(idx[-1]) == n_count - 1:
                row_vec_v[-1] = 0.0
            j_pb[np.ix_(idx, idx)] += np.outer(row_vec_v, d_alpha_v_dphi)
        dphi = -np.linalg.solve(j_pb, f_phi)
        if mobile_vac and vac_diffuses:
            # Coupled two-ion sinh-like Poisson-Boltzmann requires thermal-voltage
            # step capping and monotone residual backtracking to avoid 2-cycles.
            norm0 = float(np.linalg.norm(f_phi[1:-1]))
            step = min(1.0, (2.0 * vt) / max(float(np.max(np.abs(dphi))), 1.0e-30))
            for _ in range(12):
                phi_try = phi + step * dphi
                u_e_try = np.concatenate((phi_try, np.zeros(2 * n_count)))
                _, n_try, p_try = comp.fields(u_e_try, voltage_V=0.0)
                bm_try = k_part_m * np.exp(
                    (phi_try[idx] - float(np.max(phi_try[idx]))) / vt
                )
                if use_weg:
                    assert kin.n_1_iodine_m3 is not None
                    act_try = kin.n_1_iodine_m3 > 0.0
                    fa_try = int(np.flatnonzero(act_try)[0])
                    b0u_try = float(
                        (bm_try[fa_try] * kin.n_1_iodine_m3[fa_try])
                        / (n_try[idx[fa_try]] * k_part_0[fa_try])
                    )
                    b0_try = b0u_try * k_part_0
                    kd0_try = float(kin.K_diss_m3[fa_try]) / (
                        (k_part_0[fa_try] ** 2) / k_part_2[fa_try]
                    )
                    b2_try = ((b0u_try * b0u_try) / kd0_try) * k_part_2
                    a1_try = float(np.sum(w_chem * (bm_try + b0_try)))
                    q2_try = float(np.sum(2.0 * w_chem * b2_try))
                    disc_try = math.sqrt(a1_try * a1_try + 4.0 * q2_try * m_tot)
                    alpha_try = (
                        (2.0 * m_tot) / (a1_try + disc_try)
                        if (a1_try + disc_try) > 0.0
                        else 0.0
                    )
                else:
                    alpha_try = m_minus_only / max(
                        float(np.sum(w_chem * bm_try)), 1.0e-30
                    )
                cm_try = alpha_try * bm_try
                bv_try = k_part_v * np.exp(
                    -(phi_try[idx] - float(np.min(phi_try[idx]))) / vt
                )
                cv_try = (
                    m_vac / max(float(np.sum(w_chem * bv_try)), 1.0e-30)
                ) * bv_try
                rho_try = device.charge_ledger(
                    n_try, p_try, cm_try, c_vacancy_m3=cv_try
                ).space_charge_C_m3()
                f_try = comp.poisson.residual(phi_try, rho_try, l_pot, r_pot)
                if float(np.linalg.norm(f_try[1:-1])) < norm0:
                    break
                step *= 0.5
            phi = phi + step * dphi
        else:
            step = min(1.0, 0.15 / max(float(np.max(np.abs(dphi))), 1.0e-30))
            phi = phi + step * dphi

    u_e = np.concatenate((phi, np.zeros(2 * n_count)))
    _, n, _ = comp.fields(u_e, voltage_V=0.0)
    bm = k_part_m * np.exp((phi[idx] - float(np.max(phi[idx]))) / vt)
    if use_weg:
        assert kin.n_1_iodine_m3 is not None
        act = kin.n_1_iodine_m3 > 0.0
        first_act = int(np.flatnonzero(act)[0])
        b0_unit = float(
            (bm[first_act] * kin.n_1_iodine_m3[first_act])
            / (n[idx[first_act]] * k_part_0[first_act])
        )
        b0 = b0_unit * k_part_0
        kdiss_0 = float(kin.K_diss_m3[first_act]) / (
            (k_part_0[first_act] ** 2) / k_part_2[first_act]
        )
        b2 = ((b0_unit * b0_unit) / kdiss_0) * k_part_2
        a1 = float(np.sum(w_chem * (bm + b0)))
        q2 = float(np.sum(2.0 * w_chem * b2))
        disc = math.sqrt(a1 * a1 + 4.0 * q2 * m_tot)
        alpha = (2.0 * m_tot) / (a1 + disc)
        cm = alpha * bm
        c0 = np.maximum(alpha * b0, 1.0)
        c2 = np.maximum((alpha * alpha) * b2, 1.0)
    else:
        z_norm = max(float(np.sum(w_chem * bm)), 1.0e-30)
        cm = np.maximum((m_minus_only / z_norm) * bm, 1.0)
        c0 = np.maximum(device.initial_atom_m3, 1.0)
        c2 = np.maximum(device.initial_mol_m3, 1.0)

    out_parts = [
        u_e,
        device.iodide_map.coordinate_from_density(cm),
        device.atom_map.coordinate_from_density(c0),
        device.mol_map.coordinate_from_density(c2),
    ]
    if mobile_vac:
        assert device.vacancy_map is not None
        if vac_diffuses:
            bv = k_part_v * np.exp(-(phi[idx] - float(np.min(phi[idx]))) / vt)
            zv_norm = max(float(np.sum(w_chem * bv)), 1.0e-30)
            cv_out = np.maximum((m_vac / zv_norm) * bv, 1.0)
        else:
            assert cv_fixed is not None
            cv_out = np.maximum(cv_fixed, 1.0)
        out_parts.append(device.vacancy_map.coordinate_from_density(cv_out))
    return frozen_array(np.concatenate(out_parts))


def solve_iodine_steady_state(
    device: CompiledIodineDevice1D,
    *,
    voltage_V: float = 0.0,
    generation_scale: float = 0.0,
    initial_u: Vector | None = None,
    inventory_node: int = 0,
    options: IodineSteadyOptions = IodineSteadyOptions(),
) -> IodineSteadyResult:
    """Solve closed-domain coupled steady state from exact PB dark equilibrium."""
    system = iodine_system(
        device, constrained_steady=True, inventory_node=inventory_node
    )
    unconstrained = iodine_system(device, constrained_steady=False)

    if initial_u is None:
        use_pb_seed = device.steric_site_limit_m3 is None and (
            device.vacancy_site_limit_m3 is None
            or (
                device.has_dynamic_vacancy_generation
                and device.kinetics.frenkel_lattice_closure == "finite_site_depletion"
            )
        )
        if use_pb_seed:
            u_curr = _poisson_boltzmann_dark_seed(device)
        else:
            eq_seed = solve_equilibrium(
                device.electronic_component,
                options=SteadyOptions(convergence_policy=POISSON_CONTACT_BALANCE_V1),
            )
            u_curr = _local_steady_iodine_coordinates(device, eq_seed.state.u, 0.0)
        prev_v = 0.0
        stages: list[tuple[float, float]] = [(0.0, 0.0)]
        comp_p = device.electronic_component.parameters
        undoped_contacts = bool(
            (comp_p.donor_density_m3[0] + comp_p.acceptor_density_m3[0]) < 1.0e15
            or (comp_p.donor_density_m3[-1] + comp_p.acceptor_density_m3[-1]) < 1.0e15
        )
        if undoped_contacts and voltage_V > 0.3 and generation_scale > 0.0:
            # Ramp forward bias in the dark first to reduce junction barrier and
            # avoid SCLC extraction bottlenecks in undoped low-mobility blocking layers.
            n_v = max(1, int(math.ceil(abs(voltage_V) / 0.10)))
            for k in range(1, n_v + 1):
                stages.append((voltage_V * (k / n_v), 0.0))
            for frac in (1.0e-5, 1.0e-3, 0.03, 0.15, 0.45, 0.75, 1.0):
                stages.append((voltage_V, generation_scale * frac))
        else:
            if generation_scale > 0.0:
                for frac in (1.0e-5, 1.0e-3, 0.03, 0.25, 1.0):
                    stages.append((0.0, generation_scale * frac))
            if voltage_V != 0.0:
                n_v = max(1, int(math.ceil(abs(voltage_V) / 0.10)))
                for k in range(1, n_v + 1):
                    stages.append((voltage_V * (k / n_v), generation_scale))
    else:
        u_curr = frozen_array(initial_u)
        prev_v = voltage_V
        stages = [(voltage_V, generation_scale)]

    last_newton: NewtonResult | None = None
    total_iters = 0
    prev_g = 0.0 if initial_u is None else generation_scale

    steady_norm = iodine_convergence_norm(
        device, constrained_steady=True, inventory_node=inventory_node
    )
    bdf_norm = iodine_convergence_norm(device, constrained_steady=False)
    stage_stack: list[tuple[float, float, int]] = [
        (v_s, g_s, 0) for v_s, g_s in reversed(stages)
    ]
    while stage_stack:
        v_step, g_step, depth = stage_stack.pop()
        u_trial = harmonic_voltage_lift(device, u_curr, prev_v, v_step)
        prob = AssembledConstrainedIodine1DProblem(
            device=device,
            voltage_V=v_step,
            generation_scale=g_step,
            inventory_node=inventory_node,
            binding=system,
        )
        if g_step > prev_g:
            u_trial = carrier_density_basin_lift(
                CallableProblem(prob.residual, prob.jacobian),
                device,
                u_trial,
                v_step,
            )
        settings = iodine_steady_newton_settings(
            device,
            voltage_V=v_step,
            inventory_node=inventory_node,
            options=options,
        )
        res = solve_newton(
            CallableProblem(prob.residual, prob.jacobian),
            u_trial,
            settings,
            convergence_norm=steady_norm,
        )
        total_iters += res.iteration_count
        if (
            (not res.accepted or res.termination != Termination.CONVERGED)
            and depth < 6
            and (abs(v_step - prev_v) > 2.0e-3 or abs(g_step - prev_g) > 1.0e-8)
        ):
            v_mid = 0.5 * (prev_v + v_step)
            g_mid = (
                math.sqrt(prev_g * g_step)
                if (prev_g > 0.0 and g_step / prev_g > 4.0)
                else 0.5 * (prev_g + g_step)
            )
            stage_stack.append((v_step, g_step, depth + 1))
            stage_stack.append((v_mid, g_mid, depth + 1))
            continue
        if not res.accepted or res.termination != Termination.CONVERGED:
            # Mass-regularized BDF relaxation into steady basin followed by exact polish
            ptc_opts = BDFOptions(
                initial_step_s=1.0e-6,
                min_step_s=1.0e-14,
                max_step_s=200.0,
                relative_tolerance=5.0e-3,
                absolute_tolerance=1.0e14,
                max_order=1,
                max_factor=2.0,
                max_steps=250,
                wall_s=options.wall_s,
            )

            def _ptc_factory(_t: float, _side: str) -> AssembledIodine1DProblem:
                return AssembledIodine1DProblem(
                    device=device,
                    voltage_V=v_step,
                    generation_scale=g_step,
                    binding=unconstrained,
                )

            ptc_bdf = solve_bdf(
                _ptc_factory,
                u_trial,
                (0.0, 200.0),
                options=ptc_opts,
                settings=iodine_bdf_newton_settings,
                seed=iodine_bdf_seed,
                convergence_norm=bdf_norm,
            )
            total_iters += ptc_bdf.nonlinear_calls
            if ptc_bdf.accepted_coordinates:
                u_warm = ptc_bdf.accepted_coordinates[-1]
                res = solve_newton(
                    CallableProblem(prob.residual, prob.jacobian),
                    u_warm,
                    settings,
                    convergence_norm=steady_norm,
                )
                total_iters += res.iteration_count

        last_newton = res
        if not res.accepted or res.termination != Termination.CONVERGED:
            return IodineSteadyResult(
                converged=False,
                state=None,
                current_density_A_m2=math.nan,
                termination=res.termination.value,
                scaled_residual=res.scaled_residual,
                iterations=total_iters,
                newton=res,
            )
        u_curr = res.state
        prev_v = v_step
        prev_g = g_step

    assert last_newton is not None
    state = device.state(u_curr, voltage_V=voltage_V)
    obs = AssembledIodine1DProblem(
        device=device,
        voltage_V=voltage_V,
        generation_scale=generation_scale,
        binding=unconstrained,
    )
    j_steady = obs.steady_current_density_A_m2(u_curr)
    return IodineSteadyResult(
        converged=True,
        state=state,
        current_density_A_m2=j_steady,
        termination=last_newton.termination.value,
        scaled_residual=last_newton.scaled_residual,
        iterations=total_iters,
        newton=last_newton,
    )
