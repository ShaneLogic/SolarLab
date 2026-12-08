"""Internal shared steady/electronic primitives for 1D iodine solvers.

Breaks the dependency cycle between steady nonlinear solves
(:mod:`solarlab.solvers.nonlinear.iodine_1d`) and adaptive BDF time integration
(:mod:`solarlab.solvers.time.iodine_bdf`) while remaining strictly private to
``solarlab.solvers``.
"""

from __future__ import annotations

from collections.abc import Callable
import math

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import block_diag, csc_matrix, diags, eye

from solarlab.contracts import Vector, frozen_array
from solarlab.contracts.units import ELEMENTARY_CHARGE_C as Q
from solarlab.equations.assembly.iodine_1d import (
    IodineFrozenElectronicSystem,
    IodineSystem,
    frozen_chemistry_electronic_system,
)
from solarlab.equations.dc_1d import DC1DProblem
from solarlab.equations.iodine_1d import IODIDE_VACANCY, CompiledIodineDevice1D
from solarlab.solvers.nonlinear.newton import NewtonSettings, factorize, solve_newton
from solarlab.solvers.nonlinear.problem import (
    CallableProblem,
    GateOutcome,
    PhysicalGate,
    ResidualScaling,
    SolveBudget,
    SteadyProblem,
    StepControl,
)
from solarlab.solvers.nonlinear.production import (
    POISSON_CONTACT_BALANCE_V1,
    production_convergence_norm,
    production_coordinates,
    production_residual_scaling,
)
from solarlab.solvers.nonlinear.steady_1d import SteadyStateError

__all__ = [
    "carrier_density_basin_lift",
    "harmonic_voltage_lift",
    "inferred_voltage_V",
    "iodine_convergence_norm",
    "poisson_weights_with_ions",
    "positive_species_gate",
    "solve_frozen_chemistry_electronic_1d",
]


def poisson_weights_with_ions(device: CompiledIodineDevice1D) -> np.ndarray:
    comp = device.electronic_component
    count = comp.node_count
    v_ref = max(abs(comp.built_in_potential_V), comp.thermal_voltage_V)
    pos_bg = (
        device.initial_vacancy_m3
        if device.has_mobile_vacancy and device.initial_vacancy_m3 is not None
        else device.compensating_donor_m3
    )
    ion_bg = device.project_chem_density(pos_bg)
    ion_peak = max(float(np.max(device.initial_iodide_m3)), float(np.max(pos_bg))) * 0.1
    d_ref = np.maximum(
        np.maximum(
            comp.parameters.acceptor_density_m3[1:-1],
            comp.parameters.donor_density_m3[1:-1],
        ),
        np.maximum(ion_bg[1:-1], max(ion_peak, 1.0)),
    )
    cap = comp.poisson.face_capacitance_F_m2
    scale = (
        Q * d_ref * comp.poisson.interior_widths_m
        + (cap[:-1] + cap[1:]) * v_ref
    )
    weights: NDArray[np.float64] = np.full(count, 1.0 / v_ref, dtype=np.float64)
    weights[1:-1] = 1.0 / scale
    return weights


def iodine_convergence_norm(
    device: CompiledIodineDevice1D,
    *,
    constrained_steady: bool = False,
    inventory_node: int = 0,
    include_net_stoich_sum: bool = True,
) -> Callable[[NDArray[np.float64]], float]:
    """L1-integrated balance norm matching POISSON_CONTACT_BALANCE_V1."""
    comp = device.electronic_component
    n_count = device.node_count
    m_count = device.chem_node_count
    chem_slices = device.chem_slices
    n_chem_blocks = len(chem_slices)
    pointwise: NDArray[np.bool_] = np.zeros(device.state_size, dtype=bool)
    pointwise[:n_count] = True
    for carrier, offset in (("n", n_count), ("p", 2 * n_count)):
        for side, node in (("left", 0), ("right", n_count - 1)):
            if comp.channel(carrier, side).kind == "fixed_reservoir":
                pointwise[offset + node] = True
    if constrained_steady:
        if device.has_dynamic_vacancy_generation:
            pointwise[chem_slices["iodide"].start + inventory_node] = True
        elif device.is_unreactive_limit:
            for sp, sl in chem_slices.items():
                if sp != IODIDE_VACANCY:
                    pointwise[sl.start + inventory_node] = True
        else:
            pointwise[chem_slices["iodide"].start + inventory_node] = True
        if device.has_mobile_vacancy and not device.has_dynamic_vacancy_generation:
            assert device.vacancy_diffusivity_faces_m2_s is not None
            vac_sl = chem_slices[IODIDE_VACANCY]
            if np.all(device.vacancy_diffusivity_faces_m2_s == 0.0):
                pointwise[vac_sl] = True
            else:
                pointwise[vac_sl.start + inventory_node] = True

    check_net_stoich_sum = (
        include_net_stoich_sum
        and not constrained_steady
        and device.has_dynamic_vacancy_generation
        and (
            device.volumetric_mol_escape_s_1 is None
            or not bool(np.any(device.volumetric_mol_escape_s_1 > 0.0))
        )
    )
    sl_m = chem_slices["iodide"]
    sl_0 = chem_slices["iodine_atom"]
    sl_2 = chem_slices["iodine_molecule"]
    sl_v = chem_slices[IODIDE_VACANCY] if IODIDE_VACANCY in chem_slices else None

    def norm(scaled_residual: NDArray[np.float64]) -> float:
        vals = np.asarray(scaled_residual, dtype=np.float64)
        if not np.all(np.isfinite(vals)):
            return math.inf
        abs_v = np.abs(vals)
        max_fixed = float(np.max(abs_v[pointwise]))
        carrier_rows = abs_v[n_count : 3 * n_count].copy()
        carrier_rows[pointwise[n_count : 3 * n_count]] = 0.0
        carrier_bal = float(np.sum(carrier_rows)) / (2.0 * n_count)
        chem_rows = abs_v[3 * n_count :].copy()
        chem_rows[pointwise[3 * n_count :]] = 0.0
        chem_bal = float(np.sum(chem_rows)) / (float(n_chem_blocks) * m_count)
        net_stoich_bal = 0.0
        if check_net_stoich_sum and sl_v is not None:
            # Global signed net-stoichiometry sum cancels all internal reactions
            # (a_net^T @ nu == 0) and telescopes all internal fluxes, so tightening
            # this scalar sum by 2000x drives BDF step conservation to ~1e-13 with
            # zero individual-row ULP stalling.
            net_vec = vals[sl_m] + vals[sl_0] + 2.0 * vals[sl_2] - vals[sl_v]
            net_stoich_bal = 2.0e3 * abs(math.fsum(net_vec.tolist()))
        return max(max_fixed, carrier_bal, chem_bal, net_stoich_bal)

    return norm


def positive_species_gate(
    device: CompiledIodineDevice1D, voltage_V: float
) -> PhysicalGate:
    def check(u: Vector) -> GateOutcome:
        try:
            phi, n, p, cm, c0, c2, _, _, _ = device.fields_and_tangents(
                u, voltage_V=voltage_V
            )
            vac_ok = True
            if device.has_mobile_vacancy:
                cv, _ = device.vacancy_density_and_tangent(u)
                vac_ok = bool(np.all(np.isfinite(cv)) and np.all(cv > 0.0))
                if (
                    vac_ok
                    and device.has_dynamic_vacancy_generation
                    and device.kinetics.frenkel_lattice_closure == "finite_site_depletion"
                ):
                    kin = device.kinetics
                    assert (
                        kin.N_lat_m3 is not None
                        and kin.k_f_s_1 is not None
                        and kin.k_g_m3_s is not None
                    )
                    act_lat = (kin.k_f_s_1 > 0.0) | (kin.k_g_m3_s > 0.0)
                    vac_ok = bool(not np.any(act_lat & (cv >= kin.N_lat_m3)))
        except (ValueError, FloatingPointError):
            return GateOutcome("positive_finite_densities", False, math.inf, 0.5)
        ok = bool(
            np.all(np.isfinite(phi))
            and np.all(n > 0.0)
            and np.all(p > 0.0)
            and np.all(cm > 0.0)
            and np.all(c0 > 0.0)
            and np.all(c2 > 0.0)
            and vac_ok
        )
        return GateOutcome("positive_finite_densities", ok, 0.0 if ok else 1.0, 0.5)

    return check


def carrier_density_basin_lift(
    problem: SteadyProblem,
    device: CompiledIodineDevice1D,
    u: Vector,
    voltage_V: float,
) -> Vector:
    """Linear-density carrier seed eliminating wide-gap log-coordinate stagnation."""
    n_count = device.node_count
    comp = device.electronic_component
    u_cur = np.array(u, dtype=np.float64, copy=True)
    fixed_local: list[int] = []
    for carrier, offset in (("n", 0), ("p", n_count)):
        for side, node in (("left", 0), ("right", n_count - 1)):
            if comp.channel(carrier, side).kind == "fixed_reservoir":
                fixed_local.append(offset + node)

    for _ in range(4):
        _, n, p = comp.fields(u_cur[: 3 * n_count], voltage_V=voltage_V)
        f_all = problem.residual(u_cur)
        if float(np.max(np.abs(f_all[n_count : 3 * n_count]))) * Q < 1.0e-6:
            break
        j_all = problem.jacobian(u_cur)
        f_np = np.array(f_all[n_count : 3 * n_count], dtype=np.float64, copy=True)
        inv_scale = np.concatenate((1.0 / n, -1.0 / p))
        j_np = (
            j_all[n_count : 3 * n_count, n_count : 3 * n_count] @ diags(inv_scale)
        ).tolil()
        for r_idx in fixed_local:
            j_np.rows[r_idx] = [r_idx]
            j_np.data[r_idx] = [1.0]
            f_np[r_idx] = 0.0
        try:
            inc = factorize(j_np.tocsc()).solve(-f_np)
        except Exception:
            break
        if not np.all(np.isfinite(inc)):
            break
        trial_n = np.maximum(n + inc[:n_count], 0.1 * n)
        trial_p = np.maximum(p + inc[n_count:], 0.1 * p)
        u_cur[n_count : 2 * n_count] += np.log(trial_n) - np.log(n)
        u_cur[2 * n_count : 3 * n_count] -= np.log(trial_p) - np.log(p)
    return frozen_array(u_cur)


def inferred_voltage_V(device: CompiledIodineDevice1D, u: Vector) -> float:
    comp = device.electronic_component
    n_c = comp.node_count
    dphi_contacts = float(u[n_c - 1] - u[0])
    return float((comp.built_in_potential_V - dphi_contacts) / comp.voltage_polarity)


def harmonic_voltage_lift(
    device: CompiledIodineDevice1D, u: Vector, v_from: float, v_to: float
) -> Vector:
    if v_to == v_from:
        return u
    comp = device.electronic_component
    n_c = comp.node_count
    u_mut = np.array(u, dtype=np.float64, copy=True)
    values = comp.rebase_coordinates(u_mut[: 3 * n_c], v_from, v_to)
    resistance = 1.0 / comp.poisson.face_capacitance_F_m2
    profile = np.r_[0.0, np.cumsum(resistance)]
    profile /= profile[-1]
    change = -comp.voltage_polarity * (v_to - v_from)
    before = values[:n_c].copy()
    values[:n_c] += change * profile
    shift = (values[:n_c] - before) / comp.thermal_voltage_V
    values[n_c : 2 * n_c] -= shift
    values[2 * n_c : 3 * n_c] -= shift
    u_mut[: 3 * n_c] = values
    return frozen_array(u_mut)


def solve_frozen_chemistry_electronic_1d(
    device: CompiledIodineDevice1D,
    u: Vector,
    *,
    voltage_V: float,
    generation_scale: float,
    prev_voltage_V: float | None = None,
    binding: IodineSystem | None = None,
) -> tuple[Vector, float]:
    """Solve stationary ``3 * N`` electronic rows with frozen chemical coordinates.

    Preserves ``u[3 * N :]`` bit-for-bit (0-ULP iodine species invariance) while
    relaxing ``(phi, z_n, z_p)`` to ``(voltage_V, generation_scale)``. Returns
    ``(u_relaxed, electronic_current_density_A_m2)``.
    """
    comp = device.electronic_component
    n_c = device.node_count
    n_elec = 3 * n_c
    u_chem = np.array(u[n_elec:], dtype=np.float64, copy=True)
    v_from = (
        inferred_voltage_V(device, u)
        if prev_voltage_V is None
        else float(prev_voltage_V)
    )
    v_target = float(voltage_V)
    g_target = float(generation_scale)
    _ = binding

    weights = production_residual_scaling(
        comp,
        poisson_tolerance=5.0e-9,
        continuity_tolerance_A_m2=2.0e-6,
        contact_log_tolerance=1.0e-11,
    ).row_weights.copy()
    weights[:n_c] = poisson_weights_with_ions(device) / 5.0e-9
    steps = production_coordinates(
        comp,
        potential_step_V=0.15,
        quasi_fermi_step=2.5,
    ).max_step
    settings = NewtonSettings(
        scaling=ResidualScaling(weights),
        tolerance=1.0,
        step_control=StepControl(steps),
        budget=SolveBudget(80, 1400, 82, 16),
        gates=(),
        reuse_jacobian=False,
    )
    elec_norm = production_convergence_norm(
        comp, convergence_policy=POISSON_CONTACT_BALANCE_V1
    )

    # Static space-charge contribution of frozen iodide/vacancy profiles in interior Gauss cells
    use_m3_frozen = device.has_vacancy_coupling
    m3_frozen_sys: IodineFrozenElectronicSystem | None = (
        frozen_chemistry_electronic_system(device) if use_m3_frozen else None
    )
    _, _, _, cm_frozen, _, _, _, _, _ = device.fields_and_tangents(u, voltage_V=v_from)
    cv_frozen = (
        device.vacancy_density_and_tangent(u)[0]
        if device.has_mobile_vacancy
        else device.compensating_donor_m3
    )
    w_e = comp.geometry.cell_measures_m
    net_ion_m3 = device.project_chem_density(cm_frozen) - device.project_chem_density(
        cv_frozen
    )
    static_ion_gauss: NDArray[np.float64] = np.zeros(n_c, dtype=np.float64)
    static_ion_gauss[1:-1] = -Q * w_e[1:-1] * net_ion_m3[1:-1]

    def _f_dc_frozen(ue: Vector, dc_p: DC1DProblem) -> Vector:
        res_v = dc_p.residual(ue).copy()
        res_v[:n_c] += static_ion_gauss
        return res_v

    u_cur = np.array(u, dtype=np.float64, copy=True)
    if use_m3_frozen:
        assert m3_frozen_sys is not None
        f_check, _ = m3_frozen_sys.evaluate_electronic(
            u_cur[:n_elec],
            u_chem,
            voltage_V=v_from,
            generation_scale=g_target,
            derivatives=False,
        )
    else:
        p_check = DC1DProblem(comp, v_from, g_target)
        f_check = _f_dc_frozen(u_cur[:n_elec], p_check)
    need_light_ramp = float(np.max(np.abs(f_check[n_c:n_elec]))) * Q > 1.0e-2
    stages: list[tuple[float, float]] = []
    if need_light_ramp:
        if g_target > 0.0:
            for frac in (1.0e-5, 1.0e-3, 0.03, 0.25, 1.0):
                stages.append((v_from, g_target * frac))
        else:
            for frac in (0.2, 0.02, 1.0e-3, 1.0e-5, 0.0):
                stages.append((v_from, frac))
    if abs(v_target - v_from) > 1.0e-13:
        n_v = max(1, int(math.ceil(abs(v_target - v_from) / 0.10)))
        for k in range(1, n_v + 1):
            stages.append((v_from + (v_target - v_from) * (k / n_v), g_target))
    if not stages:
        stages.append((v_target, g_target))

    cur_v = v_from
    cur_g = (0.0 if g_target > 0.0 else 1.0) if need_light_ramp else g_target
    stack: list[tuple[float, float, int]] = [
        (vs, gs, 0) for vs, gs in reversed(stages)
    ]
    while stack:
        vs, gs, depth = stack.pop()
        u_try = harmonic_voltage_lift(device, u_cur, cur_v, vs)
        if use_m3_frozen:
            assert m3_frozen_sys is not None

            def _f_e_m3(
                ue: Vector,
                _fs: IodineFrozenElectronicSystem = m3_frozen_sys,
                _v: float = vs,
                _g: float = gs,
            ) -> Vector:
                fv, _ = _fs.evaluate_electronic(
                    ue, u_chem, voltage_V=_v, generation_scale=_g, derivatives=False
                )
                return fv

            def _j_e_m3(
                ue: Vector,
                _fs: IodineFrozenElectronicSystem = m3_frozen_sys,
                _v: float = vs,
                _g: float = gs,
            ) -> csc_matrix:
                _, jv = _fs.evaluate_electronic(
                    ue, u_chem, voltage_V=_v, generation_scale=_g, derivatives=True
                )
                assert jv is not None
                return jv

            f_stage: Callable[[Vector], Vector] = _f_e_m3
            j_stage: Callable[[Vector], csc_matrix] = _j_e_m3
        else:
            dc_prob = DC1DProblem(comp, vs, gs)

            def _f_e_dc(ue: Vector, _dp: DC1DProblem = dc_prob) -> Vector:
                return _f_dc_frozen(ue, _dp)

            def _j_e_dc(ue: Vector, _dp: DC1DProblem = dc_prob) -> csc_matrix:
                return _dp.jacobian(ue)

            f_stage = _f_e_dc
            j_stage = _j_e_dc

        if gs > cur_g:
            # Lift 3N carriers in linear density space against frozen iodide field
            def _f_full(
                uf: Vector, _fe: Callable[[Vector], Vector] = f_stage
            ) -> Vector:
                out = np.zeros_like(uf)
                out[:n_elec] = _fe(uf[:n_elec])
                return out

            def _j_full(
                uf: Vector, _je: Callable[[Vector], csc_matrix] = j_stage
            ) -> csc_matrix:
                return csc_matrix(
                    block_diag(
                        (_je(uf[:n_elec]), eye(uf.size - n_elec, format="csc")),
                        format="csc",
                    )
                )

            u_try = carrier_density_basin_lift(
                CallableProblem(_f_full, _j_full), device, u_try, vs
            )

        res = solve_newton(
            CallableProblem(f_stage, j_stage),
            u_try[:n_elec],
            settings,
            convergence_norm=elec_norm,
        )
        if res.accepted:
            u_cur = np.concatenate((res.state, u_chem))
            cur_v, cur_g = vs, gs
        elif depth < 6 and (abs(vs - cur_v) > 2.0e-3 or abs(gs - cur_g) > 1.0e-8):
            stack.append((vs, gs, depth + 1))
            stack.append((0.5 * (cur_v + vs), 0.5 * (cur_g + gs), depth + 1))
        else:
            raise SteadyStateError(
                f"Frozen-chemistry electronic solve failed at V={vs:.4f} V: "
                f"{res.termination.value}",
                res,
            )

    if use_m3_frozen:
        assert m3_frozen_sys is not None
        j_mean = m3_frozen_sys.electronic_current_density_A_m2(
            u_cur, voltage_V=v_target, generation_scale=g_target
        )
        return frozen_array(u_cur), j_mean
    final_dc = DC1DProblem(comp, v_target, g_target)
    j_elec_faces = final_dc.current_density(u_cur[:n_elec])
    dx = np.diff(comp.nodes_m)
    j_mean = float(math.fsum((dx * j_elec_faces).tolist()) / math.fsum(dx.tolist()))
    return frozen_array(u_cur), j_mean
