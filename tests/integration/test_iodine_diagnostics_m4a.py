"""Phase 5A (M4a) tests for spatially resolved carrier-transport diagnostics."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from examples.research_1d.iodine_aging import prepare_bitton_tessler_stack
from solarlab.config.resolve_device import resolve_device
from solarlab.contracts import ContractError
from solarlab.device.compile_iodine_1d import (
    IodineChemistryDeclaration,
    IodineInterfaceVacancySRHSpec,
    IodineLayerSpec,
    bitton_tessler_2023_table_s1_chemistry,
    compile_iodine_device_1d,
)
from solarlab.device.inputs import DeviceInput
from solarlab.experiments.external_circuit import ExternalCircuitProtocol
from solarlab.experiments.iodine import (
    IODINE_DIAGNOSTICS_SCHEMA,
    IodineMPPTProtocol,
    IodineProbeSpec,
    diagnose_iodine_carrier_transport,
    run_iodine_mppt_protocol,
    summarize_iodine_impedance,
)
from solarlab.experiments.iodine_aging import (
    IodineAgingProtocol,
    StressRecoveryStage,
    load_iodine_aging_bundle,
    run_iodine_aging_protocol,
    save_iodine_aging_bundle,
)
from solarlab.physics.chemistry.iodine_kinetics import (
    IodineKineticsParameters,
    evaluate_iodine_kinetics,
)
from solarlab.solvers.linear.iodine_impedance import solve_iodine_small_signal_1d
from solarlab.solvers.nonlinear.iodine_1d import solve_iodine_steady_state
from solarlab.solvers.time.bdf import BDFOptions


def _prepare_calibrated_stack():
    base = prepare_bitton_tessler_stack()
    editing = base.to_input().editing_data()
    editing["settings"]["Phi"] = 1.6e21
    for lyr in editing["layers"]:
        if lyr["id"] == "absorber":
            lyr["parameters"]["tau_n"] = 1.0e-7
            lyr["parameters"]["tau_p"] = 1.0e-7
    return resolve_device(
        DeviceInput.model_validate(editing),
        base.defaults,
        base.resources,
        sources=base.sources,
    )


def _solve_local_qss_redox_rate(
    n_val: float,
    p_val: float,
    c_tot: float,
    params: IodineKineticsParameters,
    c0_init: float,
    c2_init: float,
) -> tuple[float, float, float, float]:
    """Solve S_0(c_tot - c0 - 2 c2, c0, c2) = 0, S_2 = 0 via log-space Newton."""
    x0 = math.log(max(c0_init, 1.0e-30))
    x2 = math.log(max(c2_init, 1.0e-30))
    n_arr = np.array([n_val], dtype=np.float64)
    p_arr = np.array([p_val], dtype=np.float64)
    for _ in range(80):
        c0 = math.exp(x0)
        c2 = math.exp(x2)
        cm = c_tot - c0 - 2.0 * c2
        assert cm > 0.0
        ev = evaluate_iodine_kinetics(
            n_arr,
            p_arr,
            np.array([cm]),
            np.array([c0]),
            np.array([c2]),
            params,
            derivatives=True,
        )
        assert ev.dsources_dstate is not None
        f0 = float(ev.sources_m3_s[3, 0])
        f2 = float(ev.sources_m3_s[4, 0])
        ds = ev.dsources_dstate[:, :, 0]
        j00 = (ds[3, 3] - ds[3, 2]) * c0
        j01 = (ds[3, 4] - 2.0 * ds[3, 2]) * c2
        j10 = (ds[4, 3] - ds[4, 2]) * c0
        j11 = (ds[4, 4] - 2.0 * ds[4, 2]) * c2
        scale0 = max(abs(f0), abs(j00), abs(j01), 1.0)
        scale2 = max(abs(f2), abs(j10), abs(j11), 1.0)
        det = j00 * j11 - j01 * j10
        dx0 = -(j11 * f0 - j01 * f2) / det
        dx2 = -(-j10 * f0 + j00 * f2) / det
        step = max(abs(dx0), abs(dx2))
        if step > 2.0:
            dx0 *= 2.0 / step
            dx2 *= 2.0 / step
        x0 += dx0
        x2 += dx2
        if step < 1.0e-13 and abs(f0) <= 1.0e-13 * scale0 and abs(f2) <= 1.0e-13 * scale2:
            c0 = math.exp(x0)
            c2 = math.exp(x2)
            cm = c_tot - c0 - 2.0 * c2
            ev_end = evaluate_iodine_kinetics(
                n_arr,
                p_arr,
                np.array([cm]),
                np.array([c0]),
                np.array([c2]),
                params,
                derivatives=False,
            )
            return float(-ev_end.sources_m3_s[1, 0]), cm, c0, c2
    raise AssertionError("local QSS Newton failed to converge")


@pytest.mark.parametrize("thermo", ["wegscheider_detailed_balance", "irreversible_mass_action"])
@pytest.mark.parametrize("order", ["bimolecular_n", "termolecular_n2"])
def test_qss_redox_inverse_lifetimes_match_numerical_qss_derivatives(
    thermo: str, order: str
) -> None:
    """Analytical subtraction-free QSS tau_redox^{-1} matches FD of exact QSS root."""
    prepared = _prepare_calibrated_stack()
    chem = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        thermodynamic_mode=thermo,  # type: ignore[arg-type]
        reaction_e_order=order,  # type: ignore[arg-type]
        perovskite_ka_cm3_s=5.0e-11,
        initialize_equilibrium_split=False,
    )
    dev = compile_iodine_device_1d(prepared, chem, intervals_per_layer=(4, 8, 4))
    # Build single-node parameter set directly from absorber interior node
    mid = dev.chem_node_count // 2
    k = dev.kinetics
    assert k.k_e_3body_m6_s is not None and k.n_1_iodine_m3 is not None
    single = IodineKineticsParameters(
        k_a_m3_s=np.array([k.k_a_m3_s[mid]]),
        k_b_s_1=np.array([k.k_b_s_1[mid]]),
        k_c_m3_s=np.array([k.k_c_m3_s[mid]]),
        k_d_m3_s=np.array([k.k_d_m3_s[mid]]),
        k_e_m3_s=np.array([k.k_e_m3_s[mid]]),
        k_e_3body_m6_s=np.array(
            [1.0e-33 if order == "termolecular_n2" else k.k_e_3body_m6_s[mid]]
        ),
        n_i_sq_m6=np.array([k.n_i_sq_m6[mid]]),
        K_diss_m3=np.array([k.K_diss_m3[mid]]),
        n_e_star_m3=np.array([k.n_e_star_m3[mid]]),
        n_1_iodine_m3=np.array([k.n_1_iodine_m3[mid]]),
        thermodynamic_mode=thermo,  # type: ignore[arg-type]
        reaction_e_order=order,  # type: ignore[arg-type]
    )

    n0 = 2.0e21
    p0 = 1.5e21
    c_tot = 1.0e24
    r_base, cm0, c0_qss, c2_qss = _solve_local_qss_redox_rate(
        n0, p0, c_tot, single, 1.0e18, 1.0e14
    )
    assert r_base > 0.0

    # Compare against central FD of the exact QSS root (eps=1e-4 avoids hole-capture-limited
    # cancellation in R(n*(1+eps)) - R(n*(1-eps))) and exact 2x2 Schur complement
    eps = 1.0e-4
    r_p_hi, _, _, _ = _solve_local_qss_redox_rate(
        n0, p0 * (1.0 + eps), c_tot, single, c0_qss, c2_qss
    )
    r_p_lo, _, _, _ = _solve_local_qss_redox_rate(
        n0, p0 * (1.0 - eps), c_tot, single, c0_qss, c2_qss
    )
    fd_dp = (r_p_hi - r_p_lo) / (2.0 * eps * p0)

    r_n_hi, _, _, _ = _solve_local_qss_redox_rate(
        n0 * (1.0 + eps), p0, c_tot, single, c0_qss, c2_qss
    )
    r_n_lo, _, _, _ = _solve_local_qss_redox_rate(
        n0 * (1.0 - eps), p0, c_tot, single, c0_qss, c2_qss
    )
    fd_dn = (r_n_hi - r_n_lo) / (2.0 * eps * n0)

    ev_qss = evaluate_iodine_kinetics(
        np.array([n0]),
        np.array([p0]),
        np.array([cm0]),
        np.array([c0_qss]),
        np.array([c2_qss]),
        single,
        derivatives=True,
    )
    assert ev_qss.dsources_dstate is not None
    ds = ev_qss.dsources_dstate[:, :, 0]
    a_mat = np.array(
        [
            [ds[3, 3] - ds[3, 2], ds[3, 4] - 2.0 * ds[3, 2]],
            [ds[4, 3] - ds[4, 2], ds[4, 4] - 2.0 * ds[4, 2]],
        ],
        dtype=np.float64,
    )
    gp = np.array([ds[1, 3] - ds[1, 2], ds[1, 4] - 2.0 * ds[1, 2]], dtype=np.float64)
    gn = np.array([ds[0, 3] - ds[0, 2], ds[0, 4] - 2.0 * ds[0, 2]], dtype=np.float64)
    bp = np.array([ds[3, 1], ds[4, 1]], dtype=np.float64)
    bn = np.array([ds[3, 0], ds[4, 0]], dtype=np.float64)
    schur_p = float(-(ds[1, 1] - gp @ np.linalg.solve(a_mat, bp)))
    schur_n = float(-(ds[0, 0] - gn @ np.linalg.solve(a_mat, bn)))

    # Evaluate through a matching compiled steady state for bimolecular_n
    if order == "bimolecular_n":
        ss = solve_iodine_steady_state(dev, voltage_V=0.8, generation_scale=1.0)
        assert ss.converged and ss.state is not None
        diag = diagnose_iodine_carrier_transport(dev, ss.state, generation_scale=1.0)
        assert np.all(np.isfinite(diag.inv_tau_redox_n_s_1))
        assert np.all(np.isfinite(diag.inv_tau_redox_p_s_1))
        assert np.all(diag.inv_tau_redox_n_s_1 >= 0.0)
        assert np.all(diag.inv_tau_redox_p_s_1 >= 0.0)

    # Verify exact agreement with both 2x2 Schur complement (< 1e-12) and FD (< 1e-7)
    from solarlab.experiments.iodine import diagnostics as diag_mod

    inv_n, inv_p = diag_mod._qss_redox_inverse_lifetimes(  # noqa: SLF001
        np.array([n0]),
        np.array([p0]),
        np.array([cm0]),
        np.array([c0_qss]),
        np.array([c2_qss]),
        single,
    )
    assert abs(float(inv_p[0]) - schur_p) / max(abs(schur_p), 1.0e-30) < 1.0e-12
    assert abs(float(inv_n[0]) - schur_n) / max(abs(schur_n), 1.0e-30) < 1.0e-12
    assert abs(float(inv_p[0]) - fd_dp) / max(abs(fd_dp), 1.0e-30) < 1.0e-7
    assert abs(float(inv_n[0]) - fd_dn) / max(abs(fd_dn), 1.0e-30) < 1.0e-7


def test_qss_redox_degenerate_limits_pure_trapping_and_1x1_srh_cycle() -> None:
    """Pure hole trapping (k_c = k_e = 0) gives zero QSS redox; k_d = k_e = 0 gives exact SRH."""
    from solarlab.experiments.iodine import diagnostics as diag_mod

    # 1. Pure trapping (k_a, k_b > 0, k_c = k_d = k_e = 0) -> zero steady recombination
    pure_trap = IodineKineticsParameters(
        k_a_m3_s=np.array([1.0e-17]),
        k_b_s_1=np.array([3.0e5]),
        k_c_m3_s=np.array([0.0]),
        k_d_m3_s=np.array([0.0]),
        k_e_m3_s=np.array([0.0]),
        n_i_sq_m6=np.array([1.0e12]),
        K_diss_m3=np.array([1.0e14]),
        n_e_star_m3=np.array([1.0e14]),
    )
    inv_n0, inv_p0 = diag_mod._qss_redox_inverse_lifetimes(  # noqa: SLF001
        np.array([1.0e21]),
        np.array([1.0e21]),
        np.array([1.0e24]),
        np.array([1.0e18]),
        np.array([1.0e12]),
        pure_trap,
    )
    assert float(inv_n0[0]) == 0.0
    assert float(inv_p0[0]) == 0.0

    # 2. Pure 1x1 I^-/I^0 SRH redox cycle (k_d = k_e = 0) -> exact analytical formula
    srh_redox = IodineKineticsParameters(
        k_a_m3_s=np.array([1.0e-17]),
        k_b_s_1=np.array([3.0e5]),
        k_c_m3_s=np.array([5.0e-13]),
        k_d_m3_s=np.array([0.0]),
        k_e_m3_s=np.array([0.0]),
        n_i_sq_m6=np.array([1.0e12]),
        K_diss_m3=np.array([1.0e14]),
        n_e_star_m3=np.array([1.0e14]),
    )
    n_v, p_v, cm_v, c0_v = 2.0e20, 1.5e20, 1.0e24, 5.0e17
    inv_n1, inv_p1 = diag_mod._qss_redox_inverse_lifetimes(  # noqa: SLF001
        np.array([n_v]),
        np.array([p_v]),
        np.array([cm_v]),
        np.array([c0_v]),
        np.array([1.0e10]),
        srh_redox,
    )
    assert srh_redox.n_1_iodine_m3 is not None
    n1 = float(srh_redox.n_1_iodine_m3[0])
    ka, kb, kc = 1.0e-17, 3.0e5, 5.0e-13
    denom = ka * p_v + kb + kc * (n_v + n1)
    expected_p = (ka * cm_v * kc * (n_v + n1)) / denom
    expected_n = (kc * c0_v * (kb + ka * p_v)) / denom
    assert math.isclose(float(inv_p1[0]), expected_p, rel_tol=1.0e-14)
    assert math.isclose(float(inv_n1[0]), expected_n, rel_tol=1.0e-14)


def test_diagnostics_exact_current_balance_and_m3_channel_sensitivity() -> None:
    """Verify exact interior current closure, M3 lifetime/L_D shortening, and layer retention."""
    prepared = _prepare_calibrated_stack()

    def _build_perm_chem(*, enable_m3: bool) -> IodineChemistryDeclaration:
        return IodineChemistryDeclaration(
            layers=(
                IodineLayerSpec.from_cgs(
                    "hbl",
                    D_minus_cm2_s=1.0e-11,
                    D_atom_cm2_s=1.0e-11,
                    D_mol_cm2_s=1.0e-12,
                    D_vacancy_cm2_s=1.0e-11,
                    initial_iodide_cm3=1.0e15,
                    initial_vacancy_cm3=1.0e15,
                    partition_minus=1.0e-3,
                    partition_vacancy=1.0e-3,
                    rate_mode="smoluchowski_capture_radius",
                    k_a_cm3_s=6.5e-13,
                    k_b_s_1=6.0e3,
                    vacancy_mobility_scatter_V_s_cm=1.0e-15 if enable_m3 else 0.0,
                ),
                IodineLayerSpec.from_cgs(
                    "absorber",
                    D_minus_cm2_s=1.0e-8,
                    D_atom_cm2_s=1.0e-8,
                    D_mol_cm2_s=1.0e-9,
                    D_vacancy_cm2_s=5.0e-9,
                    initial_iodide_cm3=1.0e18,
                    initial_vacancy_cm3=1.0e18,
                    partition_minus=1.0,
                    partition_vacancy=1.0,
                    rate_mode="smoluchowski_capture_radius",
                    k_a_cm3_s=5.0e-11,
                    k_b_s_1=3.0e5,
                    vacancy_srh_sigma_n_cm2=1.0e-15 if enable_m3 else 0.0,
                    vacancy_srh_sigma_p_cm2=1.0e-15 if enable_m3 else 0.0,
                    vacancy_srh_yield=1.0e-3 if enable_m3 else 0.0,
                    vacancy_mobility_scatter_V_s_cm=2.0e-19 if enable_m3 else 0.0,
                ),
                IodineLayerSpec.from_cgs(
                    "ebl",
                    D_minus_cm2_s=1.0e-11,
                    D_atom_cm2_s=1.0e-11,
                    D_mol_cm2_s=1.0e-12,
                    D_vacancy_cm2_s=1.0e-11,
                    initial_iodide_cm3=1.0e15,
                    initial_vacancy_cm3=1.0e15,
                    partition_minus=1.0e-3,
                    partition_vacancy=1.0e-3,
                    rate_mode="smoluchowski_capture_radius",
                    k_a_cm3_s=6.5e-13,
                    k_b_s_1=6.0e-12,
                    vacancy_mobility_scatter_V_s_cm=0.0,
                ),
            ),
            domain_mode="full_stack_permeable",
            vacancy_mode="mobile",
            initialize_equilibrium_split=True,
            interface_vacancy_srh=(
                (
                    IodineInterfaceVacancySRHSpec.from_cgs(
                        left_layer_id="hbl",
                        right_layer_id="absorber",
                        S_n_0_cm_s=10.0,
                        S_p_0_cm_s=10.0,
                        k_S_n_cm4_s=5.0e-16,
                        k_S_p_cm4_s=5.0e-16,
                    ),
                )
                if enable_m3
                else ()
            ),
        )

    dev_m2 = compile_iodine_device_1d(
        prepared, _build_perm_chem(enable_m3=False), intervals_per_layer=(5, 12, 5)
    )
    dev_m3 = compile_iodine_device_1d(
        prepared, _build_perm_chem(enable_m3=True), intervals_per_layer=(5, 12, 5)
    )

    # Dark 0 V equilibrium check on M3
    dark_m3 = solve_iodine_steady_state(dev_m3, voltage_V=0.0, generation_scale=0.0)
    assert dark_m3.converged and dark_m3.state is not None
    diag_dark = diagnose_iodine_carrier_transport(
        dev_m3, dark_m3.state, generation_scale=0.0
    )
    rc_dark = diag_dark.recombination_currents
    assert abs(rc_dark.terminal_output_current_A_m2) < 1.0e-8
    assert abs(rc_dark.radiative_current_A_m2) < 1.0e-8
    assert abs(rc_dark.total_srh_current_A_m2) < 1.0e-8
    assert abs(rc_dark.vacancy_interface_current_A_m2) < 1.0e-8
    assert abs(rc_dark.electron_continuity_balance_residual_A_m2) < 1.0e-8
    assert abs(rc_dark.hole_continuity_balance_residual_A_m2) < 1.0e-8
    assert math.isfinite(diag_dark.absorber_summary.harmonic_mean_minority_lifetime_s)

    # 1-Sun operating point comparison: M2 vs M3
    ss_m2 = solve_iodine_steady_state(dev_m2, voltage_V=0.75, generation_scale=1.0)
    ss_m3 = solve_iodine_steady_state(dev_m3, voltage_V=0.75, generation_scale=1.0)
    assert ss_m2.converged and ss_m2.state is not None
    assert ss_m3.converged and ss_m3.state is not None

    diag_m2 = diagnose_iodine_carrier_transport(dev_m2, ss_m2.state, generation_scale=1.0)
    diag_m3 = diagnose_iodine_carrier_transport(dev_m3, ss_m3.state, generation_scale=1.0)

    for diag in (diag_m2, diag_m3):
        rc = diag.recombination_currents
        assert rc.generation_current_A_m2 > 100.0
        assert abs(rc.electron_continuity_balance_residual_A_m2) < 1.0e-7
        assert abs(rc.hole_continuity_balance_residual_A_m2) < 1.0e-7
        assert np.all(np.isfinite(diag.diffusion_length_ratio_minority))
        assert np.all(np.isfinite(diag.drift_length_ratio_minority))

    # M3 bulk SRH + mobility scatter strictly lowers lifetime, L_D/d, and adds excess SRH & interface current
    assert (
        diag_m3.absorber_summary.harmonic_mean_minority_lifetime_s
        < diag_m2.absorber_summary.harmonic_mean_minority_lifetime_s
    )
    assert (
        diag_m3.absorber_summary.diffusion_length_ratio
        < diag_m2.absorber_summary.diffusion_length_ratio
    )
    assert diag_m3.recombination_currents.vacancy_srh_excess_current_A_m2 > 0.0
    assert diag_m3.recombination_currents.vacancy_interface_current_A_m2 > 0.0
    assert "hbl/absorber" in diag_m3.vacancy_interface_velocities_m_s
    assert "hbl/absorber" in diag_m3.recombination_currents.vacancy_interface_currents_by_label_A_m2

    # Layer-selective Matthiessen retention without cross-layer smearing:
    # hbl & absorber have scatter > 0 -> retention < 1; ebl has scatter == 0 -> retention == 1.0 exact
    assert diag_m3.layer_summaries["absorber"].mean_hole_mobility_retention < 1.0
    assert diag_m3.layer_summaries["hbl"].mean_hole_mobility_retention < 1.0
    assert math.isclose(
        diag_m3.layer_summaries["ebl"].mean_electron_mobility_retention,
        1.0,
        abs_tol=1.0e-15,
    )
    assert math.isclose(
        diag_m3.layer_summaries["ebl"].mean_hole_mobility_retention,
        1.0,
        abs_tol=1.0e-15,
    )

    # Also verify exact current closure on absorber_blocking with M2 (Frenkel + R_g) + full M3
    chem_abs_m2m3 = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=5.0e-9,
        perovskite_k_f_s_1=1.0e-4,
        perovskite_k_minus_f_cm3_s=1.0e-16,
        perovskite_N_lat_cm3=1.0e22,
        perovskite_k_g_cm3_s=1.0e-17,
        frenkel_redr_exponent=0.1,
        perovskite_vacancy_srh_sigma_n_cm2=1.0e-15,
        perovskite_vacancy_srh_sigma_p_cm2=1.0e-15,
        perovskite_vacancy_srh_yield=1.0e-3,
        perovskite_vacancy_mobility_scatter_V_s_cm=2.0e-19,
        interface_vacancy_srh=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                left_layer_id="hbl",
                right_layer_id="absorber",
                S_n_0_cm_s=10.0,
                S_p_0_cm_s=10.0,
                k_S_n_cm4_s=5.0e-16,
                k_S_p_cm4_s=5.0e-16,
            ),
        ),
    )
    dev_abs = compile_iodine_device_1d(prepared, chem_abs_m2m3, intervals_per_layer=(5, 12, 5))
    ss_abs = solve_iodine_steady_state(dev_abs, voltage_V=0.75, generation_scale=1.0)
    assert ss_abs.converged and ss_abs.state is not None
    diag_abs = diagnose_iodine_carrier_transport(dev_abs, ss_abs.state, generation_scale=1.0)
    assert abs(diag_abs.recombination_currents.electron_continuity_balance_residual_A_m2) < 1.0e-7
    assert abs(diag_abs.recombination_currents.hole_continuity_balance_residual_A_m2) < 1.0e-7
    assert diag_abs.recombination_currents.vacancy_srh_excess_current_A_m2 > 0.0
    assert diag_abs.recombination_currents.vacancy_interface_current_A_m2 > 0.0


def test_impedance_summary_and_json_serialization() -> None:
    """summarize_iodine_impedance extracts exact (R_DC, R_HF, C_HF, C_LF) and JSON-serializes."""
    prepared = _prepare_calibrated_stack()
    chem = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=1.0e-8,
        perovskite_k_f_s_1=1.0e-4,
        perovskite_k_minus_f_cm3_s=1.0e-16,
        perovskite_N_lat_cm3=1.0e22,
        perovskite_vacancy_srh_sigma_n_cm2=1.0e-15,
        perovskite_vacancy_srh_sigma_p_cm2=1.0e-15,
        perovskite_vacancy_srh_yield=5.0e-4,
    )
    dev = compile_iodine_device_1d(prepared, chem, intervals_per_layer=(4, 10, 4))
    ss = solve_iodine_steady_state(dev, voltage_V=0.8, generation_scale=1.0)
    assert ss.converged and ss.state is not None

    freqs = [0.0, 1.0e-2, 1.0, 1.0e3, 1.0e6]
    ac = solve_iodine_small_signal_1d(
        dev, ss.state, freqs, generation_scale=1.0, chem_mode="mobile"
    )
    rs_ext = 2.5e-4
    imp = summarize_iodine_impedance(ac, series_resistance_ohm_m2=rs_ext)
    assert math.isclose(
        imp.r_dc_ohm_m2, float(np.real(ac.impedance_Ohm_m2[0])) + rs_ext, rel_tol=1.0e-14
    )
    assert math.isclose(
        imp.r_hf_ohm_m2, float(np.real(ac.impedance_Ohm_m2[-1])) + rs_ext, rel_tol=1.0e-14
    )
    assert imp.c_lf_F_m2 == pytest.approx(float(ac.apparent_capacitance_F_m2[1]))
    assert imp.c_hf_F_m2 == pytest.approx(float(ac.apparent_capacitance_F_m2[-1]))

    diag = diagnose_iodine_carrier_transport(
        dev,
        ss.state,
        generation_scale=1.0,
        impedance_result=ac,
        series_resistance_ohm_m2=rs_ext,
    )
    assert diag.impedance_summary == imp
    payload = diag.to_summary_dict()
    assert payload["schema"] == IODINE_DIAGNOSTICS_SCHEMA
    assert payload["scientific_qualification"] is False
    # Must serialize strictly without NaN/Inf
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["impedance_summary"]["r_dc_ohm_m2"] == pytest.approx(imp.r_dc_ohm_m2)


def test_checkpoint_diagnostics_attachment_and_zero_regression_in_aging_and_mppt(
    tmp_path: Path,
) -> None:
    """Optional collect_diagnostics attaches M4a snapshots cleanly in aging & MPPT protocols."""
    prepared = _prepare_calibrated_stack()
    chem = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=1.0e-8,
        perovskite_k_f_s_1=1.0e-4,
        perovskite_k_minus_f_cm3_s=1.0e-16,
        perovskite_N_lat_cm3=1.0e22,
        perovskite_vacancy_srh_sigma_n_cm2=1.0e-15,
        perovskite_vacancy_srh_sigma_p_cm2=1.0e-15,
        perovskite_vacancy_srh_yield=5.0e-4,
        right_escape_m_s=1.0e-2,
    )
    dev = compile_iodine_device_1d(prepared, chem, intervals_per_layer=(4, 10, 4))
    bdf_opts = BDFOptions(
        initial_step_s=1.0e-5,
        min_step_s=1.0e-14,
        max_step_s=5.0,
        relative_tolerance=1.0e-3,
        absolute_tolerance=1.0e11,
        max_steps=400,
    )

    # 1. Constant-bias aging protocol with collect_diagnostics=False vs True
    proto_off = IodineAgingProtocol(
        stages=(StressRecoveryStage("stress", 5.0, 0.85, 1.0, max_step_s=2.0),),
        probe=IodineProbeSpec(mode="none"),
        bdf_options=bdf_opts,
        collect_diagnostics=False,
    )
    proto_on = IodineAgingProtocol(
        stages=(StressRecoveryStage("stress", 5.0, 0.85, 1.0, max_step_s=2.0),),
        probe=IodineProbeSpec(mode="none"),
        bdf_options=bdf_opts,
        collect_diagnostics=True,
    )
    assert proto_off.sha256 != proto_on.sha256

    res_off = run_iodine_aging_protocol(dev, proto_off)
    res_on = run_iodine_aging_protocol(dev, proto_on)
    assert all(c.diagnostics is None for c in res_off.checkpoints)
    assert all(c.diagnostics is not None for c in res_on.checkpoints)
    assert np.array_equal(res_off.checkpoints[-1].state.u, res_on.checkpoints[-1].state.u)
    assert res_on.max_relative_conservation_error < 1.0e-10

    # Bundle save/load round-trip: off omits key, on embeds JSON-valid summary
    b_off = save_iodine_aging_bundle(tmp_path / "bundle_off", res_off)
    b_on = save_iodine_aging_bundle(tmp_path / "bundle_on", res_on)
    assert all("diagnostics" not in c for c in b_off["checkpoints"])
    assert all("diagnostics" in c for c in b_on["checkpoints"])
    loaded = load_iodine_aging_bundle(tmp_path / "bundle_on")
    assert loaded["manifest"]["checkpoints"][-1]["diagnostics"]["schema"] == IODINE_DIAGNOSTICS_SCHEMA

    # 2. Periodic MPPT protocol with collect_diagnostics=True
    mppt_proto = IodineMPPTProtocol(
        cycle_duration_s=5.0,
        n_cycles=1,
        mppt_update_interval_s=5.0,
        probe=IodineProbeSpec(mode="frozen_chemistry_jv", voltages_V=tuple(np.linspace(0.0, 1.25, 13))),
        external_circuit=ExternalCircuitProtocol(series_resistance_ohm_m2=2.0e-4),
        bdf_options=bdf_opts,
        collect_diagnostics=True,
    )
    mppt_res = run_iodine_mppt_protocol(dev, mppt_proto)
    assert mppt_res.completed
    assert mppt_res.max_relative_conservation_error < 1.0e-10
    assert len(mppt_res.checkpoints) == 2
    assert all(c.diagnostics is not None for c in mppt_res.checkpoints)
    d_end = mppt_res.checkpoints[-1].diagnostics
    assert d_end is not None
    assert d_end.generation_scale == 1.0
    assert d_end.absorber_summary.diffusion_length_ratio > 0.0


def test_diagnostics_contract_validation_and_zero_recombination_safety() -> None:
    """Reject invalid inputs and keep infinite-lifetime limits NaN-free and JSON-safe."""
    prepared = _prepare_calibrated_stack()
    chem_a = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        perovskite_ka_cm3_s=0.0,
    )
    chem_b = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        perovskite_ka_cm3_s=1.0e-11,
    )
    dev_a = compile_iodine_device_1d(prepared, chem_a, intervals_per_layer=(4, 8, 4))
    dev_b = compile_iodine_device_1d(prepared, chem_b, intervals_per_layer=(4, 8, 4))
    ss_a = solve_iodine_steady_state(dev_a, voltage_V=0.0, generation_scale=0.0)
    assert ss_a.converged and ss_a.state is not None

    with pytest.raises(ContractError):
        diagnose_iodine_carrier_transport(dev_b, ss_a.state)
    with pytest.raises(ContractError):
        diagnose_iodine_carrier_transport(dev_a, ss_a.state, generation_scale=-0.1)

    # Zero-recombination unreactive device must produce finite-or-inf (no NaN) and valid JSON
    editing = prepared.to_input().editing_data()
    for lyr in editing["layers"]:
        lyr["parameters"]["B_rad"] = 0.0
        lyr["parameters"]["tau_n"] = 1.0e30
        lyr["parameters"]["tau_p"] = 1.0e30
    prep_norec = resolve_device(
        DeviceInput.model_validate(editing),
        prepared.defaults,
        prepared.resources,
        sources=prepared.sources,
    )
    dev_norec = compile_iodine_device_1d(prep_norec, chem_a, intervals_per_layer=(4, 8, 4))
    ss_nr = solve_iodine_steady_state(dev_norec, voltage_V=0.0, generation_scale=0.0)
    assert ss_nr.converged and ss_nr.state is not None
    diag_nr = diagnose_iodine_carrier_transport(dev_norec, ss_nr.state, generation_scale=0.0)
    assert not np.any(np.isnan(diag_nr.tau_eff_minority_s))
    assert not np.any(np.isnan(diag_nr.diffusion_length_minority_m))
    assert not np.any(np.isnan(diag_nr.drift_length_minority_m))
    json.dumps(diag_nr.to_summary_dict(), allow_nan=False)
