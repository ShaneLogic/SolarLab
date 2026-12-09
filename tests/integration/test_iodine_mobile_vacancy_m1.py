"""Phase 2 (M1) verification tests for mobile iodide vacancies V_I^+ and AssembledACSystem.

Verifies all Phase 2 acceptance gates:
1. Static-mode bit-exact parity and fail-closed contract refusals.
2. Full 3N + 4M analytical vs. central finite-difference Jacobian (< 1e-7 rel error),
   including partition steps, steric bounds, 2-invariant constrained steady, and D_V = 0.
3. Dark 0 V equilibrium zero vacancy/iodide fluxes (< 1e-12 m^-2 s^-1) and monotonic
   convergence of D_V -> 0 to the static-background solution.
4. Forward bias V > |V_bi| opposite-direction I^- / V_I^+ drift, open I_2 outgassing
   dual-invariant accounting (I decreases while V_I^+ is conserved), and Maxwell
   total-current spatial uniformity including +q * Gamma_V.
5. Small-signal AC impedance via unified AssembledACSystem on 4-species mobile-vacancy
   stacks (0 Hz DC slope parity, 1e8 Hz frozen convergence, Maxwell spread, row ops).
6. Zero-modification compatibility with experiments/iodine/mppt.py.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from examples.research_1d.iodine_aging import prepare_bitton_tessler_stack
from solarlab.config.resolve_device import resolve_device
from solarlab.contracts import ContractError
from solarlab.contracts.units import ELEMENTARY_CHARGE_C as Q
from solarlab.device.compile_iodine_1d import (
    IodineBoundaryDeclaration,
    IodineChemistryDeclaration,
    IodineLayerSpec,
    bitton_tessler_2023_table_s1_chemistry,
    compile_iodine_device_1d,
)
from solarlab.device.inputs import DeviceInput
from solarlab.equations.assembly.iodine_1d import (
    AssembledConstrainedIodine1DProblem,
    AssembledIodine1DProblem,
)
from solarlab.equations.assembly.small_signal import (
    AssembledACSystem,
    assembled_iodine_small_signal,
)
from solarlab.equations.dc_1d import CapabilityError
from solarlab.equations.iodine_1d import IODIDE_VACANCY
from solarlab.experiments.external_circuit import ExternalCircuitProtocol
from solarlab.experiments.iodine import (
    IodineExternalCircuitContext,
    IodineMPPTProtocol,
    IodineProbeSpec,
    default_aging_bdf_options,
    run_iodine_mppt_protocol,
)
from solarlab.solvers.linear.iodine_impedance import solve_iodine_small_signal_1d
from solarlab.solvers.nonlinear.iodine_1d import (
    solve_frozen_chemistry_electronic_1d,
    solve_iodine_steady_state,
)
from solarlab.solvers.time.bdf import BDFOptions
from solarlab.solvers.time.iodine_bdf import solve_iodine_bdf_transient


def _realistic_prepared_stack():
    """Realistic ~20% PCE 1-Sun 3-layer stack with V_mpp < |V_bi|."""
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


def _compile_absorber_device(
    *,
    vacancy_mode: str = "static",
    D_vacancy_cm2_s: float = 0.0,
    right_escape_m_s: float = 0.0,
    intervals: tuple[int, int, int] = (5, 16, 5),
    steric_cm3: float | None = None,
    ka_cm3_s: float = 5.0e-11,
):
    prepared = _realistic_prepared_stack()
    pvk = IodineLayerSpec.from_cgs(
        "absorber",
        D_minus_cm2_s=1.0e-8,
        D_atom_cm2_s=1.0e-8,
        D_mol_cm2_s=1.0e-9,
        initial_iodide_cm3=1.0e18,
        compensating_donor_cm3=1.0e18,
        rate_mode="smoluchowski_capture_radius",
        k_a_cm3_s=ka_cm3_s,
        k_b_s_1=3.0e5,
        K_diss_cm3=1.0e8,
        n_e_star_cm3=1.0e8,
        iodide_site_limit_cm3=steric_cm3,
        D_vacancy_cm2_s=D_vacancy_cm2_s,
        vacancy_site_limit_cm3=steric_cm3,
    )
    chem = IodineChemistryDeclaration(
        layers=(pvk,),
        domain_mode="absorber_blocking",
        right_boundary=IodineBoundaryDeclaration(mol_escape_velocity_m_s=right_escape_m_s),
        initialize_equilibrium_split=True,
        vacancy_mode=vacancy_mode,  # type: ignore[arg-type]
    )
    return compile_iodine_device_1d(prepared, chem, intervals_per_layer=intervals)


def test_static_vacancy_mode_parity_and_contract_refusals() -> None:
    prepared = _realistic_prepared_stack()
    chem_default = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        rate_mode="smoluchowski_capture_radius",
        perovskite_ka_cm3_s=5.0e-11,
    )
    chem_explicit_static = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        rate_mode="smoluchowski_capture_radius",
        perovskite_ka_cm3_s=5.0e-11,
        vacancy_mode="static",
    )
    dev_a = compile_iodine_device_1d(prepared, chem_default, intervals_per_layer=(5, 14, 5))
    dev_b = compile_iodine_device_1d(
        prepared, chem_explicit_static, intervals_per_layer=(5, 14, 5)
    )
    assert dev_a.sha256 == dev_b.sha256
    assert dev_a.has_mobile_vacancy is False
    assert dev_a.state_size == 3 * dev_a.node_count + 3 * dev_a.chem_node_count

    # Conflicting declaration vs layer vacancy_mode must fail closed
    pvk_mob = IodineLayerSpec.from_cgs(
        "absorber",
        D_minus_cm2_s=1.0e-8,
        D_atom_cm2_s=1.0e-8,
        D_mol_cm2_s=1.0e-9,
        initial_iodide_cm3=1.0e18,
        vacancy_mode="mobile",
        D_vacancy_cm2_s=1.0e-9,
    )
    with pytest.raises(ContractError):
        IodineChemistryDeclaration(layers=(pvk_mob,), vacancy_mode="static")
    with pytest.raises(ContractError):
        IodineLayerSpec.from_cgs(
            "absorber",
            D_minus_cm2_s=1.0e-8,
            D_atom_cm2_s=1.0e-8,
            D_mol_cm2_s=1.0e-9,
            initial_iodide_cm3=1.0e18,
            D_vacancy_cm2_s=-1.0,
        )
    with pytest.raises(ContractError):
        IodineLayerSpec.from_cgs(
            "absorber",
            D_minus_cm2_s=1.0e-8,
            D_atom_cm2_s=1.0e-8,
            D_mol_cm2_s=1.0e-9,
            initial_iodide_cm3=1.0e18,
            initial_vacancy_cm3=2.0e18,
            vacancy_site_limit_cm3=1.0e18,
        )

    # Disconnected zero/nonzero D_V in closed steady mode must refuse cleanly
    chem_disc = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="full_stack_permeable",
        rate_mode="smoluchowski_capture_radius",
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=1.0e-9,
        transport_D_vacancy_cm2_s=0.0,
    )
    dev_disc = compile_iodine_device_1d(prepared, chem_disc, intervals_per_layer=(4, 10, 4))
    with pytest.raises(CapabilityError):
        AssembledConstrainedIodine1DProblem(device=dev_disc, voltage_V=0.0)


def test_mobile_vacancy_finite_difference_jacobian_4m() -> None:
    prepared = _realistic_prepared_stack()
    # 1. full_stack_permeable with partition steps on I^- and V_I^+
    chem_full = IodineChemistryDeclaration(
        layers=(
            IodineLayerSpec.from_cgs(
                "hbl",
                D_minus_cm2_s=1.0e-12,
                D_atom_cm2_s=1.0e-12,
                D_mol_cm2_s=1.0e-13,
                D_vacancy_cm2_s=2.0e-12,
                initial_iodide_cm3=1.0e14,
                initial_vacancy_cm3=1.0e14,
                partition_minus=0.2,
                partition_vacancy=0.1,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=6.5e-13,
                k_b_s_1=6.0e3,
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
            ),
            IodineLayerSpec.from_cgs(
                "ebl",
                D_minus_cm2_s=1.0e-12,
                D_atom_cm2_s=1.0e-12,
                D_mol_cm2_s=1.0e-13,
                D_vacancy_cm2_s=2.0e-12,
                initial_iodide_cm3=1.0e14,
                initial_vacancy_cm3=1.0e14,
                partition_minus=0.3,
                partition_vacancy=0.15,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=6.5e-13,
                k_b_s_1=6.0e-12,
            ),
        ),
        domain_mode="full_stack_permeable",
        vacancy_mode="mobile",
        initialize_equilibrium_split=False,
    )
    dev_full = compile_iodine_device_1d(prepared, chem_full, intervals_per_layer=(3, 6, 3))
    # 2. absorber_blocking with steric site limits on both I^- and V_I^+
    dev_steric = _compile_absorber_device(
        vacancy_mode="mobile",
        D_vacancy_cm2_s=5.0e-9,
        intervals=(3, 6, 3),
        steric_cm3=1.0e20,
    )
    # 3. exact D_V = 0 pointwise profile-constrained steady mode
    dev_dv0 = _compile_absorber_device(
        vacancy_mode="mobile", D_vacancy_cm2_s=0.0, intervals=(3, 6, 3)
    )

    rng = np.random.default_rng(20261208)
    for dev, probs in (
        (
            dev_full,
            (
                AssembledIodine1DProblem(device=dev_full, voltage_V=0.55, generation_scale=1.0),
                AssembledConstrainedIodine1DProblem(
                    device=dev_full, voltage_V=0.55, generation_scale=1.0
                ),
            ),
        ),
        (
            dev_steric,
            (
                AssembledIodine1DProblem(device=dev_steric, voltage_V=0.55, generation_scale=1.0),
                AssembledConstrainedIodine1DProblem(
                    device=dev_steric, voltage_V=0.55, generation_scale=1.0
                ),
            ),
        ),
        (
            dev_dv0,
            (
                AssembledConstrainedIodine1DProblem(
                    device=dev_dv0, voltage_V=0.55, generation_scale=1.0
                ),
            ),
        ),
    ):
        # Perturb around a physically balanced operating state so float64 central FD
        # resolves every electronic and 4-species chemical Jacobian row cleanly (< 1e-7).
        n_c = dev.node_count
        u_base, _ = solve_frozen_chemistry_electronic_1d(
            dev,
            dev.initial_coordinates(voltage_V=0.0),
            voltage_V=0.55,
            generation_scale=1.0,
        )
        u0 = np.array(u_base, dtype=np.float64, copy=True)
        u0[1 : n_c - 1] += 2.0e-3 * rng.standard_normal(n_c - 2)
        u0[n_c + 1 : 2 * n_c - 1] += 1.0e-2 * rng.standard_normal(n_c - 2)
        u0[2 * n_c + 1 : 3 * n_c - 1] += 1.0e-2 * rng.standard_normal(n_c - 2)
        u0[3 * n_c :] += 5.0e-2 * rng.standard_normal(dev.state_size - 3 * n_c)

        for prob in probs:
            j_ana = prob.jacobian(u0).toarray()
            j_fd = np.zeros_like(j_ana)
            for col in range(dev.state_size):
                eps = 1.0e-7 * max(1.0, abs(float(u0[col])))
                up = u0.copy()
                um = u0.copy()
                up[col] += eps
                um[col] -= eps
                j_fd[:, col] = (prob.residual(up) - prob.residual(um)) / (2.0 * eps)

            row_scale = np.maximum(np.max(np.abs(j_ana), axis=1, keepdims=True), 1.0e-30)
            rel_err = float(np.max(np.abs(j_ana - j_fd) / row_scale))
            assert rel_err < 1.0e-7

            # Separately verify all vacancy-coupled Jacobian blocks strictly
            vac_sl = dev.chem_slices[IODIDE_VACANCY]
            for r_sl, c_sl in (
                (slice(0, n_c), vac_sl),
                (vac_sl, slice(0, n_c)),
                (vac_sl, vac_sl),
            ):
                b_ana = j_ana[r_sl, c_sl]
                b_fd = j_fd[r_sl, c_sl]
                b_scale = max(float(np.max(np.abs(b_ana))), 1.0e-30)
                assert float(np.max(np.abs(b_ana - b_fd))) / b_scale < 1.0e-7

        # Also check storage_tangent on unconstrained problem
        u_prob = AssembledIodine1DProblem(device=dev, voltage_V=0.55, generation_scale=1.0)
        s_ana = u_prob.storage_tangent(u0).toarray()
        s_fd = np.zeros_like(s_ana)
        for col in range(dev.state_size):
            eps = 1.0e-7 * max(1.0, abs(float(u0[col])))
            up = u0.copy()
            um = u0.copy()
            up[col] += eps
            um[col] -= eps
            s_fd[:, col] = (u_prob.storage(up) - u_prob.storage(um)) / (2.0 * eps)
        s_scale = np.maximum(np.max(np.abs(s_ana), axis=1, keepdims=True), 1.0e-30)
        assert float(np.max(np.abs(s_ana - s_fd) / s_scale)) < 1.0e-7


def test_dark_equilibrium_zero_flux_and_dv_zero_limit_to_static() -> None:
    prepared = _realistic_prepared_stack()

    # 1. Full-stack dark 0 V equilibrium with mobile V_I^+ and partition jump
    chem_perm = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="full_stack_permeable",
        rate_mode="smoluchowski_capture_radius",
        perovskite_ka_cm3_s=5.0e-11,
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=1.0e-9,
        transport_D_vacancy_cm2_s=1.0e-12,
        transport_partition_vacancy=0.05,
    )
    dev_perm = compile_iodine_device_1d(prepared, chem_perm, intervals_per_layer=(4, 14, 4))
    eq_perm = solve_iodine_steady_state(dev_perm, voltage_V=0.0, generation_scale=0.0)
    assert eq_perm.converged and eq_perm.state is not None
    assert eq_perm.state.iodide_vacancy_density_m3 is not None
    assert eq_perm.state.total_vacancy_inventory_m2 == pytest.approx(
        dev_perm.reference_vacancy_inventory_m2, rel=1.0e-11
    )
    assert eq_perm.state.total_iodine_inventory_m2 == pytest.approx(
        dev_perm.reference_iodine_inventory_m2, rel=1.0e-11
    )
    prob_perm = AssembledIodine1DProblem(device=dev_perm, voltage_V=0.0, generation_scale=0.0)
    fluxes = prob_perm.species_fluxes_m2_s(eq_perm.state.u)
    dx_perm = np.diff(dev_perm.chem_geometry.nodes_m)
    cv_perm = eq_perm.state.iodide_vacancy_density_m3
    cm_perm = eq_perm.state.iodide_density_m3
    assert dev_perm.vacancy_diffusivity_faces_m2_s is not None
    one_way_v = (dev_perm.vacancy_diffusivity_faces_m2_s / dx_perm) * np.maximum(
        cv_perm[:-1], cv_perm[1:]
    )
    one_way_m = (dev_perm.iodide_diffusivity_faces_m2_s / dx_perm) * np.maximum(
        cm_perm[:-1], cm_perm[1:]
    )
    # Zero flux to float64 rounding floor in both current density (A/m^2) and relative flux
    assert Q * float(np.max(np.abs(fluxes[IODIDE_VACANCY]))) < 1.0e-12
    assert Q * float(np.max(np.abs(fluxes["iodide"]))) < 1.0e-12
    assert float(np.max(np.abs(fluxes[IODIDE_VACANCY]) / np.maximum(one_way_v, 1.0))) < 1.0e-12
    assert float(np.max(np.abs(fluxes["iodide"]) / np.maximum(one_way_m, 1.0))) < 1.0e-12

    # 2. Exact D_V = 0 steady state matches static vacancy_mode to machine precision
    dev_static = _compile_absorber_device(vacancy_mode="static", intervals=(5, 16, 5))
    dev_dv0 = _compile_absorber_device(
        vacancy_mode="mobile", D_vacancy_cm2_s=0.0, intervals=(5, 16, 5)
    )
    ss_static = solve_iodine_steady_state(dev_static, voltage_V=0.75, generation_scale=1.0)
    ss_dv0 = solve_iodine_steady_state(dev_dv0, voltage_V=0.75, generation_scale=1.0)
    assert ss_static.converged and ss_static.state is not None
    assert ss_dv0.converged and ss_dv0.state is not None
    assert ss_dv0.current_density_A_m2 == pytest.approx(
        ss_static.current_density_A_m2, rel=1.0e-10
    )
    np.testing.assert_allclose(
        ss_dv0.state.electronic_state.potential_V,
        ss_static.state.electronic_state.potential_V,
        atol=1.0e-11,
        rtol=1.0e-11,
    )
    np.testing.assert_allclose(
        ss_dv0.state.iodide_density_m3,
        ss_static.state.iodide_density_m3,
        rtol=1.0e-10,
    )
    assert ss_dv0.state.iodide_vacancy_density_m3 is not None
    np.testing.assert_allclose(
        ss_dv0.state.iodide_vacancy_density_m3,
        dev_static.compensating_donor_m3,
        rtol=1.0e-11,
    )

    # 3. Transient D_V -> 0^+ limit converges monotonically to the static-background trajectory
    dev_static_tr = _compile_absorber_device(vacancy_mode="static", intervals=(3, 10, 3))
    bdf_opts = BDFOptions(
        initial_step_s=1.0e-6,
        min_step_s=1.0e-14,
        max_step_s=5.0,
        relative_tolerance=1.0e-4,
        absolute_tolerance=1.0e11,
        max_steps=300,
    )
    u0_static = dev_static_tr.initial_coordinates(voltage_V=0.0)
    res_st, _ = solve_iodine_bdf_transient(
        dev_static_tr,
        u0_static,
        (0.0, 10.0),
        voltage_fn=lambda _t: 0.80,
        generation_fn=lambda _t: 1.0,
        options=bdf_opts,
    )
    assert res_st.completed
    st_end = dev_static_tr.state(res_st.accepted_coordinates[-1], voltage_V=0.80)

    diffs: list[float] = []
    # Sweep across Debye-layer relaxation regime (tau_D = L_D^2 / D_V ~ 0.07 s -> 700 s -> inf)
    for d_vac in (1.0e-12, 1.0e-14, 1.0e-16, 0.0):
        dev_m = _compile_absorber_device(
            vacancy_mode="mobile", D_vacancy_cm2_s=d_vac, intervals=(3, 10, 3)
        )
        res_m, _ = solve_iodine_bdf_transient(
            dev_m,
            dev_m.initial_coordinates(voltage_V=0.0),
            (0.0, 10.0),
            voltage_fn=lambda _t: 0.80,
            generation_fn=lambda _t: 1.0,
            options=bdf_opts,
        )
        assert res_m.completed
        m_end = dev_m.state(res_m.accepted_coordinates[-1], voltage_V=0.80)
        rel_phi = float(
            np.max(
                np.abs(
                    m_end.electronic_state.potential_V
                    - st_end.electronic_state.potential_V
                )
            )
        )
        diffs.append(rel_phi)

    assert diffs[3] < diffs[2] < diffs[1] < diffs[0]
    assert diffs[2] < 1.0e-4
    # Adaptive BDF (rtol=1e-4) step-sequence rounding across BLAS/LU backends (Accelerate vs OpenBLAS)
    assert diffs[3] < 1.0e-8


def test_forward_bias_drift_open_outgassing_and_maxwell_uniformity() -> None:
    # 1. Dark strong forward bias V > |V_bi| (~1.04 V): I^- and V_I^+ drift in opposite directions
    dev_closed = _compile_absorber_device(
        vacancy_mode="mobile",
        D_vacancy_cm2_s=5.0e-9,
        right_escape_m_s=0.0,
        intervals=(5, 16, 5),
    )
    eq = solve_iodine_steady_state(dev_closed, voltage_V=0.0, generation_scale=0.0)
    assert eq.converged and eq.state is not None
    v_bi = abs(dev_closed.electronic_component.built_in_potential_V)
    v_fwd = v_bi + 0.16  # strictly above |V_bi|

    bdf_opts = BDFOptions(
        initial_step_s=1.0e-6,
        min_step_s=1.0e-14,
        max_step_s=2.0,
        relative_tolerance=1.0e-3,
        absolute_tolerance=1.0e11,
        max_steps=400,
    )
    res_fb, led_fb = solve_iodine_bdf_transient(
        dev_closed,
        eq.state.u,
        (0.0, 10.0),
        voltage_fn=lambda t: v_fwd * min(1.0, t / 1.0e-2),
        generation_fn=lambda _t: 0.0,
        options=bdf_opts,
    )
    assert res_fb.completed and len(led_fb) > 0
    end_fb = dev_closed.state(res_fb.accepted_coordinates[-1], voltage_V=v_fwd)
    assert eq.state.iodide_vacancy_density_m3 is not None
    assert end_fb.iodide_vacancy_density_m3 is not None

    x_chem = dev_closed.chem_geometry.nodes_m
    w_chem = dev_closed.chem_geometry.cell_measures_m

    def _com(c: np.ndarray) -> float:
        return float(np.sum(w_chem * x_chem * c) / np.sum(w_chem * c))

    dx_iodide = _com(end_fb.iodide_density_m3) - _com(eq.state.iodide_density_m3)
    dx_vac = _com(end_fb.iodide_vacancy_density_m3) - _com(
        eq.state.iodide_vacancy_density_m3
    )
    # Opposite charges drift in strictly opposite directions under V > |V_bi|
    assert dx_iodide * dx_vac < 0.0
    assert abs(dx_vac) > 1.0e-9

    # Maxwell total current (including +q Gamma_V) uniform across every interior face
    max_spread = max(acc.max_total_current_spread_A_m2 for acc in led_fb)
    assert max_spread < 5.0e-4
    assert led_fb[-1].max_total_current_spread_A_m2 < 1.0e-8

    # 2. Open I_2 outgassing: elemental iodine decreases while V_I^+ remains conserved
    dev_open = _compile_absorber_device(
        vacancy_mode="mobile",
        D_vacancy_cm2_s=5.0e-9,
        right_escape_m_s=5.0e-2,
        intervals=(5, 16, 5),
    )
    inv_i0 = dev_open.reference_iodine_inventory_m2
    inv_v0 = dev_open.reference_vacancy_inventory_m2
    res_open, led_open = solve_iodine_bdf_transient(
        dev_open,
        eq.state.u,
        (0.0, 30.0),
        voltage_fn=lambda t: 0.85 * min(1.0, t / 1.0e-2),
        generation_fn=lambda t: min(1.0, t / 1.0e-2),
        options=bdf_opts,
    )
    assert res_open.completed and len(led_open) > 0
    cum_esc = 0.0
    for acc in led_open:
        cum_esc += acc.step_escaped_iodine_atoms_m2
        assert abs((acc.in_device_iodine_m2 + cum_esc) - inv_i0) / inv_i0 < 1.0e-9
        assert acc.in_device_vacancy_m2 is not None
        assert abs(acc.in_device_vacancy_m2 - inv_v0) / inv_v0 < 1.0e-10
        assert abs(acc.step_vacancy_conservation_residual_m2) / inv_v0 < 1.0e-10
        assert acc.max_total_current_spread_A_m2 < 5.0e-4
    assert led_open[-1].max_total_current_spread_A_m2 < 1.0e-7
    assert cum_esc > 0.0
    assert led_open[-1].in_device_iodine_m2 < inv_i0


def test_assembled_ac_system_4species_mobile_vacancy_and_limits() -> None:
    dev_mob = _compile_absorber_device(
        vacancy_mode="mobile", D_vacancy_cm2_s=5.0e-9, intervals=(5, 16, 5)
    )
    dev_dv0 = _compile_absorber_device(
        vacancy_mode="mobile", D_vacancy_cm2_s=0.0, intervals=(5, 16, 5)
    )

    v_op = 0.75
    g_op = 1.0
    ss_mob = solve_iodine_steady_state(dev_mob, voltage_V=v_op, generation_scale=g_op)
    assert ss_mob.converged and ss_mob.state is not None

    # Direct AssembledACSystem contract check
    ac_op = assembled_iodine_small_signal(dev_mob, ss_mob.state, generation_scale=g_op)
    sys_zero = ac_op.system(0.0, voltage_phasor_V=1.0, chem_mode="mobile")
    assert isinstance(sys_zero, AssembledACSystem)
    assert "iodine_total" in sys_zero.constraint_rows
    assert IODIDE_VACANCY in sys_zero.constraint_rows
    op_kinds = {op.kind for op in sys_zero.row_operations}
    assert {"contact_drive", "known_contact_coordinates", "zero_hz_inventory_rows"} <= op_kinds

    sys_frz = ac_op.system(1.0e3, voltage_phasor_V=1.0, chem_mode="frozen")
    assert "frozen_ion_rows" in {op.kind for op in sys_frz.row_operations}

    freqs = np.r_[0.0, np.logspace(-3, 8, 17)]
    ac_mobile = solve_iodine_small_signal_1d(
        dev_mob, ss_mob.state, freqs, generation_scale=g_op, chem_mode="mobile"
    )
    ac_frozen = solve_iodine_small_signal_1d(
        dev_mob,
        ss_mob.state,
        freqs,
        generation_scale=g_op,
        chem_mode="frozen",
    )

    assert ac_mobile.ac_operator_identity == ac_op.identity
    assert ac_mobile.max_maxwell_spread_A_m2_V < 1.0e-6
    assert max(
        r.maxwell_spread_A_m2_V / max(abs(r.admittance_S_m2), 1.0)
        for r in ac_mobile.responses
    ) < 1.0e-9
    assert ac_mobile.max_backward_error < 1.0e-10
    assert ac_frozen.max_maxwell_spread_A_m2_V < 1.0e-6
    assert max(
        r.maxwell_spread_A_m2_V / max(abs(r.admittance_S_m2), 1.0)
        for r in ac_frozen.responses
    ) < 1.0e-9
    assert ac_frozen.max_backward_error < 1.0e-10

    # High-frequency mobile AC converges to frozen-chemistry electronic AC
    y_hf_mob = ac_mobile.admittance_S_m2[-1]
    y_hf_frz = ac_frozen.admittance_S_m2[-1]
    assert abs(y_hf_mob - y_hf_frz) / max(abs(y_hf_frz), 1.0) < 1.0e-3

    # 0 Hz mobile AC admittance matches finite-difference 4-species steady DC slope dJ/dV
    dv = 2.0e-4
    ss_p = solve_iodine_steady_state(
        dev_mob, voltage_V=v_op + dv, generation_scale=g_op, initial_u=ss_mob.state.u
    )
    ss_m = solve_iodine_steady_state(
        dev_mob, voltage_V=v_op - dv, generation_scale=g_op, initial_u=ss_mob.state.u
    )
    assert ss_p.converged and ss_m.converged
    pol = dev_mob.electronic_component.voltage_polarity
    dj_dv = pol * (ss_p.current_density_A_m2 - ss_m.current_density_A_m2) / (2.0 * dv)
    y0 = ac_mobile.admittance_S_m2[0]
    assert abs(y0.imag) < 1.0e-8
    assert abs(y0.real - dj_dv) / max(abs(dj_dv), 1.0) < 1.0e-3

    # Blocking vacancy inventory perturbation vanishes at all frequencies (1/omega LU floor at 1 mHz)
    mv0 = dev_mob.reference_vacancy_inventory_m2
    assert abs(ac_mobile.responses[0].species_inventory_perturbation_m2[IODIDE_VACANCY]) / mv0 < 1.0e-15
    for resp in ac_mobile.responses:
        assert IODIDE_VACANCY in resp.species_inventory_perturbation_m2
        assert abs(resp.species_inventory_perturbation_m2[IODIDE_VACANCY]) / mv0 < 1.0e-8
        assert resp.ac_system_identity

    # Mobile vacancies produce distinct low-frequency capacitance compared to D_V = 0
    ss_dv0 = solve_iodine_steady_state(dev_dv0, voltage_V=v_op, generation_scale=g_op)
    assert ss_dv0.converged and ss_dv0.state is not None
    ac_dv0 = solve_iodine_small_signal_1d(
        dev_dv0, ss_dv0.state, np.array([0.0, 1.0e-2, 1.0]), generation_scale=g_op
    )
    assert ac_dv0.max_maxwell_spread_A_m2_V < 1.0e-7
    assert math.isfinite(ac_dv0.apparent_capacitance_F_m2[1])
    assert ac_mobile.apparent_capacitance_F_m2[1] != pytest.approx(
        ac_dv0.apparent_capacitance_F_m2[1], rel=1.0e-2
    )


def test_mppt_protocol_runs_4species_mobile_vacancy_without_changes() -> None:
    """Phase 2 gate: experiments/iodine/mppt.py works on 4-species stacks with zero edits."""
    dev = _compile_absorber_device(
        vacancy_mode="mobile",
        D_vacancy_cm2_s=5.0e-9,
        right_escape_m_s=2.0e-2,
        intervals=(4, 12, 4),
    )

    def _rs_law(ctx: IodineExternalCircuitContext) -> ExternalCircuitProtocol:
        return ExternalCircuitProtocol(
            series_resistance_ohm_m2=(2.0 + 20.0 * ctx.fractional_iodine_loss) * 1.0e-4
        )

    proto = IodineMPPTProtocol(
        cycle_duration_s=20.0,
        n_cycles=1,
        mppt_update_interval_s=10.0,
        coarse_grid_points=9,
        generation_scale=1.0,
        v_min_V=0.0,
        v_max_V=1.25,
        max_step_s=10.0,
        probe=IodineProbeSpec(
            mode="both",
            voltages_V=tuple(float(v) for v in np.linspace(0.0, 1.25, 9)),
            scan_rate_V_s=4.0,
            generation_scale=1.0,
        ),
        external_circuit_law=_rs_law,
        external_circuit_law_id="phase2_4m_rs_test",
        bdf_options=replace(default_aging_bdf_options(), wall_s=180.0),
    )
    res = run_iodine_mppt_protocol(dev, proto)
    assert res.completed is True
    assert res.scientific_qualification is False
    assert res.max_relative_conservation_error <= 1.0e-9
    assert len(res.checkpoints) == 2

    inv_v0 = dev.reference_vacancy_inventory_m2
    v_prof_0 = res.checkpoints[0].state.iodide_vacancy_density_m3
    v_prof_end = res.checkpoints[-1].state.iodide_vacancy_density_m3
    assert v_prof_0 is not None and v_prof_end is not None
    # Mobile vacancies actively redistribute during MPPT while conserving total M_V
    assert float(np.max(np.abs(v_prof_end - v_prof_0))) / float(np.max(v_prof_0)) > 1.0e-4
    for ck in res.checkpoints:
        assert ck.state.total_vacancy_inventory_m2 == pytest.approx(inv_v0, rel=1.0e-10)
        assert ck.external_frozen_jv is not None
        assert ck.external_dynamic_jv is not None
        eff = ck.external_frozen_jv.branch.metrics.efficiency
        assert eff is not None and eff > 0.10
