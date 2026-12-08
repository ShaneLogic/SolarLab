"""Phase 3 (M2) verification tests for dynamic iodide vacancy generation.

Verifies all Phase 3 acceptance gates:
1. 6-species, 7-reaction stoichiometry (charge neutrality and signed net
   stoichiometry ``a_net = [0, 0, 1, 1, 2, -1]``) and cyclic Wegscheider
   detailed balance ``k_g * N_lat / k_{-g} == K_Fr * n_{1,I} / n_i^2``.
2. Exact 6x6 kinetics Jacobian and full (3N + 4M) assembled sparse Jacobian
   vs. central finite differences (< 1e-7), including REDR modulation,
   ``finite_site_depletion`` & ``dilute_constant_lattice`` closures, and
   single-row ``IodineNetStoichiometryTerm`` steady constraint.
3. Dark 0 V equilibrium satisfies ``R_f^net = R_g^net = 0`` and zero ion
   fluxes simultaneously to machine precision on both ``absorber_blocking``
   (finite-site) and ``full_stack_permeable`` (dilute with partition steps).
4. Closed-domain light/forward-bias -> dark recovery cycle drives reversible
   vacancy generation & annihilation while conserving signed net stoichiometry
   to < 1e-10, plus 0 Hz ``AssembledACSystem`` DC-slope parity.
5. Open-boundary ``I_2`` outgassing pulls net ``V_I^+`` accumulation out of the
   lattice while conserving ``(M_I - M_V) + M_esc == M_I(0) - M_V(0)`` to
   < 1e-10, including full compatibility with ``run_iodine_mppt_protocol``.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from scipy.sparse import csc_matrix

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
    initialize_iodine_aging_state,
    run_iodine_mppt_protocol,
)
from solarlab.experiments.iodine_aging import (
    IodineAgingProtocol,
    StressRecoveryStage,
    run_iodine_aging_protocol,
)
from solarlab.physics.chemistry import IodineKineticsParameters, StoichiometricNetwork
from solarlab.physics.chemistry.iodine_kinetics import (
    equilibrium_iodine_vacancy_populations_m3,
    evaluate_iodine_vacancy_kinetics,
    evaluate_vacancy_generation_channels,
)
from solarlab.physics.chemistry.stoichiometry import (
    CANONICAL_IODINE_VACANCY_NETWORK,
    IODINE_VACANCY_REACTIONS,
    IODINE_VACANCY_SPECIES,
)
from solarlab.solvers.nonlinear.newton import factorize
from solarlab.solvers.linear.iodine_impedance import solve_iodine_small_signal_1d
from solarlab.solvers.nonlinear.iodine_1d import (
    solve_frozen_chemistry_electronic_1d,
    solve_iodine_steady_state,
)
from solarlab.solvers.time.bdf import BDFOptions
from solarlab.solvers.time.iodine_bdf import solve_iodine_bdf_transient


def _realistic_prepared_stack():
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


def _compile_m2_absorber(
    *,
    D_vacancy_cm2_s: float = 5.0e-9,
    initial_iodide_cm3: float = 1.0e18,
    initial_vacancy_cm3: float = 1.0e18,
    k_f_s_1: float = 1.0e-5,
    k_minus_f_cm3_s: float = 1.2e-19,
    N_lat_cm3: float = 1.2e22,
    k_g_cm3_s: float = 1.0e-22,
    frenkel_redr_exponent: float = 0.0,
    frenkel_redr_reference_cm3: float = 1.0e14,
    frenkel_lattice_closure: str | None = None,
    right_escape_m_s: float = 0.0,
    intervals: tuple[int, int, int] = (5, 16, 5),
):
    """Compile absorber-blocking M2 stack with K_Fr ~ (1e18 cm^-3)^2."""
    prepared = _realistic_prepared_stack()
    pvk = IodineLayerSpec.from_cgs(
        "absorber",
        D_minus_cm2_s=1.0e-8,
        D_atom_cm2_s=1.0e-8,
        D_mol_cm2_s=1.0e-9,
        D_vacancy_cm2_s=D_vacancy_cm2_s,
        initial_iodide_cm3=initial_iodide_cm3,
        initial_vacancy_cm3=initial_vacancy_cm3,
        compensating_donor_cm3=initial_vacancy_cm3,
        rate_mode="smoluchowski_capture_radius",
        k_a_cm3_s=5.0e-11,
        k_b_s_1=3.0e5,
        K_diss_cm3=1.0e8,
        n_e_star_cm3=1.0e8,
        k_f_s_1=k_f_s_1,
        k_minus_f_cm3_s=k_minus_f_cm3_s,
        N_lat_cm3=N_lat_cm3,
        k_g_cm3_s=k_g_cm3_s,
        frenkel_redr_exponent=frenkel_redr_exponent,
        frenkel_redr_reference_cm3=frenkel_redr_reference_cm3,
    )
    chem = IodineChemistryDeclaration(
        layers=(pvk,),
        domain_mode="absorber_blocking",
        right_boundary=IodineBoundaryDeclaration(mol_escape_velocity_m_s=right_escape_m_s),
        initialize_equilibrium_split=True,
        vacancy_mode="mobile",
        frenkel_lattice_closure=frenkel_lattice_closure,  # type: ignore[arg-type]
    )
    return compile_iodine_device_1d(prepared, chem, intervals_per_layer=intervals)


def test_stoichiometry_and_vacancy_kinetics_detailed_balance_and_fd_jacobian() -> None:
    net = CANONICAL_IODINE_VACANCY_NETWORK
    assert net.species_ids == IODINE_VACANCY_SPECIES
    assert net.reaction_ids == IODINE_VACANCY_REACTIONS
    assert np.array_equal(net.charge_numbers @ net.nu, np.zeros(7, dtype=np.int64))
    assert np.array_equal(net.iodine_atom_counts @ net.nu, np.zeros(7, dtype=np.int64))
    assert list(net.iodine_atom_counts) == [0, 0, 1, 1, 2, -1]

    # Reject non-conserving reaction stoichiometry on 6-species network
    bad_nu = np.array(net.nu, copy=True)
    bad_nu[5, 5] = -1  # violates both charge and signed net stoichiometry
    with pytest.raises(ContractError, match="conservation_violated"):
        StoichiometricNetwork(
            species_ids=IODINE_VACANCY_SPECIES,
            reaction_ids=IODINE_VACANCY_REACTIONS,
            nu=bad_nu,
            charge_numbers=net.charge_numbers,
            iodine_atom_counts=net.iodine_atom_counts,
        )

    vt_eV = 0.02585199
    ni_sq = (7.0e24) * (2.5e24) * math.exp(-1.6 / vt_eV)
    size = 5
    for closure in ("finite_site_depletion", "dilute_constant_lattice"):
        params = IodineKineticsParameters(
            k_a_m3_s=np.full(size, 5.0e-17),
            k_b_s_1=np.full(size, 3.0e5),
            k_c_m3_s=np.full(size, 5.0e-13),
            k_d_m3_s=np.full(size, 5.0e-21),
            k_e_m3_s=np.full(size, 1.3e-14),
            n_i_sq_m6=np.full(size, ni_sq),
            K_diss_m3=np.full(size, 1.0e14),
            n_e_star_m3=np.full(size, 1.0e14),
            k_f_s_1=np.full(size, 1.0e-5),
            k_minus_f_m3_s=np.full(size, 1.2e-25),
            N_lat_m3=np.full(size, 1.2e28),
            k_g_m3_s=np.full(size, 1.0e-24),
            frenkel_lattice_closure=closure,  # type: ignore[arg-type]
            frenkel_redr_exponent=np.full(size, 0.5),
            frenkel_redr_reference_m3=np.full(size, 1.0e20),
        )
        assert params.has_vacancy_reactions and params.has_hole_vacancy_generation
        assert params.k_minus_g_m3_s is not None and params.n_1_iodine_m3 is not None
        # Exact cyclic Wegscheider identity: (k_g * N_lat / k_{-g}) == K_Fr * n_{1,I} / n_i^2
        lhs = (params.k_g_m3_s * params.N_lat_m3) / params.k_minus_g_m3_s  # type: ignore[operator]
        rhs = params.frenkel_equilibrium_constant_m6 * (
            params.n_1_iodine_m3 / params.n_i_sq_m6
        )
        np.testing.assert_allclose(lhs, rhs, rtol=1.0e-14)

        # Dark thermal equilibrium across negative, zero, and positive net stoichiometry
        ni = math.sqrt(ni_sq)
        n_eq = ni * np.logspace(-3.0, 3.0, size)
        p_eq = ni_sq / n_eq
        q_net = np.array([-5.0e23, -1.0e23, 0.0, 1.0e23, 5.0e23], dtype=np.float64)
        cm_eq, c0_eq, c2_eq, cv_eq = equilibrium_iodine_vacancy_populations_m3(
            q_net, n_eq, params
        )
        np.testing.assert_allclose(
            cm_eq + c0_eq + 2.0 * c2_eq - cv_eq, q_net, rtol=1.0e-13, atol=1.0e10
        )

        ev_eq = evaluate_iodine_vacancy_kinetics(
            n_eq, p_eq, cm_eq, c0_eq, c2_eq, cv_eq, params
        )
        # Forward scales for R_f and R_g at dark equilibrium
        rf_fwd = np.maximum(params.k_minus_f_m3_s * cv_eq * cm_eq, 1.0)  # type: ignore[operator]
        rg_fwd = np.maximum(params.k_minus_g_m3_s * cv_eq * c0_eq, 1.0)
        np.testing.assert_allclose(ev_eq.rates_m3_s[5] / rf_fwd, 0.0, atol=1.0e-13)
        np.testing.assert_allclose(ev_eq.rates_m3_s[6] / rg_fwd, 0.0, atol=1.0e-13)
        for sp in range(6):
            sp_scale = np.maximum(ev_eq.rates_m3_s[0], rf_fwd)
            np.testing.assert_allclose(
                ev_eq.sources_m3_s[sp] / sp_scale, 0.0, atol=1.0e-13
            )

        # Off-equilibrium 6x6 analytical Jacobian vs central FD (< 1e-8)
        state = np.stack(
            (
                np.full(size, 3.0e21),
                np.full(size, 2.0e21),
                np.linspace(5.0e23, 2.0e24, size),
                np.linspace(1.0e19, 5.0e19, size),
                np.linspace(1.0e17, 4.0e17, size),
                np.linspace(6.0e23, 1.8e24, size),
            ),
            axis=0,
        )
        ev = evaluate_iodine_vacancy_kinetics(*state, params, derivatives=True)
        assert ev.dsources_dstate is not None
        # Nullspace conservation on analytical Jacobian
        np.testing.assert_allclose(
            np.einsum("s,sjm->jm", net.charge_numbers.astype(float), ev.dsources_dstate),
            0.0,
            atol=1.0e-6,
        )
        np.testing.assert_allclose(
            np.einsum(
                "s,sjm->jm", net.iodine_atom_counts.astype(float), ev.dsources_dstate
            ),
            0.0,
            atol=1.0e-6,
        )
        eps_mach = float(np.finfo(np.float64).eps)
        fd = np.zeros_like(ev.dsources_dstate)
        round_floor = np.zeros_like(ev.dsources_dstate)
        for j in range(6):
            eps = 1.0e-6 * state[j]
            sp_p = state.copy()
            sp_m = state.copy()
            sp_p[j] += eps
            sp_m[j] -= eps
            src_p = evaluate_iodine_vacancy_kinetics(
                *sp_p, params, derivatives=False
            ).sources_m3_s
            src_m = evaluate_iodine_vacancy_kinetics(
                *sp_m, params, derivatives=False
            ).sources_m3_s
            fd[:, j, :] = (src_p - src_m) / (2.0 * eps[None, :])
            round_floor[:, j, :] = (
                256.0
                * eps_mach
                * (np.abs(src_p) + np.abs(src_m))
                / (2.0 * eps[None, :])
            )
        assert np.all(
            np.abs(ev.dsources_dstate - fd)
            <= 1.0e-8 * np.abs(ev.dsources_dstate) + round_floor + 1.0e-20
        )

        # Also test isolated vacancy channels (R_f, R_g) on a balanced state where
        # R_f and R_g forward/reverse terms are comparable so every single one of
        # the 6x6 partials is verified to < 1e-8 with zero cancellation masking.
        params_bal = IodineKineticsParameters(
            k_a_m3_s=params.k_a_m3_s,
            k_b_s_1=params.k_b_s_1,
            k_c_m3_s=params.k_c_m3_s,
            k_d_m3_s=params.k_d_m3_s,
            k_e_m3_s=params.k_e_m3_s,
            n_i_sq_m6=params.n_i_sq_m6,
            K_diss_m3=params.K_diss_m3,
            n_e_star_m3=params.n_e_star_m3,
            k_f_s_1=params.k_f_s_1,
            k_minus_f_m3_s=params.k_minus_f_m3_s,
            N_lat_m3=params.N_lat_m3,
            k_g_m3_s=np.full(size, 1.0e-25),
            frenkel_lattice_closure=closure,
            frenkel_redr_exponent=0.5,
            frenkel_redr_reference_m3=1.0e20,
        )
        state_bal = state.copy()
        state_bal[3] = np.linspace(1.0e23, 5.0e23, size)
        ev_v = evaluate_vacancy_generation_channels(
            state_bal[0],
            state_bal[1],
            state_bal[2],
            state_bal[3],
            state_bal[5],
            params_bal,
            derivatives=True,
        )
        assert ev_v.dsources_dstate is not None
        fd_v = np.zeros_like(ev_v.dsources_dstate)
        for j in range(6):
            eps = 1.0e-6 * state_bal[j]
            sp_p = state_bal.copy()
            sp_m = state_bal.copy()
            sp_p[j] += eps
            sp_m[j] -= eps
            fd_v[:, j, :] = (
                evaluate_vacancy_generation_channels(
                    sp_p[0], sp_p[1], sp_p[2], sp_p[3], sp_p[5], params_bal, derivatives=False
                ).sources_m3_s
                - evaluate_vacancy_generation_channels(
                    sp_m[0], sp_m[1], sp_m[2], sp_m[3], sp_m[5], params_bal, derivatives=False
                ).sources_m3_s
            ) / (2.0 * eps[None, :])
        scale_v = np.maximum(np.abs(ev_v.dsources_dstate), 1.0e-20)
        assert float(np.max(np.abs(ev_v.dsources_dstate - fd_v) / scale_v)) < 1.0e-7

    # Contract refusals: cyclic detailed-balance violation & static-mode dynamic generation
    with pytest.raises(ContractError, match="wegscheider_cyclic_vacancy_balance_violated"):
        IodineKineticsParameters(
            k_a_m3_s=np.full(3, 5.0e-17),
            k_b_s_1=np.full(3, 3.0e5),
            k_c_m3_s=np.full(3, 5.0e-13),
            k_d_m3_s=np.full(3, 5.0e-21),
            k_e_m3_s=np.full(3, 1.3e-14),
            n_i_sq_m6=np.full(3, ni_sq),
            K_diss_m3=np.full(3, 1.0e14),
            n_e_star_m3=np.full(3, 1.0e14),
            k_f_s_1=np.full(3, 1.0e-5),
            k_minus_f_m3_s=np.full(3, 1.2e-25),
            N_lat_m3=np.full(3, 1.2e28),
            k_g_m3_s=np.full(3, 1.0e-28),
            k_minus_g_m3_s=np.full(3, 1.0e-20),  # inconsistent with cyclic balance!
        )

    with pytest.raises(ContractError, match="dynamic_vacancy_generation_requires_mobile"):
        bitton_tessler_2023_table_s1_chemistry(
            domain_mode="absorber_blocking",
            vacancy_mode="static",
            perovskite_k_f_s_1=1.0e-5,
            perovskite_k_minus_f_cm3_s=1.2e-19,
            perovskite_N_lat_cm3=1.2e22,
        )


def test_m2_full_4m_assembled_jacobian_and_single_constraint_rank() -> None:
    # 1. Absorber-blocking finite_site_depletion with R_f + R_g + REDR
    dev_abs = _compile_m2_absorber(
        D_vacancy_cm2_s=5.0e-9,
        frenkel_redr_exponent=0.5,
        intervals=(3, 6, 3),
    )
    assert dev_abs.has_dynamic_vacancy_generation
    assert dev_abs.kinetics.frenkel_lattice_closure == "finite_site_depletion"

    # 2. Full-stack permeable with partition steps (auto dilute_constant_lattice)
    prepared = _realistic_prepared_stack()
    chem_perm = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="full_stack_permeable",
        rate_mode="smoluchowski_capture_radius",
        perovskite_ka_cm3_s=5.0e-11,
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=5.0e-9,
        transport_D_vacancy_cm2_s=2.0e-12,
        transport_partition_vacancy=0.1,
        perovskite_k_f_s_1=1.0e-5,
        perovskite_k_minus_f_cm3_s=1.2e-19,
        perovskite_N_lat_cm3=1.2e22,
        perovskite_k_g_cm3_s=1.0e-22,
    )
    dev_perm = compile_iodine_device_1d(prepared, chem_perm, intervals_per_layer=(3, 6, 3))
    assert dev_perm.has_dynamic_vacancy_generation
    assert dev_perm.kinetics.frenkel_lattice_closure == "dilute_constant_lattice"

    # 3. D_V = 0 with active Frenkel kinetics on every absorber node stays full rank!
    dev_dv0_rxn = _compile_m2_absorber(D_vacancy_cm2_s=0.0, intervals=(3, 6, 3))

    # 4. Disconnected D_V = 0 on unreactive outer transport layers must refuse in steady mode
    chem_null = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="full_stack_permeable",
        rate_mode="smoluchowski_capture_radius",
        perovskite_ka_cm3_s=5.0e-11,
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=5.0e-9,
        transport_D_vacancy_cm2_s=0.0,
        perovskite_k_f_s_1=1.0e-5,
        perovskite_k_minus_f_cm3_s=1.2e-19,
        perovskite_N_lat_cm3=1.2e22,
    )
    dev_null = compile_iodine_device_1d(prepared, chem_null, intervals_per_layer=(3, 6, 3))
    with pytest.raises(CapabilityError):
        AssembledConstrainedIodine1DProblem(device=dev_null, voltage_V=0.0)

    rng = np.random.default_rng(20261209)
    for dev in (dev_abs, dev_perm, dev_dv0_rxn):
        n_c = dev.node_count
        u_base, _ = solve_frozen_chemistry_electronic_1d(
            dev,
            dev.initial_coordinates(voltage_V=0.0),
            voltage_V=0.65,
            generation_scale=1.0,
        )
        u0 = np.array(u_base, dtype=np.float64, copy=True)
        u0[1 : n_c - 1] += 2.0e-3 * rng.standard_normal(n_c - 2)
        u0[n_c + 1 : 2 * n_c - 1] += 1.0e-2 * rng.standard_normal(n_c - 2)
        u0[2 * n_c + 1 : 3 * n_c - 1] += 1.0e-2 * rng.standard_normal(n_c - 2)
        u0[3 * n_c :] += 5.0e-2 * rng.standard_normal(dev.state_size - 3 * n_c)

        for prob in (
            AssembledIodine1DProblem(device=dev, voltage_V=0.65, generation_scale=1.0),
            AssembledConstrainedIodine1DProblem(
                device=dev, voltage_V=0.65, generation_scale=1.0
            ),
        ):
            j_ana = prob.jacobian(u0).toarray()
            j_fd = np.zeros_like(j_ana)
            for col in range(dev.state_size):
                eps = 1.0e-6 * max(1.0, abs(float(u0[col])))
                up = u0.copy()
                um = u0.copy()
                up[col] += eps
                um[col] -= eps
                j_fd[:, col] = (prob.residual(up) - prob.residual(um)) / (2.0 * eps)

            row_scale = np.maximum(np.max(np.abs(j_ana), axis=1, keepdims=True), 1.0e-30)
            assert float(np.max(np.abs(j_ana - j_fd) / row_scale)) < 1.0e-7

        # Verify single-row net-stoichiometry constrained Jacobian is full rank
        # at a strictly positive chemical state via both row+column equilibration
        # and direct sparse LU round-trip solve.
        c_prob = AssembledConstrainedIodine1DProblem(
            device=dev, voltage_V=0.65, generation_scale=1.0
        )
        u_rank = u0.copy()
        u_rank[3 * n_c :] = np.maximum(u_rank[3 * n_c :], -5.0)
        j_c = c_prob.jacobian(u_rank).toarray()
        j_r = j_c / np.maximum(np.linalg.norm(j_c, axis=1, keepdims=True), 1.0e-30)
        j_rc = j_r / np.maximum(np.linalg.norm(j_r, axis=0, keepdims=True), 1.0e-30)
        assert np.linalg.matrix_rank(j_rc) == dev.state_size
        x_true = rng.standard_normal(dev.state_size)
        rhs = j_rc @ x_true
        sol = factorize(csc_matrix(j_rc)).solve(rhs)
        assert np.all(np.isfinite(sol))
        rel_err = float(np.linalg.norm(sol - x_true) / np.linalg.norm(x_true))
        assert rel_err < 1.0e-4


def test_m2_dark_0v_equilibrium_zero_reactions_and_zero_fluxes() -> None:
    # 1. Absorber-blocking finite_site_depletion with non-zero signed Q_net != 0 and REDR
    dev_abs = _compile_m2_absorber(
        D_vacancy_cm2_s=5.0e-9,
        initial_iodide_cm3=1.4e18,
        initial_vacancy_cm3=0.8e18,
        frenkel_redr_exponent=0.5,
        intervals=(5, 16, 5),
    )
    # 2. Full-stack permeable dilute_constant_lattice with realistic HTL/ETL
    # ion partition barriers (preventing unphysical >10^26 cm^-3 contact condensation)
    prepared = _realistic_prepared_stack()
    chem_perm = IodineChemistryDeclaration(
        layers=(
            IodineLayerSpec.from_cgs(
                "hbl",
                D_minus_cm2_s=1.0e-12,
                D_atom_cm2_s=1.0e-12,
                D_mol_cm2_s=1.0e-13,
                D_vacancy_cm2_s=1.0e-12,
                initial_iodide_cm3=0.0,
                initial_vacancy_cm3=0.0,
                partition_minus=1.0e-7,
                partition_vacancy=1.0e-7,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=6.5e-13,
                k_b_s_1=6.0e3,
            ),
            IodineLayerSpec.from_cgs(
                "absorber",
                D_minus_cm2_s=1.0e-8,
                D_atom_cm2_s=1.0e-8,
                D_mol_cm2_s=1.0e-9,
                D_vacancy_cm2_s=1.0e-9,
                initial_iodide_cm3=1.0e18,
                initial_vacancy_cm3=1.0e18,
                partition_minus=1.0,
                partition_vacancy=1.0,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=5.0e-11,
                k_b_s_1=3.0e5,
                k_f_s_1=1.0e-5,
                k_minus_f_cm3_s=1.2e-19,
                N_lat_cm3=1.2e22,
                k_g_cm3_s=1.0e-22,
            ),
            IodineLayerSpec.from_cgs(
                "ebl",
                D_minus_cm2_s=1.0e-12,
                D_atom_cm2_s=1.0e-12,
                D_mol_cm2_s=1.0e-13,
                D_vacancy_cm2_s=1.0e-12,
                initial_iodide_cm3=0.0,
                initial_vacancy_cm3=0.0,
                partition_minus=1.0e-7,
                partition_vacancy=1.0e-7,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=6.5e-13,
                k_b_s_1=6.0e-12,
            ),
        ),
        domain_mode="full_stack_permeable",
        vacancy_mode="mobile",
        initialize_equilibrium_split=True,
    )
    dev_perm = compile_iodine_device_1d(prepared, chem_perm, intervals_per_layer=(4, 14, 4))

    for dev in (dev_abs, dev_perm):
        eq = solve_iodine_steady_state(dev, voltage_V=0.0, generation_scale=0.0)
        assert eq.converged and eq.state is not None
        st = eq.state
        assert st.iodide_vacancy_density_m3 is not None
        assert st.net_stoichiometry_m2 is not None

        # Signed net stoichiometry conserved to < 1e-11
        stoich_scale = max(
            dev.reference_iodine_inventory_m2, dev.reference_vacancy_inventory_m2, 1.0
        )
        assert (
            abs(st.net_stoichiometry_m2 - dev.reference_net_stoichiometry_m2)
            / stoich_scale
            < 1.0e-11
        )

        # Zero net Frenkel & hole-oxidation reaction rates at EVERY chemical node
        idx = dev.chem_node_indices
        n_c = st.electronic_state.electron_density_m3[idx]
        p_c = st.electronic_state.hole_density_m3[idx]
        vac_ev = evaluate_vacancy_generation_channels(
            n_c,
            p_c,
            st.iodide_density_m3,
            st.iodine_atom_density_m3,
            st.iodide_vacancy_density_m3,
            dev.kinetics,
            derivatives=False,
        )
        assert (
            dev.kinetics.k_minus_f_m3_s is not None
            and dev.kinetics.k_minus_g_m3_s is not None
        )
        rf_scale = np.maximum(
            dev.kinetics.k_minus_f_m3_s
            * st.iodide_vacancy_density_m3
            * st.iodide_density_m3,
            1.0,
        )
        rg_scale = np.maximum(
            dev.kinetics.k_minus_g_m3_s
            * st.iodide_vacancy_density_m3
            * st.iodine_atom_density_m3,
            1.0,
        )
        assert float(np.max(np.abs(vac_ev.rates_m3_s[0]) / rf_scale)) < 1.0e-12
        assert float(np.max(np.abs(vac_ev.rates_m3_s[1]) / rg_scale)) < 1.0e-12

        # Zero particle fluxes to machine precision
        prob = AssembledIodine1DProblem(device=dev, voltage_V=0.0, generation_scale=0.0)
        fluxes = prob.species_fluxes_m2_s(st.u)
        assert Q * float(np.max(np.abs(fluxes[IODIDE_VACANCY]))) < 1.0e-12
        assert Q * float(np.max(np.abs(fluxes["iodide"]))) < 1.0e-12


def test_m2_closed_light_dark_cycle_reversibility_and_ac_dc_parity() -> None:
    # Fast enough Frenkel + REDR rates to observe clear vacancy generation in seconds
    dev = _compile_m2_absorber(
        D_vacancy_cm2_s=5.0e-9,
        k_f_s_1=2.0e-5,
        k_minus_f_cm3_s=2.4e-19,
        N_lat_cm3=1.2e22,
        k_g_cm3_s=1.0e-20,
        frenkel_redr_exponent=0.35,
        frenkel_redr_reference_cm3=1.0e14,
        intervals=(5, 16, 5),
    )

    # 1. Closed-domain light stress (0.85 V, 1 Sun) -> dark 0 V recovery cycle
    proto = IodineAgingProtocol(
        stages=(
            StressRecoveryStage(
                name="light_stress",
                duration_s=15.0,
                voltage_V=0.85,
                generation_scale=1.0,
                max_step_s=2.0,
            ),
            StressRecoveryStage(
                name="dark_recovery",
                duration_s=40.0,
                voltage_V=0.0,
                generation_scale=0.0,
                max_step_s=5.0,
            ),
        ),
        probe=IodineProbeSpec(mode="none"),
        bdf_options=BDFOptions(
            initial_step_s=1.0e-6,
            min_step_s=1.0e-14,
            max_step_s=5.0,
            relative_tolerance=1.0e-3,
            absolute_tolerance=1.0e11,
            max_steps=500,
        ),
    )
    aging = run_iodine_aging_protocol(dev, proto)
    assert aging.completed is True
    assert aging.max_relative_conservation_error < 1.0e-10
    assert len(aging.checkpoints) == 3

    st_0 = aging.checkpoints[0].state
    st_stress = aging.checkpoints[1].state
    st_rec = aging.checkpoints[2].state
    assert (
        st_0.total_vacancy_inventory_m2 is not None
        and st_stress.total_vacancy_inventory_m2 is not None
        and st_rec.total_vacancy_inventory_m2 is not None
    )
    mv_0 = st_0.total_vacancy_inventory_m2
    mv_stress = st_stress.total_vacancy_inventory_m2
    mv_rec = st_rec.total_vacancy_inventory_m2

    # Stress generates significant net Frenkel + hole-oxidized vacancies (> +5%)
    assert mv_stress > 1.05 * mv_0
    # Dark 0 V recovery reversibly relaxes vacancies back toward dark equilibrium
    assert abs(mv_rec - mv_0) < 0.05 * abs(mv_stress - mv_0)

    # Signed net stoichiometry conserved across every single BDF step
    q0 = dev.reference_net_stoichiometry_m2
    stoich_scale = max(dev.reference_iodine_inventory_m2, mv_0, 1.0)
    for acc in aging.step_ledger:
        assert acc.in_device_vacancy_m2 is not None
        assert abs((acc.in_device_iodine_m2 - acc.in_device_vacancy_m2) - q0) / stoich_scale < 1.0e-10
        assert abs(acc.step_net_stoichiometry_residual_m2) / stoich_scale < 1.0e-10

    # 2. AssembledACSystem 0 Hz single-constraint DC slope parity on M2 steady state
    v_op = 0.75
    g_op = 1.0
    ss = solve_iodine_steady_state(dev, voltage_V=v_op, generation_scale=g_op)
    assert ss.converged and ss.state is not None
    ac_op = assembled_iodine_small_signal(dev, ss.state, generation_scale=g_op)
    sys0 = ac_op.system(0.0, voltage_phasor_V=1.0, chem_mode="mobile")
    assert isinstance(sys0, AssembledACSystem)
    assert list(sys0.constraint_rows.keys()) == ["net_stoichiometry"]

    ac = solve_iodine_small_signal_1d(
        dev, ss.state, np.array([0.0, 1.0e-2, 1.0, 1.0e6]), generation_scale=g_op
    )
    assert ac.max_maxwell_spread_A_m2_V < 1.0e-7
    assert ac.max_backward_error < 1.0e-10

    dv = 2.0e-4
    ss_p = solve_iodine_steady_state(
        dev, voltage_V=v_op + dv, generation_scale=g_op, initial_u=ss.state.u
    )
    ss_m = solve_iodine_steady_state(
        dev, voltage_V=v_op - dv, generation_scale=g_op, initial_u=ss.state.u
    )
    assert ss_p.converged and ss_m.converged
    pol = dev.electronic_component.voltage_polarity
    dj_dv = pol * (ss_p.current_density_A_m2 - ss_m.current_density_A_m2) / (2.0 * dv)
    y0 = ac.admittance_S_m2[0]
    assert abs(y0.imag) < 1.0e-8
    assert abs(y0.real - dj_dv) / max(abs(dj_dv), 1.0) < 1.0e-3


def test_m2_open_outgassing_pulls_net_vacancy_accumulation_and_mppt() -> None:
    # Open I_2 outgassing with pure Frenkel equilibrium (no REDR, no R_g needed!):
    # escaping I_2 depletes I^- -> c_V * c_- < K_Fr -> R_f^net > 0 pulls net V_I^+ accumulation!
    dev_open = _compile_m2_absorber(
        D_vacancy_cm2_s=5.0e-9,
        k_f_s_1=1.0e-5,
        k_minus_f_cm3_s=1.2e-19,
        N_lat_cm3=1.2e22,
        k_g_cm3_s=0.0,
        frenkel_redr_exponent=0.0,
        right_escape_m_s=5.0e-2,
        intervals=(4, 12, 4),
    )

    dev_closed_ref = _compile_m2_absorber(
        D_vacancy_cm2_s=5.0e-9,
        k_f_s_1=1.0e-5,
        k_minus_f_cm3_s=1.2e-19,
        N_lat_cm3=1.2e22,
        k_g_cm3_s=0.0,
        frenkel_redr_exponent=0.0,
        right_escape_m_s=0.0,
        intervals=(4, 12, 4),
    )
    eq_init = solve_iodine_steady_state(dev_closed_ref, voltage_V=0.0, generation_scale=0.0)
    assert eq_init.converged and eq_init.state is not None
    u0 = eq_init.state.u
    st0 = dev_open.state(u0, voltage_V=0.0)
    assert st0.total_vacancy_inventory_m2 is not None
    q0 = st0.total_iodine_inventory_m2 - st0.total_vacancy_inventory_m2
    mv0 = st0.total_vacancy_inventory_m2
    stoich_scale = max(st0.total_iodine_inventory_m2, mv0, 1.0)

    bdf_opts = BDFOptions(
        initial_step_s=1.0e-6,
        min_step_s=1.0e-14,
        max_step_s=5.0,
        relative_tolerance=1.0e-3,
        absolute_tolerance=1.0e11,
        max_steps=400,
    )
    res_open, led_open = solve_iodine_bdf_transient(
        dev_open,
        u0,
        (0.0, 40.0),
        voltage_fn=lambda _t: 0.85,
        generation_fn=lambda _t: 1.0,
        options=bdf_opts,
    )
    assert res_open.completed and len(led_open) > 0
    cum_esc = 0.0
    for acc in led_open:
        cum_esc += acc.step_escaped_iodine_atoms_m2
        assert acc.in_device_vacancy_m2 is not None
        net_bal = (acc.in_device_iodine_m2 - acc.in_device_vacancy_m2) + cum_esc
        assert abs(net_bal - q0) / stoich_scale < 1.0e-10
        assert abs(acc.step_net_stoichiometry_residual_m2) / stoich_scale < 1.0e-10
    assert cum_esc > 0.0
    st_end = dev_open.state(res_open.accepted_coordinates[-1], voltage_V=0.85)
    assert st_end.total_vacancy_inventory_m2 is not None
    # Net stoichiometry inside the device drops by the exact escaped I_2 amount,
    # while Le Chatelier Frenkel dissociation drives net V_I^+ accumulation!
    assert st_end.total_vacancy_inventory_m2 > mv0
    assert (st_end.total_iodine_inventory_m2 - st_end.total_vacancy_inventory_m2) < q0 - 0.99 * cum_esc

    # Subsequent dark 0 V relaxation proves the outgassing leaves PERMANENT
    # vacancy accumulation M_V(rec) > M_V(0) and PERMANENT iodine depletion
    # M_I(rec) < M_I(0) with M_V(rec) - M_I(rec) == cum_esc_total - Q_0!
    res_rec, led_rec = solve_iodine_bdf_transient(
        dev_open,
        res_open.accepted_coordinates[-1],
        (40.0, 90.0),
        voltage_fn=lambda _t: 0.0,
        generation_fn=lambda _t: 0.0,
        options=bdf_opts,
    )
    assert res_rec.completed and len(led_rec) > 0
    for acc in led_rec:
        cum_esc += acc.step_escaped_iodine_atoms_m2
        assert acc.in_device_vacancy_m2 is not None
        net_bal = (acc.in_device_iodine_m2 - acc.in_device_vacancy_m2) + cum_esc
        assert abs(net_bal - q0) / stoich_scale < 1.0e-10
    st_rec = dev_open.state(res_rec.accepted_coordinates[-1], voltage_V=0.0)
    assert st_rec.total_vacancy_inventory_m2 is not None
    assert st_rec.total_vacancy_inventory_m2 > mv0
    assert st_rec.total_iodine_inventory_m2 < st0.total_iodine_inventory_m2

    # Also verify periodic MPPT protocol with external R_s(t) runs M2 cleanly!
    def _rs_law(ctx: IodineExternalCircuitContext) -> ExternalCircuitProtocol:
        return ExternalCircuitProtocol(
            series_resistance_ohm_m2=(2.0 + 15.0 * ctx.fractional_iodine_loss) * 1.0e-4
        )

    mppt_proto = IodineMPPTProtocol(
        cycle_duration_s=20.0,
        n_cycles=1,
        mppt_update_interval_s=10.0,
        coarse_grid_points=9,
        generation_scale=1.0,
        v_min_V=0.0,
        v_max_V=1.25,
        max_step_s=10.0,
        probe=IodineProbeSpec(
            mode="frozen_chemistry_jv",
            voltages_V=tuple(float(v) for v in np.linspace(0.0, 1.25, 9)),
            generation_scale=1.0,
        ),
        external_circuit_law=_rs_law,
        external_circuit_law_id="phase3_m2_rs_test",
        bdf_options=replace(default_aging_bdf_options(), wall_s=180.0),
    )
    mppt_res = run_iodine_mppt_protocol(dev_open, mppt_proto)
    assert mppt_res.completed is True
    assert mppt_res.scientific_qualification is False
    assert mppt_res.max_relative_conservation_error < 1.0e-10
    mv_mppt_0 = mppt_res.checkpoints[0].state.total_vacancy_inventory_m2
    mv_mppt_end = mppt_res.checkpoints[-1].state.total_vacancy_inventory_m2
    assert mv_mppt_0 is not None and mv_mppt_end is not None
    assert mv_mppt_end > mv_mppt_0


def test_m2_open_boundary_long_horizon_seed_polish() -> None:
    """Open-boundary M2 long-horizon steps (dt >> 1 s) must enter seed polish without stalling."""
    dev_open = _compile_m2_absorber(
        D_vacancy_cm2_s=2.0e-9,
        k_f_s_1=2.0e-10,
        k_minus_f_cm3_s=2.0e-10 * 1.0e22 / (1.0e18**2),
        N_lat_cm3=1.0e22,
        k_g_cm3_s=1.0e-26,
        right_escape_m_s=1.0e-5,
        intervals=(5, 16, 5),
    )
    dev_closed = _compile_m2_absorber(
        D_vacancy_cm2_s=2.0e-9,
        k_f_s_1=2.0e-10,
        k_minus_f_cm3_s=2.0e-10 * 1.0e22 / (1.0e18**2),
        N_lat_cm3=1.0e22,
        k_g_cm3_s=1.0e-26,
        right_escape_m_s=0.0,
        intervals=(5, 16, 5),
    )
    u0, _ = initialize_iodine_aging_state(dev_closed)
    st0 = dev_open.state(u0, voltage_V=0.0)
    bdf_opts = replace(
        default_aging_bdf_options(),
        max_step_s=5.0e4,
        max_steps=400,
        wall_s=90.0,
    )
    res, ledger = solve_iodine_bdf_transient(
        dev_open,
        u0,
        (0.0, 1.8e5),
        voltage_fn=lambda _t: 0.85,
        generation_fn=lambda _t: 1.0,
        options=bdf_opts,
    )
    assert res.completed, f"M2 open-boundary 50 h hold failed: {res.termination}"
    assert len(res.accepted_steps) < 250
    assert len(res.rejected_steps) < 20
    stoich_scale = max(
        dev_open.reference_iodine_inventory_m2,
        dev_open.reference_vacancy_inventory_m2,
        1.0,
    )
    q0 = float(st0.net_stoichiometry_m2 or 0.0)
    cum_esc = sum(a.step_escaped_iodine_atoms_m2 for a in ledger)
    st_end = dev_open.state(res.accepted_coordinates[-1], voltage_V=0.85)
    assert st_end.net_stoichiometry_m2 is not None
    assert abs((st_end.net_stoichiometry_m2 + cum_esc) - q0) / stoich_scale < 1.0e-10
    assert cum_esc > 0.0
