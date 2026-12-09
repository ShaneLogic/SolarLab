"""Phase 4 (M3) verification tests for local vacancy-to-electronic online coupling.

Verifies all Phase 4 acceptance gates:
1. Zero-coupling parity (0-bit identical to M2), fail-closed contract refusals,
   and strict composability (M3 Terms depend only on standard ``SystemLayout``
   field names with zero ``CompiledIodineDevice1D`` coupling).
2. Full ``(3N + 4M)`` assembled sparse Jacobian (bulk vacancy-SRH with softplus
   and linear closures, per-layer Matthiessen mobility scattering on both
   absorber and HTL/ETL, and heterointerface ``S_if(c_V|_if)``) and frozen
   ``3N`` electronic Jacobian match central finite differences (< 1e-7).
3. Dark 0 V equilibrium invariance (0-iteration PB convergence, zero fluxes and
   zero reaction rates) and ``AssembledACSystem`` frequency-domain consistency
   (Maxwell spread < 1e-7, backward error < 1e-10, 0 Hz mobile & frozen DC-slope
   parity, and high-frequency mobile -> frozen limit).
4. Physical degradation signatures on frozen-chemistry J-V curves: bulk SRH
   shortens ``tau_SRH`` -> drops ``V_oc``/``PCE``; HTL mobility scattering drops
   ``FF`` while pinning ``V_oc``; interface ``S_if(c_V|_if)`` drops ``V_oc``.
5. Full closed-loop M2+M3 transient aging (light-stress degradation -> dark
   recovery) and open-boundary periodic MPPT protocol with < 1e-10 conservation.
"""

from __future__ import annotations

import dataclasses
import inspect

import numpy as np
import pytest

from examples.research_1d.iodine_aging import prepare_bitton_tessler_stack
from solarlab.config.resolve_device import resolve_device
from solarlab.contracts import ContractError
from solarlab.contracts.units import ELEMENTARY_CHARGE_C as Q
from solarlab.device.compile_iodine_1d import (
    IodineBoundaryDeclaration,
    IodineChemistryDeclaration,
    IodineInterfaceVacancySRHSpec,
    IodineLayerSpec,
    bitton_tessler_2023_table_s1_chemistry,
    compile_iodine_device_1d,
)
from solarlab.device.inputs import DeviceInput
from solarlab.equations.assembly.iodine_1d import (
    AssembledConstrainedIodine1DProblem,
    AssembledIodine1DProblem,
    frozen_chemistry_electronic_system,
)
from solarlab.equations.assembly.iodine_vacancy_terms import (
    IODIDE_VACANCY,
    VacancyCoupledCarrierTransportTerm,
    VacancyCoupledInterfaceRecombinationTerm,
    VacancyCoupledSRHTerm,
)
from solarlab.equations.assembly.small_signal import (
    AssembledACSystem,
    assembled_iodine_small_signal,
)
from solarlab.equations.iodine_1d import CompiledIodineDevice1D
from solarlab.experiments.external_circuit import ExternalCircuitProtocol
from solarlab.experiments.iodine import (
    IodineExternalCircuitContext,
    IodineMPPTProtocol,
    IodineProbeSpec,
    default_aging_bdf_options,
    measure_frozen_chemistry_jv,
    run_iodine_mppt_protocol,
)
from solarlab.experiments.iodine_aging import (
    IodineAgingProtocol,
    StressRecoveryStage,
    run_iodine_aging_protocol,
)
from solarlab.physics.chemistry.iodine_kinetics import (
    evaluate_vacancy_generation_channels,
)
from solarlab.solvers.linear.iodine_impedance import solve_iodine_small_signal_1d
from solarlab.solvers.nonlinear._iodine_common import (
    solve_frozen_chemistry_electronic_1d,
)
from solarlab.solvers.nonlinear.iodine_1d import solve_iodine_steady_state
from solarlab.solvers.time.bdf import BDFOptions


def _realistic_prepared_stack():
    """Realistic p-i-n stack with finite absorber SRH and permeable transport layers."""
    base = prepare_bitton_tessler_stack()
    editing = base.to_input().editing_data()
    editing["settings"]["Phi"] = 1.6e21
    for lyr in editing["layers"]:
        if lyr["id"] == "absorber":
            lyr["parameters"]["tau_n"] = 1.0e-6
            lyr["parameters"]["tau_p"] = 1.0e-6
    return resolve_device(
        DeviceInput.model_validate(editing),
        base.defaults,
        base.resources,
        sources=base.sources,
    )


def _compile_m3_absorber(
    *,
    D_vacancy_cm2_s: float = 5.0e-9,
    k_f_s_1: float = 1.0e-5,
    k_minus_f_cm3_s: float = 1.2e-19,
    N_lat_cm3: float = 1.2e22,
    k_g_cm3_s: float = 1.0e-22,
    frenkel_redr_exponent: float = 0.35,
    frenkel_redr_reference_cm3: float = 1.0e14,
    sigma_n_cm2: float = 0.0,
    sigma_p_cm2: float = 0.0,
    srh_yield: float = 0.0,
    srh_threshold_cm3: float = 0.0,
    srh_scale_cm3: float | None = None,
    mobility_scatter_V_s_cm: float = 0.0,
    interface_specs: tuple[IodineInterfaceVacancySRHSpec, ...] = (),
    right_escape_m_s: float = 0.0,
    intervals: tuple[int, int, int] = (4, 12, 4),
) -> CompiledIodineDevice1D:
    prepared = _realistic_prepared_stack()
    chem = IodineChemistryDeclaration(
        layers=(
            IodineLayerSpec.from_cgs(
                "absorber",
                D_minus_cm2_s=1.0e-8,
                D_atom_cm2_s=1.0e-8,
                D_mol_cm2_s=1.0e-9,
                D_vacancy_cm2_s=D_vacancy_cm2_s,
                initial_iodide_cm3=1.0e18,
                initial_vacancy_cm3=1.0e18,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=5.0e-11,
                k_b_s_1=3.0e5,
                k_f_s_1=k_f_s_1,
                k_minus_f_cm3_s=k_minus_f_cm3_s,
                N_lat_cm3=N_lat_cm3,
                k_g_cm3_s=k_g_cm3_s,
                frenkel_redr_exponent=frenkel_redr_exponent,
                frenkel_redr_reference_cm3=frenkel_redr_reference_cm3,
                vacancy_srh_sigma_n_cm2=sigma_n_cm2,
                vacancy_srh_sigma_p_cm2=sigma_p_cm2,
                vacancy_srh_yield=srh_yield,
                vacancy_srh_threshold_cm3=srh_threshold_cm3,
                vacancy_srh_scale_cm3=srh_scale_cm3,
                vacancy_mobility_scatter_V_s_cm=mobility_scatter_V_s_cm,
            ),
        ),
        domain_mode="absorber_blocking",
        vacancy_mode="mobile",
        right_boundary=IodineBoundaryDeclaration(
            mol_escape_velocity_m_s=right_escape_m_s
        ),
        initialize_equilibrium_split=True,
        interface_vacancy_srh=interface_specs,
    )
    return compile_iodine_device_1d(prepared, chem, intervals_per_layer=intervals)


def _compile_m3_permeable(
    *,
    hbl_scatter_V_s_cm: float = 0.0,
    pvk_scatter_V_s_cm: float = 0.0,
    ebl_scatter_V_s_cm: float = 0.0,
    pvk_sigma_cm2: float = 0.0,
    pvk_yield: float = 0.0,
    interface_specs: tuple[IodineInterfaceVacancySRHSpec, ...] = (),
    hbl_init_vac_cm3: float = 1.0e16,
    ebl_init_vac_cm3: float = 1.0e16,
    hbl_partition: float = 1.0e-2,
    ebl_partition: float = 1.0e-2,
    intervals: tuple[int, int, int] = (4, 10, 4),
) -> CompiledIodineDevice1D:
    prepared = _realistic_prepared_stack()
    chem = IodineChemistryDeclaration(
        layers=(
            IodineLayerSpec.from_cgs(
                "hbl",
                D_minus_cm2_s=1.0e-11,
                D_atom_cm2_s=1.0e-11,
                D_mol_cm2_s=1.0e-12,
                D_vacancy_cm2_s=1.0e-11,
                initial_iodide_cm3=hbl_init_vac_cm3,
                initial_vacancy_cm3=hbl_init_vac_cm3,
                partition_minus=hbl_partition,
                partition_vacancy=hbl_partition,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=6.5e-13,
                k_b_s_1=6.0e3,
                vacancy_mobility_scatter_V_s_cm=hbl_scatter_V_s_cm,
            ),
            IodineLayerSpec.from_cgs(
                "absorber",
                D_minus_cm2_s=1.0e-8,
                D_atom_cm2_s=1.0e-8,
                D_mol_cm2_s=1.0e-9,
                D_vacancy_cm2_s=2.0e-9,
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
                vacancy_srh_sigma_n_cm2=pvk_sigma_cm2,
                vacancy_srh_sigma_p_cm2=pvk_sigma_cm2,
                vacancy_srh_yield=pvk_yield,
                vacancy_mobility_scatter_V_s_cm=pvk_scatter_V_s_cm,
            ),
            IodineLayerSpec.from_cgs(
                "ebl",
                D_minus_cm2_s=1.0e-11,
                D_atom_cm2_s=1.0e-11,
                D_mol_cm2_s=1.0e-12,
                D_vacancy_cm2_s=1.0e-11,
                initial_iodide_cm3=ebl_init_vac_cm3,
                initial_vacancy_cm3=ebl_init_vac_cm3,
                partition_minus=ebl_partition,
                partition_vacancy=ebl_partition,
                rate_mode="smoluchowski_capture_radius",
                k_a_cm3_s=6.5e-13,
                k_b_s_1=6.0e-12,
                vacancy_mobility_scatter_V_s_cm=ebl_scatter_V_s_cm,
            ),
        ),
        domain_mode="full_stack_permeable",
        vacancy_mode="mobile",
        initialize_equilibrium_split=True,
        interface_vacancy_srh=interface_specs,
    )
    return compile_iodine_device_1d(prepared, chem, intervals_per_layer=intervals)


def test_m3_zero_coupling_parity_contract_refusals_and_composability() -> None:
    # 1. Zero-coupling M3 device is bit-exact identical to pure M2 baseline
    dev_m2 = _compile_m3_absorber(intervals=(4, 10, 4))
    dev_m3_zero = _compile_m3_absorber(
        sigma_n_cm2=0.0,
        sigma_p_cm2=0.0,
        srh_yield=0.0,
        mobility_scatter_V_s_cm=0.0,
        interface_specs=(),
        intervals=(4, 10, 4),
    )
    assert not dev_m2.has_vacancy_coupling
    assert not dev_m3_zero.has_vacancy_coupling
    assert dev_m2.identity == dev_m3_zero.identity
    ss_a = solve_iodine_steady_state(dev_m2, voltage_V=0.70, generation_scale=1.0)
    ss_b = solve_iodine_steady_state(dev_m3_zero, voltage_V=0.70, generation_scale=1.0)
    assert ss_a.converged and ss_b.converged and ss_a.state and ss_b.state
    assert np.array_equal(ss_a.state.u, ss_b.state.u)

    # 2. Fail-closed contract refusals
    with pytest.raises(ContractError, match="vacancy_coupling_requires_mobile_vacancy_mode"):
        bitton_tessler_2023_table_s1_chemistry(
            domain_mode="absorber_blocking",
            vacancy_mode="static",
            perovskite_vacancy_srh_sigma_n_cm2=1.0e-15,
            perovskite_vacancy_srh_sigma_p_cm2=1.0e-15,
            perovskite_vacancy_srh_yield=1.0e-2,
        )

    with pytest.raises(ContractError, match="vacancy_coupling_requires_mobile_vacancy_mode"):
        bitton_tessler_2023_table_s1_chemistry(
            domain_mode="absorber_blocking",
            vacancy_mode="static",
            perovskite_vacancy_mobility_scatter_V_s_cm=1.0e-18,
        )

    with pytest.raises(ContractError, match="vacancy_coupling_requires_mobile_vacancy_mode"):
        bitton_tessler_2023_table_s1_chemistry(
            domain_mode="absorber_blocking",
            vacancy_mode="static",
            interface_vacancy_srh=(
                IodineInterfaceVacancySRHSpec.from_cgs(
                    "hbl", "absorber", k_S_n_cm4_s=1.0e-16, k_S_p_cm4_s=1.0e-16
                ),
            ),
        )

    with pytest.raises(ContractError, match="vacancy_srh_threshold_requires_positive_scale"):
        IodineLayerSpec.from_cgs(
            "absorber",
            D_minus_cm2_s=1.0e-8,
            D_atom_cm2_s=1.0e-8,
            D_mol_cm2_s=1.0e-9,
            vacancy_mode="mobile",
            vacancy_srh_sigma_n_cm2=1.0e-15,
            vacancy_srh_sigma_p_cm2=1.0e-15,
            vacancy_srh_yield=1.0e-2,
            vacancy_srh_threshold_cm3=1.0e18,
            vacancy_srh_scale_cm3=0.0,
        )

    prepared = _realistic_prepared_stack()
    bad_iface_chem = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        vacancy_mode="mobile",
        perovskite_D_vacancy_cm2_s=5.0e-9,
        interface_vacancy_srh=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl", "ebl", k_S_n_cm4_s=1.0e-16, k_S_p_cm4_s=1.0e-16
            ),
        ),
    )
    with pytest.raises(ContractError, match="unknown_or_nonadjacent_interface_vacancy_srh"):
        compile_iodine_device_1d(prepared, bad_iface_chem, intervals_per_layer=(3, 6, 3))

    # 3. Engineering constraint §3.5: M3 Terms must NOT couple to CompiledIodineDevice1D
    import solarlab.equations.assembly.iodine_vacancy_terms as vac_terms_mod

    assert "CompiledIodineDevice1D" not in vars(vac_terms_mod)
    for term_cls in (
        VacancyCoupledSRHTerm,
        VacancyCoupledCarrierTransportTerm,
        VacancyCoupledInterfaceRecombinationTerm,
    ):
        field_names = {f.name for f in dataclasses.fields(term_cls)}
        assert "device" not in field_names
        for f_obj in dataclasses.fields(term_cls):
            assert "CompiledIodineDevice1D" not in str(f_obj.type)
        assert "CompiledIodineDevice1D" not in inspect.getsource(term_cls.evaluate)


def test_m3_full_assembled_and_frozen_jacobians_match_central_fd() -> None:
    # 1. Absorber-blocking with ALL 3 M3 channels + softplus threshold + M2 REDR
    dev_abs = _compile_m3_absorber(
        sigma_n_cm2=2.0e-15,
        sigma_p_cm2=5.0e-15,
        srh_yield=1.0e-2,
        srh_threshold_cm3=0.8e18,
        srh_scale_cm3=0.2e18,
        mobility_scatter_V_s_cm=5.0e-19,
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                S_n_0_cm_s=10.0,
                S_p_0_cm_s=10.0,
                k_S_n_cm4_s=5.0e-16,
                k_S_p_cm4_s=8.0e-16,
                threshold_cm3=0.5e18,
                scale_cm3=0.2e18,
            ),
            IodineInterfaceVacancySRHSpec.from_cgs(
                "absorber",
                "ebl",
                S_n_0_cm_s=5.0,
                S_p_0_cm_s=5.0,
                k_S_n_cm4_s=4.0e-16,
                k_S_p_cm4_s=4.0e-16,
            ),
        ),
        intervals=(3, 6, 3),
    )
    assert dev_abs.has_vacancy_srh_coupling
    assert dev_abs.has_vacancy_mobility_coupling
    assert dev_abs.has_vacancy_interface_srh_coupling

    # 2. Full-stack permeable with HTL + absorber + ETL Matthiessen mobility scattering
    dev_perm = _compile_m3_permeable(
        hbl_scatter_V_s_cm=2.0e-16,
        pvk_scatter_V_s_cm=5.0e-19,
        ebl_scatter_V_s_cm=1.0e-16,
        pvk_sigma_cm2=3.0e-15,
        pvk_yield=5.0e-3,
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                S_n_0_cm_s=20.0,
                S_p_0_cm_s=20.0,
                k_S_n_cm4_s=1.0e-15,
                k_S_p_cm4_s=1.0e-15,
            ),
        ),
        intervals=(3, 6, 3),
    )

    rng = np.random.default_rng(20261210)
    for dev in (dev_abs, dev_perm):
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

        # Confirm cross-Jacobian blocks d(electron, hole) / d(iodide, iodide_vacancy) are non-zero!
        p_unc = AssembledIodine1DProblem(device=dev, voltage_V=0.65, generation_scale=1.0)
        j_full = p_unc.jacobian(u0).toarray()
        sl_v = dev.chem_slices[IODIDE_VACANCY]
        sl_m = dev.chem_slices["iodide"]
        assert float(np.max(np.abs(j_full[n_c : 3 * n_c, sl_v]))) > 0.0
        assert float(np.max(np.abs(j_full[n_c : 3 * n_c, sl_m]))) > 0.0

        # Also verify frozen-chemistry electronic 3N x 3N Jacobian matches central FD
        f_sys = frozen_chemistry_electronic_system(dev)
        u_e = u0[: 3 * n_c]
        u_c = u0[3 * n_c :]
        _, j_f_sp = f_sys.evaluate_electronic(
            u_e, u_c, voltage_V=0.65, generation_scale=1.0, derivatives=True
        )
        assert j_f_sp is not None
        j_f_ana = j_f_sp.toarray()
        j_f_fd = np.zeros_like(j_f_ana)
        for col in range(3 * n_c):
            eps = 1.0e-6 * max(1.0, abs(float(u_e[col])))
            ep = u_e.copy()
            em = u_e.copy()
            ep[col] += eps
            em[col] -= eps
            fp, _ = f_sys.evaluate_electronic(
                ep, u_c, voltage_V=0.65, generation_scale=1.0, derivatives=False
            )
            fm, _ = f_sys.evaluate_electronic(
                em, u_c, voltage_V=0.65, generation_scale=1.0, derivatives=False
            )
            j_f_fd[:, col] = (fp - fm) / (2.0 * eps)
        f_scale = np.maximum(np.max(np.abs(j_f_ana), axis=1, keepdims=True), 1.0e-30)
        assert float(np.max(np.abs(j_f_ana - j_f_fd) / f_scale)) < 1.0e-7


def test_m3_dark_0v_equilibrium_invariance_and_ac_dc_parity() -> None:
    dev_abs = _compile_m3_absorber(
        sigma_n_cm2=2.0e-15,
        sigma_p_cm2=4.0e-15,
        srh_yield=1.0e-2,
        srh_threshold_cm3=0.5e18,
        srh_scale_cm3=0.2e18,
        mobility_scatter_V_s_cm=5.0e-19,
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                S_n_0_cm_s=10.0,
                S_p_0_cm_s=10.0,
                k_S_n_cm4_s=5.0e-16,
                k_S_p_cm4_s=5.0e-16,
            ),
        ),
        intervals=(4, 12, 4),
    )
    # 2. Permeable M2+M3 dark 0 V equilibrium invariance (dilute_constant_lattice)
    dev_perm_m2 = _compile_m3_permeable(
        hbl_scatter_V_s_cm=1.0e-16,
        pvk_scatter_V_s_cm=5.0e-19,
        pvk_sigma_cm2=2.0e-15,
        pvk_yield=5.0e-3,
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                S_n_0_cm_s=10.0,
                S_p_0_cm_s=10.0,
                k_S_n_cm4_s=5.0e-16,
                k_S_p_cm4_s=5.0e-16,
            ),
        ),
        hbl_partition=1.0e-5,
        ebl_partition=1.0e-5,
        hbl_init_vac_cm3=0.0,
        ebl_init_vac_cm3=0.0,
        intervals=(4, 10, 4),
    )
    eq_pm2 = solve_iodine_steady_state(dev_perm_m2, voltage_V=0.0, generation_scale=0.0)
    assert eq_pm2.converged and eq_pm2.state is not None and eq_pm2.iterations == 0

    # 3. Permeable full-stack M1+M3 (HTL + absorber + ETL mobility scattering + SRH + interface)
    prepared = _realistic_prepared_stack()
    chem_perm_m3 = IodineChemistryDeclaration(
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
                vacancy_mobility_scatter_V_s_cm=1.0e-16,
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
                vacancy_srh_sigma_n_cm2=2.0e-15,
                vacancy_srh_sigma_p_cm2=2.0e-15,
                vacancy_srh_yield=5.0e-3,
                vacancy_mobility_scatter_V_s_cm=5.0e-19,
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
                vacancy_mobility_scatter_V_s_cm=1.0e-16,
            ),
        ),
        domain_mode="full_stack_permeable",
        vacancy_mode="mobile",
        initialize_equilibrium_split=True,
        interface_vacancy_srh=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                S_n_0_cm_s=10.0,
                S_p_0_cm_s=10.0,
                k_S_n_cm4_s=5.0e-16,
                k_S_p_cm4_s=5.0e-16,
            ),
        ),
    )
    dev_perm = compile_iodine_device_1d(prepared, chem_perm_m3, intervals_per_layer=(4, 10, 4))

    for dev, expected_constraints in (
        (dev_abs, ["net_stoichiometry"]),
        (dev_perm, ["iodine_total", IODIDE_VACANCY]),
    ):
        # 1. Dark 0 V equilibrium stays machine-precision exact with 0 Newton iterations
        eq = solve_iodine_steady_state(dev, voltage_V=0.0, generation_scale=0.0)
        assert eq.converged and eq.state is not None
        assert eq.iterations == 0
        st0 = eq.state
        assert st0.iodide_vacancy_density_m3 is not None
        if dev.has_dynamic_vacancy_generation:
            idx = dev.chem_node_indices
            vac_ev = evaluate_vacancy_generation_channels(
                st0.electronic_state.electron_density_m3[idx],
                st0.electronic_state.hole_density_m3[idx],
                st0.iodide_density_m3,
                st0.iodine_atom_density_m3,
                st0.iodide_vacancy_density_m3,
                dev.kinetics,
                derivatives=False,
            )
            assert dev.kinetics.k_minus_f_m3_s is not None
            rf_scale = np.maximum(
                dev.kinetics.k_minus_f_m3_s
                * st0.iodide_vacancy_density_m3
                * st0.iodide_density_m3,
                1.0,
            )
            assert float(np.max(np.abs(vac_ev.rates_m3_s[0]) / rf_scale)) < 1.0e-12
        prob0 = AssembledIodine1DProblem(device=dev, voltage_V=0.0, generation_scale=0.0)
        flx = prob0.species_fluxes_m2_s(st0.u)
        assert Q * float(np.max(np.abs(flx[IODIDE_VACANCY]))) < 1.0e-12
        assert Q * float(np.max(np.abs(flx["iodide"]))) < 1.0e-12

        # 2. AssembledACSystem mobile & frozen consistency at 1 Sun, V = 0.72 V
        v_op = 0.72
        g_op = 1.0
        ss = solve_iodine_steady_state(dev, voltage_V=v_op, generation_scale=g_op)
        assert ss.converged and ss.state is not None
        ac_op = assembled_iodine_small_signal(dev, ss.state, generation_scale=g_op)
        sys_m = ac_op.system(0.0, voltage_phasor_V=1.0, chem_mode="mobile")
        assert isinstance(sys_m, AssembledACSystem)
        assert list(sys_m.constraint_rows.keys()) == expected_constraints

        freqs = np.array([0.0, 1.0e-2, 1.0, 1.0e3, 1.0e8])
        ac_mob = solve_iodine_small_signal_1d(
            dev, ss.state, freqs, generation_scale=g_op, chem_mode="mobile"
        )
        ac_frz = solve_iodine_small_signal_1d(
            dev, ss.state, freqs, generation_scale=g_op, chem_mode="frozen"
        )
        for ac_res in (ac_mob, ac_frz):
            assert ac_res.max_backward_error < 1.0e-10
            assert ac_res.responses[0].maxwell_spread_A_m2_V < 1.0e-9
            for resp in ac_res.responses:
                rel_spread = resp.maxwell_spread_A_m2_V / max(
                    abs(resp.admittance_S_m2), 1.0
                )
                assert rel_spread < 1.0e-10

        # 0 Hz mobile admittance == full-M3 DC slope dJ/dV
        dv = 2.0e-4
        pol = dev.electronic_component.voltage_polarity
        ss_p = solve_iodine_steady_state(
            dev, voltage_V=v_op + dv, generation_scale=g_op, initial_u=ss.state.u
        )
        ss_m = solve_iodine_steady_state(
            dev, voltage_V=v_op - dv, generation_scale=g_op, initial_u=ss.state.u
        )
        assert ss_p.converged and ss_m.converged
        dj_dv_mob = pol * (ss_p.current_density_A_m2 - ss_m.current_density_A_m2) / (2.0 * dv)
        y0_mob = ac_mob.admittance_S_m2[0]
        assert abs(y0_mob.imag) < 1.0e-8
        assert abs(y0_mob.real - dj_dv_mob) / max(abs(dj_dv_mob), 1.0) < 1.0e-4

        # 0 Hz frozen admittance evaluated at the frozen-chemistry electronic root
        # matches the frozen-chemistry M3 J-V slope dJ_frozen/dV to < 1e-4!
        u_frz_op, _ = solve_frozen_chemistry_electronic_1d(
            dev, ss.state.u, voltage_V=v_op, generation_scale=g_op, prev_voltage_V=v_op
        )
        st_frz_op = dev.state(u_frz_op, voltage_V=v_op)
        ac_frz_root = solve_iodine_small_signal_1d(
            dev, st_frz_op, np.array([0.0]), generation_scale=g_op, chem_mode="frozen"
        )
        assert ac_frz_root.max_maxwell_spread_A_m2_V < 1.0e-7
        assert ac_frz_root.max_backward_error < 1.0e-10
        _, j_fp = solve_frozen_chemistry_electronic_1d(
            dev, u_frz_op, voltage_V=v_op + dv, generation_scale=g_op, prev_voltage_V=v_op
        )
        _, j_fm = solve_frozen_chemistry_electronic_1d(
            dev, u_frz_op, voltage_V=v_op - dv, generation_scale=g_op, prev_voltage_V=v_op
        )
        dj_dv_frz = pol * (j_fp - j_fm) / (2.0 * dv)
        y0_frz = ac_frz_root.admittance_S_m2[0]
        assert abs(y0_frz.imag) < 1.0e-8
        assert abs(y0_frz.real - dj_dv_frz) / max(abs(dj_dv_frz), 1.0) < 1.0e-4

        # High-frequency mobile admittance (f >> k_a c_- / 2pi) converges to frozen-chemistry admittance
        y_hf_mob = ac_mob.admittance_S_m2[-1]
        y_hf_frz = ac_frz.admittance_S_m2[-1]
        assert abs(y_hf_mob - y_hf_frz) / abs(y_hf_frz) < 1.0e-4


def test_m3_physical_degradation_channels_voc_ff_and_interface_selectivity() -> None:
    v_grid = tuple(float(v) for v in np.linspace(0.0, 1.25, 26))

    # 1. Bulk vacancy-SRH shortens tau_SRH -> drops V_oc & PCE
    dev_base = _compile_m3_absorber(intervals=(4, 12, 4))
    dev_srh = _compile_m3_absorber(
        sigma_n_cm2=1.0e-14,
        sigma_p_cm2=1.0e-14,
        srh_yield=5.0e-2,
        intervals=(4, 12, 4),
    )
    eq_base = solve_iodine_steady_state(dev_base, voltage_V=0.0, generation_scale=0.0)
    eq_srh = solve_iodine_steady_state(dev_srh, voltage_V=0.0, generation_scale=0.0)
    assert eq_base.state is not None and eq_srh.state is not None
    assert dev_srh.vacancy_coupling is not None
    assert eq_srh.state.iodide_vacancy_density_m3 is not None
    tau_n_eff, tau_p_eff = dev_srh.vacancy_coupling.effective_bulk_srh_lifetimes_s(
        eq_srh.state.iodide_vacancy_density_m3
    )
    assert float(np.max(tau_n_eff)) < 0.1 * 1.0e-6
    assert float(np.max(tau_p_eff)) < 0.1 * 1.0e-6

    jv_base = measure_frozen_chemistry_jv(
        dev_base, eq_base.state, voltages_V=v_grid, generation_scale=1.0
    )
    jv_srh = measure_frozen_chemistry_jv(
        dev_srh, eq_srh.state, voltages_V=v_grid, generation_scale=1.0
    )
    assert jv_srh.metrics.open_circuit_voltage_V < jv_base.metrics.open_circuit_voltage_V - 0.05
    assert jv_srh.metrics.efficiency < jv_base.metrics.efficiency

    # 2. Interface S_if(c_V|_if) drops V_oc & PCE selectively
    dev_if = _compile_m3_absorber(
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                k_S_n_cm4_s=5.0e-15,
                k_S_p_cm4_s=5.0e-15,
            ),
            IodineInterfaceVacancySRHSpec.from_cgs(
                "absorber",
                "ebl",
                k_S_n_cm4_s=5.0e-15,
                k_S_p_cm4_s=5.0e-15,
            ),
        ),
        intervals=(4, 12, 4),
    )
    eq_if = solve_iodine_steady_state(dev_if, voltage_V=0.0, generation_scale=0.0)
    assert eq_if.state is not None
    jv_if = measure_frozen_chemistry_jv(
        dev_if, eq_if.state, voltages_V=v_grid, generation_scale=1.0
    )
    assert jv_if.metrics.open_circuit_voltage_V < jv_base.metrics.open_circuit_voltage_V - 0.03
    assert jv_if.metrics.efficiency < jv_base.metrics.efficiency

    # 3. Permeable transport-layer Matthiessen mobility scattering drops FF while pinning V_oc!
    v_grid_perm = tuple(float(v) for v in np.linspace(0.0, 1.30, 27))
    dev_perm_base = _compile_m3_permeable(
        hbl_scatter_V_s_cm=0.0,
        ebl_scatter_V_s_cm=0.0,
        hbl_partition=1.0e-4,
        ebl_partition=1.0e-4,
        hbl_init_vac_cm3=0.0,
        ebl_init_vac_cm3=0.0,
        intervals=(4, 10, 4),
    )
    dev_perm_tl = _compile_m3_permeable(
        hbl_scatter_V_s_cm=1.0e-16,
        ebl_scatter_V_s_cm=1.0e-16,
        hbl_partition=1.0e-4,
        ebl_partition=1.0e-4,
        hbl_init_vac_cm3=0.0,
        ebl_init_vac_cm3=0.0,
        intervals=(4, 10, 4),
    )
    eq_pb = solve_iodine_steady_state(dev_perm_base, voltage_V=0.0, generation_scale=0.0)
    eq_pt = solve_iodine_steady_state(dev_perm_tl, voltage_V=0.0, generation_scale=0.0)
    assert eq_pb.state is not None and eq_pt.state is not None
    assert dev_perm_tl.vacancy_coupling is not None
    assert eq_pt.state.iodide_vacancy_density_m3 is not None
    lam_e, lam_h = dev_perm_tl.vacancy_coupling.mobility_retention_factors(
        eq_pt.state.iodide_density_m3, eq_pt.state.iodide_vacancy_density_m3
    )
    assert float(np.min(lam_e[:4])) < 0.2
    assert float(np.min(lam_h[-4:])) < 0.2
    jv_pb = measure_frozen_chemistry_jv(
        dev_perm_base, eq_pb.state, voltages_V=v_grid_perm, generation_scale=1.0
    )
    jv_pt = measure_frozen_chemistry_jv(
        dev_perm_tl, eq_pt.state, voltages_V=v_grid_perm, generation_scale=1.0
    )
    # Transport-layer mobility loss drops FF sharply while V_oc stays tightly pinned
    assert jv_pt.metrics.fill_factor < jv_pb.metrics.fill_factor - 0.10
    assert abs(jv_pt.metrics.open_circuit_voltage_V - jv_pb.metrics.open_circuit_voltage_V) < 0.01


def test_m3_dynamic_aging_degradation_recovery_and_mppt_closed_loop() -> None:
    v_probe = tuple(float(v) for v in np.linspace(0.0, 1.25, 11))
    # 1. Closed-domain M2+M3 light-stress -> dark-recovery with online V_oc/PCE response
    dev_cyc = _compile_m3_absorber(
        D_vacancy_cm2_s=5.0e-9,
        k_f_s_1=2.0e-5,
        k_minus_f_cm3_s=2.4e-19,
        N_lat_cm3=1.2e22,
        k_g_cm3_s=2.0e-20,
        frenkel_redr_exponent=0.4,
        frenkel_redr_reference_cm3=1.0e14,
        sigma_n_cm2=5.0e-15,
        sigma_p_cm2=5.0e-15,
        srh_yield=1.0e-1,
        srh_threshold_cm3=1.02e18,
        srh_scale_cm3=0.05e18,
        mobility_scatter_V_s_cm=1.0e-18,
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "hbl",
                "absorber",
                k_S_n_cm4_s=1.0e-15,
                k_S_p_cm4_s=1.0e-15,
                threshold_cm3=1.02e18,
                scale_cm3=0.05e18,
            ),
        ),
        intervals=(4, 12, 4),
    )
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
        probe=IodineProbeSpec(
            mode="frozen_chemistry_jv",
            voltages_V=v_probe,
            generation_scale=1.0,
        ),
        bdf_options=BDFOptions(
            initial_step_s=1.0e-6,
            min_step_s=1.0e-14,
            max_step_s=5.0,
            relative_tolerance=1.0e-3,
            absolute_tolerance=1.0e11,
            max_steps=500,
            wall_s=180.0,
        ),
    )
    aging = run_iodine_aging_protocol(dev_cyc, proto)
    assert aging.completed is True
    assert aging.max_relative_conservation_error < 1.0e-10
    assert len(aging.checkpoints) == 3

    cp0, cp_stress, cp_rec = aging.checkpoints
    assert (
        cp0.frozen_jv is not None
        and cp_stress.frozen_jv is not None
        and cp_rec.frozen_jv is not None
    )
    assert (
        cp0.state.total_vacancy_inventory_m2 is not None
        and cp_stress.state.total_vacancy_inventory_m2 is not None
        and cp_rec.state.total_vacancy_inventory_m2 is not None
    )
    # Light stress generates V_I^+ -> online M3 coupling degrades V_oc -> dark relaxes back!
    mv0 = cp0.state.total_vacancy_inventory_m2
    mv_s = cp_stress.state.total_vacancy_inventory_m2
    mv_r = cp_rec.state.total_vacancy_inventory_m2
    voc0 = cp0.frozen_jv.metrics.open_circuit_voltage_V
    voc_s = cp_stress.frozen_jv.metrics.open_circuit_voltage_V
    voc_r = cp_rec.frozen_jv.metrics.open_circuit_voltage_V
    assert mv_s > 1.02 * mv0
    assert voc_s < voc0 - 0.05
    assert abs(mv_r - mv0) < 0.05 * abs(mv_s - mv0)
    assert abs(voc_r - voc0) < 0.05 * abs(voc_s - voc0)

    # 2. Open-boundary M2+M3 stack runs periodic MPPT protocol with zero mppt.py changes
    dev_open = _compile_m3_absorber(
        D_vacancy_cm2_s=5.0e-9,
        k_f_s_1=1.0e-5,
        k_minus_f_cm3_s=1.2e-19,
        N_lat_cm3=1.2e22,
        k_g_cm3_s=0.0,
        frenkel_redr_exponent=0.0,
        sigma_n_cm2=2.0e-15,
        sigma_p_cm2=2.0e-15,
        srh_yield=1.0e-2,
        mobility_scatter_V_s_cm=5.0e-19,
        interface_specs=(
            IodineInterfaceVacancySRHSpec.from_cgs(
                "absorber",
                "ebl",
                k_S_n_cm4_s=5.0e-16,
                k_S_p_cm4_s=5.0e-16,
            ),
        ),
        right_escape_m_s=5.0e-2,
        intervals=(4, 12, 4),
    )

    def _rs_law(ctx: IodineExternalCircuitContext) -> ExternalCircuitProtocol:
        return ExternalCircuitProtocol(
            series_resistance_ohm_m2=(2.0 + 10.0 * ctx.fractional_iodine_loss) * 1.0e-4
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
        external_circuit_law_id="phase4_m3_rs_test",
        bdf_options=dataclasses.replace(default_aging_bdf_options(), wall_s=180.0),
    )
    mppt_res = run_iodine_mppt_protocol(dev_open, mppt_proto)
    assert mppt_res.completed is True
    assert mppt_res.scientific_qualification is False
    assert mppt_res.max_relative_conservation_error < 1.0e-10
    assert len(mppt_res.checkpoints) == 2
    assert mppt_res.checkpoints[-1].frozen_jv is not None
