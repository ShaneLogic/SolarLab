"""Phase 1 (M0.5 + M4b) tests for relocated iodine BDF solver and periodic MPPT protocol."""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest

from examples.research_1d.iodine_aging import prepare_bitton_tessler_stack
from solarlab.config.resolve_device import resolve_device
from solarlab.contracts import ContractError
from solarlab.device.compile_iodine_1d import (
    bitton_tessler_2023_table_s1_chemistry,
    compile_iodine_device_1d,
)
from solarlab.device.inputs import DeviceInput
from solarlab.experiments.external_circuit import ExternalCircuitProtocol
from solarlab.experiments.iodine import (
    IODINE_MPPT_SCHEMA,
    IodineAgingError,
    IodineExternalCircuitContext,
    IodineMPPTProtocol,
    default_aging_bdf_options,
    find_frozen_chemistry_mpp,
    initialize_iodine_aging_state,
    run_iodine_mppt_protocol,
)
from solarlab.experiments.iodine_aging import (
    IodineProbeSpec,
    measure_frozen_chemistry_jv,
)
from solarlab.solvers.nonlinear import iodine_1d as nonlinear_iodine
from solarlab.solvers.time import iodine_bdf as time_iodine_bdf


def _make_open_absorber_device(
    *,
    right_escape_m_s: float = 2.0e-2,
    intervals: tuple[int, int, int] = (5, 16, 5),
):
    """Realistic ~20% PCE 1-Sun open-boundary perovskite stack (V_mpp ~ 0.89 V < |V_bi|)."""
    base = prepare_bitton_tessler_stack()
    editing = base.to_input().editing_data()
    editing["settings"]["Phi"] = 1.6e21
    for lyr in editing["layers"]:
        if lyr["id"] == "absorber":
            lyr["parameters"]["tau_n"] = 1.0e-7
            lyr["parameters"]["tau_p"] = 1.0e-7
    prepared = resolve_device(
        DeviceInput.model_validate(editing),
        base.defaults,
        base.resources,
        sources=base.sources,
    )
    chem = bitton_tessler_2023_table_s1_chemistry(
        domain_mode="absorber_blocking",
        rate_mode="smoluchowski_capture_radius",
        perovskite_ka_cm3_s=5.0e-11,
        right_escape_m_s=right_escape_m_s,
    )
    return compile_iodine_device_1d(prepared, chem, intervals_per_layer=intervals)


def test_bdf_solver_canonical_location_and_compatible_reexports() -> None:
    """M0.5: BDF driver lives in solvers.time.iodine_bdf with thin compatibility re-exports."""
    exported = (
        "IodineStepAccounting",
        "iodine_bdf_newton_settings",
        "iodine_bdf_seed",
        "iodine_step_accounting",
        "solve_iodine_bdf_transient",
    )
    for name in exported:
        canonical = getattr(time_iodine_bdf, name)
        compat = getattr(nonlinear_iodine, name)
        assert canonical is compat
        assert canonical.__module__ == "solarlab.solvers.time.iodine_bdf"


def test_mppt_protocol_validation_refuses_invalid_inputs() -> None:
    with pytest.raises(ContractError):
        IodineMPPTProtocol(cycle_duration_s=0.0)
    with pytest.raises(ContractError):
        IodineMPPTProtocol(cycle_duration_s=10.0, n_cycles=0)
    with pytest.raises(ContractError):
        IodineMPPTProtocol(cycle_duration_s=10.0, v_min_V=1.0, v_max_V=0.5)
    with pytest.raises(ContractError):
        IodineMPPTProtocol(cycle_duration_s=10.0, coarse_grid_points=4)
    with pytest.raises(ContractError):
        IodineMPPTProtocol(
            cycle_duration_s=10.0,
            external_circuit=ExternalCircuitProtocol(series_resistance_ohm_m2=1.0e-4),
            external_circuit_law=lambda _ctx: ExternalCircuitProtocol(),
        )
    with pytest.raises(ContractError):
        IodineMPPTProtocol(
            cycle_duration_s=10.0,
            generation_law="not_callable",  # type: ignore[arg-type]
        )


def test_frozen_chemistry_mpp_matches_jv_peak_and_external_series_resistance() -> None:
    device = _make_open_absorber_device()
    u0, state0 = initialize_iodine_aging_state(device)
    chem_before = u0[3 * device.node_count :].copy()

    v_grid = np.linspace(0.0, 1.32, 34)
    jv = measure_frozen_chemistry_jv(device, state0, v_grid, generation_scale=1.0)
    assert jv.metrics.maximum_power_W_m2 is not None

    # Zero parasitic resistance MPP agrees closely with frozen-chemistry J-V peak
    v_j0, v_t0, j_d0, j_t0, p0, eff0 = find_frozen_chemistry_mpp(
        device,
        u0,
        generation_scale=1.0,
        v_min_V=0.0,
        v_max_V=1.32,
        voltage_tolerance_V=1.0e-3,
    )
    assert np.array_equal(u0[3 * device.node_count :], chem_before)
    assert math.isclose(v_j0, v_t0, abs_tol=1.0e-12)
    assert math.isclose(j_d0, j_t0, abs_tol=1.0e-12)
    assert p0 > 0.0 and eff0 > 0.0
    assert abs(p0 - jv.metrics.maximum_power_W_m2) / jv.metrics.maximum_power_W_m2 < 5.0e-3

    # Warm-started search reproduces the same optimum within tolerance
    v_j_warm, _, _, _, p_warm, _ = find_frozen_chemistry_mpp(
        device,
        u0,
        generation_scale=1.0,
        v_min_V=0.0,
        v_max_V=1.32,
        voltage_tolerance_V=1.0e-3,
        hint_junction_voltage_V=v_j0 + 0.015,
    )
    assert abs(v_j_warm - v_j0) <= 2.5e-3
    assert abs(p_warm - p0) / p0 < 1.0e-3

    # Positive series resistance lowers external power and shifts V_junc > V_term
    rs = 5.0e-4  # 5 Ohm*cm^2
    circuit = ExternalCircuitProtocol(series_resistance_ohm_m2=rs)
    v_jr, v_tr, j_dr, j_tr, pr, _ = find_frozen_chemistry_mpp(
        device,
        u0,
        generation_scale=1.0,
        v_min_V=0.0,
        v_max_V=1.32,
        voltage_tolerance_V=1.0e-3,
        external_circuit=circuit,
    )
    assert math.isclose(v_jr, v_tr + j_tr * rs, abs_tol=1.0e-12)
    assert math.isclose(j_dr, j_tr, abs_tol=1.0e-12)
    assert v_jr > v_tr
    assert pr < p0

    # Dark operating point returns dark_voltage_V and zero efficiency
    v_dark, _, _, _, _, eff_dark = find_frozen_chemistry_mpp(
        device, u0, generation_scale=0.0, dark_voltage_V=0.0
    )
    assert v_dark == 0.0
    assert eff_dark == 0.0


def test_periodic_mppt_with_evolving_series_resistance_and_both_probes() -> None:
    device = _make_open_absorber_device()
    rs0 = 2.0e-4  # 2 Ohm*cm^2

    def rs_law(ctx: IodineExternalCircuitContext) -> ExternalCircuitProtocol:
        # Phenomenological contact resistance rise driven by fractional iodine loss
        rs_val = rs0 + 5.0e-2 * ctx.fractional_iodine_loss
        return ExternalCircuitProtocol(series_resistance_ohm_m2=rs_val)

    protocol = IodineMPPTProtocol(
        cycle_duration_s=20.0,
        n_cycles=2,
        mppt_update_interval_s=20.0,
        coarse_grid_points=9,
        generation_scale=1.0,
        v_min_V=0.0,
        v_max_V=1.32,
        max_step_s=10.0,
        probe=IodineProbeSpec(
            mode="both",
            voltages_V=tuple(float(v) for v in np.linspace(0.0, 1.32, 13)),
            scan_rate_V_s=4.0,
            generation_scale=1.0,
        ),
        external_circuit_law=rs_law,
        external_circuit_law_id="linear_loss_rs_v1",
        bdf_options=replace(default_aging_bdf_options(), wall_s=180.0),
    )
    assert IODINE_MPPT_SCHEMA == "solarlab.iodine_mppt.v1"
    assert protocol.total_duration_s == 40.0

    result = run_iodine_mppt_protocol(device, protocol)
    assert result.completed is True
    assert result.scientific_qualification is False
    assert len(result.checkpoints) == 3  # t = 0, 20, 40 s
    assert len(result.mppt_points) == 3  # t = 0, 20, 40 s
    assert result.max_relative_conservation_error <= 1.0e-9

    # Check junction/terminal series-resistance identity and monotonic R_s growth
    rs_trace = [pt.series_resistance_ohm_m2 for pt in result.mppt_points]
    assert rs_trace[-1] > rs_trace[0]
    for pt in result.mppt_points:
        assert math.isclose(
            pt.junction_voltage_V,
            pt.terminal_voltage_V + pt.terminal_current_A_m2 * pt.series_resistance_ohm_m2,
            abs_tol=1.0e-12,
        )
        assert pt.power_W_m2 > 0.0

    # Check periodic J-V probes and external-circuit wrapping at every cycle boundary
    for ckpt in result.checkpoints:
        assert ckpt.frozen_jv is not None
        assert ckpt.dynamic_jv is not None
        assert ckpt.external_frozen_jv is not None
        assert ckpt.external_dynamic_jv is not None
        p_int = ckpt.frozen_jv.metrics.maximum_power_W_m2
        p_ext = ckpt.external_frozen_jv.branch.metrics.maximum_power_W_m2
        assert p_int is not None and p_ext is not None
        assert p_ext < p_int

    # Initial MPPT power aligns closely with initial external frozen J-V peak power
    p_ext0 = result.checkpoints[0].external_frozen_jv.branch.metrics.maximum_power_W_m2
    assert p_ext0 is not None
    assert abs(result.mppt_points[0].power_W_m2 - p_ext0) / p_ext0 < 2.0e-2

    # Open boundary caused strictly positive cumulative iodine escape
    assert result.checkpoints[-1].cumulative_escaped_iodine_atoms_m2 > 0.0
    assert result.checkpoints[-1].in_device_iodine_m2 < result.reference_iodine_inventory_m2


def test_mppt_tracking_interval_refinement_and_probe_propagation() -> None:
    device = _make_open_absorber_device()
    no_probe = IodineProbeSpec(mode="none")

    runs = {}
    bdf_generous = replace(default_aging_bdf_options(), wall_s=180.0)
    for dt_track in (12.0, 6.0, 3.0):
        runs[dt_track] = run_iodine_mppt_protocol(
            device,
            IodineMPPTProtocol(
                cycle_duration_s=24.0,
                n_cycles=1,
                mppt_update_interval_s=dt_track,
                coarse_grid_points=9,
                v_min_V=0.0,
                v_max_V=1.32,
                max_step_s=8.0,
                probe=no_probe,
                bdf_options=bdf_generous,
            ),
        )
        assert runs[dt_track].completed is True
        assert runs[dt_track].max_relative_conservation_error <= 1.0e-9

    assert len(runs[12.0].mppt_points) == 3
    assert len(runs[6.0].mppt_points) == 5
    assert len(runs[3.0].mppt_points) == 9

    # 3-level dt_track refinement converges monotonically in power, voltage, and escape
    p_12 = runs[12.0].mppt_points[-1].power_W_m2
    p_6 = runs[6.0].mppt_points[-1].power_W_m2
    p_3 = runs[3.0].mppt_points[-1].power_W_m2
    assert abs(p_6 - p_3) < 0.5 * abs(p_12 - p_6)
    assert abs(p_6 - p_3) / max(p_3, 1.0) < 1.0e-2

    v_12 = runs[12.0].mppt_points[-1].junction_voltage_V
    v_6 = runs[6.0].mppt_points[-1].junction_voltage_V
    v_3 = runs[3.0].mppt_points[-1].junction_voltage_V
    assert abs(v_6 - v_3) < 0.5 * abs(v_12 - v_6)
    assert abs(v_6 - v_3) < 5.0e-3

    esc_12 = runs[12.0].checkpoints[-1].cumulative_escaped_iodine_atoms_m2
    esc_6 = runs[6.0].checkpoints[-1].cumulative_escaped_iodine_atoms_m2
    esc_3 = runs[3.0].checkpoints[-1].cumulative_escaped_iodine_atoms_m2
    assert abs(esc_6 - esc_3) < abs(esc_12 - esc_6)

    # Propagating dynamic J-V scan state preserves elemental iodine conservation
    prop_res = run_iodine_mppt_protocol(
        device,
        IodineMPPTProtocol(
            cycle_duration_s=15.0,
            n_cycles=1,
            mppt_update_interval_s=15.0,
            coarse_grid_points=9,
            v_min_V=0.0,
            v_max_V=1.32,
            max_step_s=10.0,
            probe=IodineProbeSpec(
                mode="dynamic_jv_scan",
                voltages_V=tuple(float(v) for v in np.linspace(0.0, 1.25, 7)),
                scan_rate_V_s=4.0,
            ),
            propagate_probe_state=True,
            bdf_options=bdf_generous,
        ),
    )
    assert prop_res.completed is True
    assert prop_res.max_relative_conservation_error <= 1.0e-9


def test_mppt_multihour_local_time_stepping_avoids_ulp_underflow() -> None:
    """Multi-segment MPPT past t > 1e4 s must not hit float64 ULP step_underflow."""
    device = _make_open_absorber_device(right_escape_m_s=1.0e-5)
    protocol = IodineMPPTProtocol(
        cycle_duration_s=20000.0,
        n_cycles=2,
        mppt_update_interval_s=10000.0,
        v_min_V=0.0,
        v_max_V=1.32,
        max_step_s=1.0e4,
        probe=IodineProbeSpec(mode="none"),
        bdf_options=replace(default_aging_bdf_options(), wall_s=180.0),
    )
    res = run_iodine_mppt_protocol(device, protocol)
    assert res.completed is True
    assert len(res.checkpoints) == 3
    assert res.checkpoints[-1].time_s == pytest.approx(40000.0)
    assert len(res.mppt_points) == 5
    # Step ledger timestamps must be strictly shifted back to global aging time
    assert res.step_ledger[0].start_s == pytest.approx(0.0)
    assert res.step_ledger[-1].end_s == pytest.approx(40000.0)
    assert res.max_relative_conservation_error <= 1.0e-5


def test_mppt_state_coupled_generation_law_parity_and_bleaching() -> None:
    """State-coupled generation_law composes cleanly across MPPT, probes, and digests."""
    device = _make_open_absorber_device()
    v_grid = tuple(float(v) for v in np.linspace(0.0, 1.32, 13))
    bdf_opts = replace(default_aging_bdf_options(), wall_s=180.0)
    probe = IodineProbeSpec(mode="frozen_chemistry_jv", voltages_V=v_grid, generation_scale=1.0)
    rs = ExternalCircuitProtocol(series_resistance_ohm_m2=2.0e-4)

    # 1. Protocol digest differentiates generation_law while unity law matches baseline
    proto_base = IodineMPPTProtocol(
        cycle_duration_s=15.0,
        n_cycles=2,
        mppt_update_interval_s=15.0,
        coarse_grid_points=9,
        v_min_V=0.0,
        v_max_V=1.32,
        max_step_s=10.0,
        probe=probe,
        external_circuit=rs,
        bdf_options=bdf_opts,
    )
    proto_unity = replace(
        proto_base,
        generation_law=lambda _ctx: 1.0,
        generation_law_id="unity_retention_v1",
    )
    assert proto_unity.sha256 != proto_base.sha256

    res_base = run_iodine_mppt_protocol(device, proto_base)
    res_unity = run_iodine_mppt_protocol(device, proto_unity)
    assert res_base.completed and res_unity.completed
    assert res_unity.mppt_points[-1].power_W_m2 == pytest.approx(
        res_base.mppt_points[-1].power_W_m2, rel=1.0e-12
    )
    assert res_unity.checkpoints[-1].generation_scale == pytest.approx(1.0)

    # 2. State-coupled iodine-loss bleaching law lowers G_eff, J_sc, and PCE consistently
    def bleaching_law(ctx: IodineExternalCircuitContext) -> float:
        return max(0.2, 1.0 - 25.0 * max(ctx.fractional_iodine_loss, 0.0))

    proto_bleach = replace(
        proto_base,
        generation_law=bleaching_law,
        generation_law_id="linear_bleaching_v1",
    )
    res_bleach = run_iodine_mppt_protocol(device, proto_bleach)
    assert res_bleach.completed is True
    assert res_bleach.scientific_qualification is False
    assert res_bleach.max_relative_conservation_error <= 1.0e-9

    # At t = 0 (zero loss), bleaching law agrees with baseline
    assert res_bleach.mppt_points[0].generation_scale == pytest.approx(1.0)
    assert res_bleach.checkpoints[0].generation_scale == pytest.approx(1.0)
    # By cycle 2, positive iodine escape lowers G_eff and checkpoint J_sc & PCE
    g_end = res_bleach.checkpoints[-1].generation_scale
    assert 0.2 <= g_end < 1.0
    assert res_bleach.mppt_points[-1].generation_scale == pytest.approx(g_end)
    jsc_base = res_base.checkpoints[-1].external_frozen_jv.branch.metrics.short_circuit_current_A_m2
    jsc_bleach = res_bleach.checkpoints[-1].external_frozen_jv.branch.metrics.short_circuit_current_A_m2
    assert jsc_base is not None and jsc_bleach is not None
    assert jsc_bleach < jsc_base
    assert res_bleach.mppt_points[-1].power_W_m2 < res_base.mppt_points[-1].power_W_m2

    # 3. Multiplicative composition with generation_fn (dark interval stays strictly dark)
    proto_dark = replace(
        proto_bleach,
        n_cycles=1,
        generation_fn=lambda _t: 0.0,
        probe=IodineProbeSpec(mode="none"),
    )
    res_dark = run_iodine_mppt_protocol(device, proto_dark)
    assert all(pt.generation_scale == 0.0 for pt in res_dark.mppt_points)
    assert all(pt.efficiency == 0.0 for pt in res_dark.mppt_points)

    # 4. Invalid generation_law return values fail loudly
    proto_bad = replace(
        proto_base,
        n_cycles=1,
        generation_law=lambda _ctx: -0.1,
        probe=IodineProbeSpec(mode="none"),
    )
    with pytest.raises(IodineAgingError):
        run_iodine_mppt_protocol(device, proto_bad)


