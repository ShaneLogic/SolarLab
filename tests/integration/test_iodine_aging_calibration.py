"""Synthetic tests for the benchmark interface and time-resolved objective."""

from __future__ import annotations

from dataclasses import replace
import math
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest

from examples.research_1d.iodine_aging import prepare_bitton_tessler_stack
from scripts.benchmarks.iodine_aging_calibration import (
    AgingScales,
    joint_aging_residuals,
)
from scripts.benchmarks.iodine_experimental_aging_repro import (
    _htl_interface_specs,
    _probe_metrics,
    compile_recipe_device,
    serialize_aging_result,
)
from solarlab.contracts import ContractError
from solarlab.device.compile_iodine_1d import IodineInterfaceVacancySRHSpec
from solarlab.experiments.external_circuit import ExternalCircuitProtocol
from solarlab.experiments.iodine import (
    IodineMPPTCheckpoint,
    IodineMPPTPoint,
    IodineMPPTProtocol,
    IodineMPPTResult,
    IodineProbeSpec,
)


def test_old_interface_defaults_and_explicit_zero_are_identical() -> None:
    params = dict(
        htl_absorber_interface_S0_cm_s=10.0,
        bulk_threshold_cm3=1e14,
        bulk_scale_cm3=1e13,
    )
    expected = IodineInterfaceVacancySRHSpec.from_cgs(
        "htl",
        "absorber",
        S_n_0_cm_s=10.0,
        S_p_0_cm_s=10.0,
        threshold_cm3=1e14,
        scale_cm3=1e13,
    )
    assert _htl_interface_specs({}) == ()
    assert _htl_interface_specs(params) == (expected,)
    params.update(k_S_n_cm4_s=0.0, k_S_p_cm4_s=0.0)
    assert _htl_interface_specs(params) == (expected,)


def test_zero_base_rate_can_have_independent_nonzero_slopes() -> None:
    (spec,) = _htl_interface_specs(
        dict(
            bulk_threshold_cm3=0.0,
            bulk_scale_cm3=0.0,
            k_S_n_cm4_s=2e-16,
            k_S_p_cm4_s=3e-16,
        )
    )
    assert spec.S_n_0_m_s == spec.S_p_0_m_s == 0.0
    assert spec.k_S_n_m4_s == pytest.approx(2e-24, abs=0)
    assert spec.k_S_p_m4_s == pytest.approx(3e-24, abs=0)


@pytest.mark.parametrize(
    "key", ["htl_absorber_interface_S0_cm_s", "k_S_n_cm4_s", "k_S_p_cm4_s"]
)
@pytest.mark.parametrize("invalid", [-1.0, math.nan, math.inf])
def test_reject_invalid_interface_inputs(key: str, invalid: float) -> None:
    with pytest.raises(ContractError):
        _htl_interface_specs(
            dict(bulk_threshold_cm3=0.0, bulk_scale_cm3=0.0) | {key: invalid}
        )


def test_recipe_passes_slopes_to_the_compiled_interface_without_bulk_srh() -> None:
    stack = prepare_bitton_tessler_stack().to_input().editing_data()
    stack["layers"][0]["id"] = "htl"
    recipe = dict(
        initial_device_electronic_stack=stack,
        term1_mobile_ion_transport_cgs=dict(
            D_minus_cm2_s=1e-8,
            D_atom_cm2_s=1e-8,
            D_mol_cm2_s=1e-9,
            D_vacancy_cm2_s=5e-9,
            initial_iodide_cm3=1e18,
            initial_vacancy_cm3=1e18,
            vacancy_mobility_scatter_V_s_cm=0.0,
        ),
        term2_frenkel_generation_cgs=dict(
            k_f_s_1=0.0,
            k_minus_f_cm3_s=0.0,
            N_lat_cm3=1e22,
            frenkel_redr_exponent=0.0,
            frenkel_redr_reference_cm3=1e14,
        ),
        term3_vacancy_srh_recombination_cgs=dict(
            bulk_threshold_cm3=2e16,
            bulk_scale_cm3=1e14,
            k_S_n_cm4_s=2e-16,
            k_S_p_cm4_s=3e-16,
        ),
        term4_iodine_oxidation_escape_and_corrosion_Rs=dict(
            k_a_cm3_s=5e-11,
            k_b_s_1=3e5,
            K_diss_cm3=1e8,
            n_e_star_cm3=1e8,
            k_g_cm3_s=0.0,
            htl_left_mol_escape_velocity_m_s=0.0,
            etl_right_mol_escape_velocity_m_s=0.0,
        ),
    )
    device = compile_recipe_device(recipe)
    coupling = device.vacancy_coupling
    assert coupling is not None
    # Only the absorber node next to the contact is above the threshold.
    vacancy = np.zeros(len(device.chem_node_indices))
    vacancy[0] = 1.2e23
    electron, hole = coupling.effective_interface_velocities_m_s(vacancy)
    np.testing.assert_allclose(electron, [0.2])
    np.testing.assert_allclose(hole, [0.3])
    vacancy[:] = vacancy[::-1].copy()
    for rate in coupling.effective_interface_velocities_m_s(vacancy):
        np.testing.assert_allclose(rate, [0.0], atol=1e-14)


SCALES = AgingScales(0.1, 2.0, 0.05, 1.0, 5.0)


def _sample() -> tuple[dict[str, Any], dict[str, Any]]:
    check = dict(voc_V=0.95, jsc_mA_cm2=17.0, ff_pct=75.0)
    other = dict(voc_V=0.85, jsc_mA_cm2=15.0, ff_pct=65.0)
    observed = dict(voc_V=0.90, jsc_mA_cm2=16.0, ff=0.70, valid=True)
    sim = dict(
        probe_mode="both",
        mppt_main=[
            dict(t_h=t, v_term_V=0.7 + 0.1 * t, j_term_mA_cm2=14.0) for t in (0.0, 2.0)
        ],
        mppt_merged=[],
        checkpoints=[
            dict(t_h=t, rev=check.copy(), fwd=other.copy()) for t in (0.0, 2.0)
        ],
    )
    obs = dict(
        mppt_hourly=[
            dict(t_h=t, vmp_V=0.6 + 0.1 * t, jmp_mA_cm2=12.0) for t in (0.5, 1.0, 1.5)
        ],
        jv_rev=[dict(t_h=t, **observed) for t in (0.0, 2.0)],
        jv_fwd=[dict(t_h=0.0, valid=False), dict(t_h=2.0, **observed)],
    )
    return sim, obs


def test_five_equal_weights_and_mask_only_one_direction() -> None:
    sim, obs = _sample()
    result = joint_aging_residuals(sim, obs, SCALES, through_h=2.0)
    # Three MPP samples, two valid reverse scans and one valid forward scan.
    expected = [1 / math.sqrt(15)] * 6 + [
        1 / math.sqrt(20),
        1 / math.sqrt(20),
        -1 / math.sqrt(10),
    ] * 3
    np.testing.assert_allclose(result, expected, atol=1.0e-14)
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_measured_time_window_and_explicit_scan_tolerance() -> None:
    sim, obs = _sample()
    obs["mppt_hourly"][1]["vmp_V"] = 10.0
    obs["jv_rev"][1]["t_h"] = 2.01
    with pytest.raises(ValueError, match="unique checkpoint"):
        joint_aging_residuals(sim, obs, SCALES, after_h=1.0, through_h=2.1)
    result = joint_aging_residuals(
        sim, obs, SCALES, after_h=1.0, through_h=2.1, scan_tolerance_h=0.02
    )
    assert result.size == 8
    assert np.linalg.norm(result) == pytest.approx(1.0)


def test_do_not_count_one_probe_twice_or_match_ambiguous_scans() -> None:
    sim, obs = _sample()
    obs["jv_rev"][1]["t_h"] = 0.1
    for tolerance in (0.2, 2.0):
        with pytest.raises(ValueError, match="unique checkpoint"):
            joint_aging_residuals(
                sim, obs, SCALES, through_h=2.0, scan_tolerance_h=tolerance
            )


def test_no_held_out_values_or_derived_power_in_objective() -> None:
    sim, obs = _sample()
    obs["jv_fwd"][0] = dict(obs["jv_rev"][0])
    before = joint_aging_residuals(sim, obs, SCALES, through_h=1.0)
    obs["mppt_hourly"][-1]["jmp_mA_cm2"] = 1000.0
    obs["jv_rev"][-1]["ff"] = float("nan")
    sim["mppt_main"][0]["pce_pct"] = 1.0e5
    np.testing.assert_array_equal(
        joint_aging_residuals(sim, obs, SCALES, through_h=1.0), before
    )
    # A common voltage shift preserves the two residuals but changes the
    # difference of V*J because simulation and measurement currents differ.
    for row in sim["mppt_main"]:
        row["v_term_V"] += 0.2
    for row in obs["mppt_hourly"]:
        row["vmp_V"] += 0.2
    after = joint_aging_residuals(sim, obs, SCALES, through_h=1.0)
    assert after.size == 2 * 2 + 2 * 3
    np.testing.assert_allclose(after, before, atol=1e-14, rtol=0)


@pytest.mark.parametrize("scale", [0.0, -1.0, math.nan, math.inf])
def test_reject_invalid_scales(scale: float) -> None:
    with pytest.raises(ValueError, match="finite and positive"):
        AgingScales(0.1, scale, 0.1, 1.0, 1.0)


def test_reject_unusable_observations_and_frozen_probes() -> None:
    sim, obs = _sample()
    for key, value, message in [
        ("ff", 70.0, "fraction"),
        ("valid", "False", "boolean"),
        ("voc_V", math.nan, "finite"),
        ("t_h", 0.0, "strictly increasing"),
    ]:
        sim, obs = _sample()
        obs["jv_rev"][1][key] = value
        with pytest.raises(ValueError, match=message):
            joint_aging_residuals(sim, obs, SCALES, through_h=2.0)
    sim, obs = _sample()
    with pytest.raises(ValueError, match="No data"):
        joint_aging_residuals(sim, obs, SCALES, through_h=1.0)
    obs["mppt_hourly"][-1]["t_h"] = 3.0
    with pytest.raises(ValueError, match="beyond"):
        joint_aging_residuals(sim, obs, SCALES, through_h=3.0)
    sim["probe_mode"] = "frozen_chemistry_jv"
    with pytest.raises(ValueError, match="dynamic"):
        joint_aging_residuals(sim, obs, SCALES, through_h=2.0)


def test_keep_residual_dimension_when_scans_are_invalid_or_unavailable() -> None:
    sim, obs = _sample()
    expected = joint_aging_residuals(sim, obs, SCALES, through_h=2.0)
    obs["jv_fwd"][0]["valid"] = np.bool_(False)
    obs["jv_fwd"][1]["valid"] = np.bool_(True)
    sim["checkpoints"][0]["fwd"]["voc_V"] = None
    np.testing.assert_array_equal(
        joint_aging_residuals(sim, obs, SCALES, through_h=2.0), expected
    )
    sim["checkpoints"][1]["fwd"]["voc_V"] = None
    with pytest.raises(ValueError, match="Missing simulated voc_V"):
        joint_aging_residuals(sim, obs, SCALES, through_h=2.0)


def test_zero_parasitics_preserves_native_scan_directions() -> None:
    def metric(current: float) -> SimpleNamespace:
        return SimpleNamespace(
            open_circuit_voltage_V=1.0,
            short_circuit_current_A_m2=current,
            fill_factor=0.8,
            efficiency=0.1,
        )

    raw = SimpleNamespace(
        reverse_metrics=metric(150.0),
        forward_metrics=metric(130.0),
        hysteresis_index=0.05,
    )
    ck = SimpleNamespace(
        external_circuit=ExternalCircuitProtocol(),
        dynamic_jv=raw,
        frozen_jv=SimpleNamespace(metrics=metric(170.0)),
        external_dynamic_jv=None,
        external_frozen_jv=None,
    )
    frozen, rev, fwd, hi = _probe_metrics(cast(IodineMPPTCheckpoint, ck), dynamic=True)
    assert [s["jsc_mA_cm2"] for s in (frozen, rev, fwd)] == [17.0, 15.0, 13.0]
    assert hi == pytest.approx(5.0)
    ck.dynamic_jv = None
    with pytest.raises(ValueError, match="Missing dynamic scan"):
        _probe_metrics(cast(IodineMPPTCheckpoint, ck), dynamic=True)
    _, rev, fwd, hi = _probe_metrics(cast(IodineMPPTCheckpoint, ck), dynamic=False)
    assert rev == fwd == frozen and hi is None
    ck.dynamic_jv = raw
    ck.external_circuit = ExternalCircuitProtocol(series_resistance_ohm_m2=1e-4)
    with pytest.raises(ValueError, match="terminal dynamic"):
        _probe_metrics(cast(IodineMPPTCheckpoint, ck), dynamic=True)
    ck.external_dynamic_jv = SimpleNamespace(
        metrics_rev=metric(120.0), metrics_fwd=metric(115.0), hysteresis_index=None
    )
    _, rev, fwd, hi = _probe_metrics(cast(IodineMPPTCheckpoint, ck), dynamic=True)
    assert [rev["jsc_mA_cm2"], fwd["jsc_mA_cm2"], hi] == [12.0, 11.5, None]


def test_export_one_custom_protocol_and_reject_wrong_or_short_results() -> None:
    # The completed result contains the actual operating conditions. Serializing
    # it must never evaluate a callback or infer current from efficiency.
    def forbidden(_: object) -> float:
        raise AssertionError("generation callback re-run during export")

    circuit = ExternalCircuitProtocol(
        series_resistance_ohm_m2=0.0005, shunt_resistance_ohm_m2=0.04
    )
    proto = IodineMPPTProtocol(
        cycle_duration_s=3600.0,
        external_circuit=circuit,
        generation_law=forbidden,
        generation_law_id="synthetic-law",
        probe=IodineProbeSpec(mode="dynamic_jv_scan"),
    )
    values = SimpleNamespace(
        open_circuit_voltage_V=1.0,
        short_circuit_current_A_m2=120.0,
        fill_factor=0.75,
        efficiency=0.09,
    )
    scan = SimpleNamespace(metrics_rev=values, metrics_fwd=values, hysteresis_index=0.0)
    ck = IodineMPPTCheckpoint(
        time_s=0.0,
        cycle_index=0,
        stage_name="start",
        external_circuit=circuit,
        state=cast(Any, SimpleNamespace(total_vacancy_inventory_m2=2.0)),
        in_device_iodine_m2=2.0,
        cumulative_escaped_iodine_atoms_m2=0.0,
        cumulative_immobilized_iodine_atoms_m2=0.0,
        conservation_residual_m2=0.0,
        external_dynamic_jv=cast(Any, scan),
    )
    point = IodineMPPTPoint(
        time_s=0.0,
        cycle_index=0,
        generation_scale=1.0,
        junction_voltage_V=0.85,
        terminal_voltage_V=0.8,
        device_current_A_m2=121.25,
        terminal_current_A_m2=100.0,
        power_W_m2=80.0,
        efficiency=0.08,
        series_resistance_ohm_m2=circuit.series_resistance_ohm_m2,
        shunt_resistance_ohm_m2=circuit.shunt_resistance_ohm_m2,
        in_device_iodine_m2=2.0,
        cumulative_escaped_iodine_atoms_m2=0.0,
        cumulative_immobilized_iodine_atoms_m2=0.0,
    )
    result = IodineMPPTResult(
        device_sha256="synthetic",
        protocol_sha256=proto.sha256,
        completed=True,
        mppt_points=(
            point,
            replace(point, time_s=3600.0, cycle_index=1, generation_scale=0.9),
        ),
        checkpoints=(
            ck,
            replace(ck, time_s=3600.0, cycle_index=1, generation_scale=0.9),
        ),
        step_ledger=(),
        max_relative_conservation_error=0.0,
        wall_s=0.0,
        reference_iodine_inventory_m2=2.0,
    )
    output = serialize_aging_result(result, proto)
    assert output["scientific_qualification"] is False
    assert output["probe_mode"] == "dynamic_jv_scan"
    assert output["protocol_sha256"] == proto.sha256
    assert output["checkpoints"][1]["rev"]["ff_pct"] == 75.0
    for row in (output["mppt_main"][1], output["checkpoints"][1]):
        assert row["g_eff"] == 0.9 and row["t_h"] == 1.0
        assert (row["rs_ohm_cm2"], row["rsh_ohm_cm2"]) == (5.0, 400.0)
    m = output["mppt_main"][1]
    assert [m["v_term_V"], m["j_term_mA_cm2"], m["power_W_m2"]] == [0.8, 10.0, 80.0]
    assert "mppt_merged" not in output
    with pytest.raises(ValueError, match="fingerprint"):
        serialize_aging_result(
            result, replace(proto, generation_law_id="different-law")
        )
    with pytest.raises(ValueError, match="complete MPPT"):
        serialize_aging_result(replace(result, completed=False), proto)
    with pytest.raises(ValueError, match="checkpoints"):
        serialize_aging_result(replace(result, checkpoints=(ck,)), proto)
    with pytest.raises(ValueError, match="duration"):
        serialize_aging_result(replace(result, mppt_points=(point,)), proto)
    with pytest.raises(ValueError, match="inventory"):
        serialize_aging_result(
            replace(result, reference_iodine_inventory_m2=0.0), proto
        )
