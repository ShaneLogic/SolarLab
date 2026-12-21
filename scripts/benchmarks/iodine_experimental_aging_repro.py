"""Reproducible 1D iodine-vacancy MPPT and dynamic J-V aging benchmark runner.

Drives coupled 4-species mobile/dynamic iodide vacancy kinetics, local vacancy-to-carrier
coupling, contact corrosion series resistance ``R_s(L_I)``, and optional state-coupled
phase-bleaching optical retention ``G_eff(L_I)`` exclusively through public
``solarlab.experiments.iodine`` APIs (``run_iodine_mppt_protocol``).

Reads all stack, kinetic, corrosion, and optical parameters from an external YAML/JSON
recipe file (``--config``) and writes self-contained JSON trajectories to ``--output-dir``.
All outputs explicitly carry ``scientific_qualification = False``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Literal, cast

import numpy as np
import yaml

from solarlab.config.resolve_device import resolve_device
from solarlab.device.compile_iodine_1d import (
    IodineBoundaryDeclaration,
    IodineChemistryDeclaration,
    IodineInterfaceVacancySRHSpec,
    IodineLayerSpec,
    compile_iodine_device_1d,
)
from solarlab.device.defaults import DefaultCatalog
from solarlab.device.inputs import DeviceInput
from solarlab.equations.iodine_1d import CompiledIodineDevice1D
from solarlab.experiments.external_circuit import ExternalCircuitProtocol
from solarlab.experiments.iodine import (
    IodineExternalCircuitContext,
    IodineMPPTCheckpoint,
    IodineMPPTProtocol,
    IodineMPPTResult,
    IodineProbeSpec,
    default_aging_bdf_options,
    run_iodine_mppt_protocol,
)
from solarlab.materials.packaged import load_packaged_default_catalog_mapping
from solarlab.materials.resources import ResourceLibrary


def load_recipe_document(config_path: Path) -> dict[str, Any]:
    """Load a YAML or JSON aging recipe configuration file."""
    raw = config_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw)
    if not isinstance(doc, dict) or "recipes" not in doc:
        raise ValueError(
            f"Expected mapping with top-level 'recipes' key in {config_path}"
        )
    return doc


def _as_literal(value: Any, allowed: tuple[str, ...], field_name: str) -> Any:
    text = str(value)
    if text not in allowed:
        raise ValueError(f"Invalid {field_name}={text!r}; expected one of {allowed}")
    return text


def _htl_interface_specs(
    t3: dict[str, Any],
) -> tuple[IodineInterfaceVacancySRHSpec, ...]:
    """Bind an optional vacancy response independently of the zero-density rate."""
    s0 = float(t3.get("htl_absorber_interface_S0_cm_s", 0.0))
    kn = float(t3.get("k_S_n_cm4_s", 0.0))
    kp = float(t3.get("k_S_p_cm4_s", 0.0))
    if s0 == kn == kp == 0.0:
        return ()
    # from_cgs validates the rates and converts cm/s and cm^4/s to SI.
    return (
        IodineInterfaceVacancySRHSpec.from_cgs(
            "htl",
            "absorber",
            S_n_0_cm_s=s0,
            S_p_0_cm_s=s0,
            k_S_n_cm4_s=kn,
            k_S_p_cm4_s=kp,
            threshold_cm3=float(t3["bulk_threshold_cm3"]),
            scale_cm3=float(t3["bulk_scale_cm3"]),
        ),
    )


def compile_recipe_device(recipe_cfg: dict[str, Any]) -> CompiledIodineDevice1D:
    """Resolve and compile a 1D coupled iodine-vacancy device from recipe config."""
    stack_raw = dict(recipe_cfg["initial_device_electronic_stack"])
    mesh_cfg = stack_raw.pop("mesh", {})
    intervals_raw = mesh_cfg.get("intervals_per_layer", [6, 26, 8])
    intervals = tuple(int(v) for v in intervals_raw)
    settings = dict(stack_raw.get("settings", {}))
    settings.setdefault("mode", "fast")
    settings.setdefault("ion_steric_diffusion_only", False)
    settings.setdefault("ion_steric_shared_site", False)
    stack_raw["settings"] = settings
    layers_filled: list[dict[str, Any]] = []
    for layer in stack_raw["layers"]:
        layer_copy = dict(layer)
        params = dict(layer_copy["parameters"])
        params.setdefault("D_ion", 0.0)
        params.setdefault("P0", 0.0)
        params.setdefault("P_lim", 1.0e28)
        params.setdefault("A_star_n", 0.0)
        params.setdefault("A_star_p", 0.0)
        layer_copy["parameters"] = params
        layers_filled.append(layer_copy)
    stack_raw["layers"] = layers_filled

    catalog = DefaultCatalog.from_mapping(
        load_packaged_default_catalog_mapping("device_only")
    )
    prepared = resolve_device(
        DeviceInput.model_validate(stack_raw),
        catalog,
        ResourceLibrary(),
    )

    t1 = recipe_cfg["term1_mobile_ion_transport_cgs"]
    t2 = recipe_cfg["term2_frenkel_generation_cgs"]
    t3 = recipe_cfg["term3_vacancy_srh_recombination_cgs"]
    t4 = recipe_cfg["term4_iodine_oxidation_escape_and_corrosion_Rs"]

    sigma_n = float(t3.get("bulk_sigma_n_cm2", 0.0))
    sigma_p = float(t3.get("bulk_sigma_p_cm2", 0.0))
    has_bulk_srh = sigma_n > 0.0 or sigma_p > 0.0

    rate_mode = cast(
        Literal["explicit_rates", "smoluchowski_capture_radius"],
        _as_literal(
            t4.get("rate_mode", "smoluchowski_capture_radius"),
            ("explicit_rates", "smoluchowski_capture_radius"),
            "rate_mode",
        ),
    )
    vacancy_mode = cast(
        Literal["static", "mobile"],
        _as_literal(
            t1.get("vacancy_mode", "mobile"), ("static", "mobile"), "vacancy_mode"
        ),
    )
    domain_mode = cast(
        Literal["absorber_blocking", "full_stack_permeable"],
        _as_literal(
            t1.get("domain_mode", "absorber_blocking"),
            ("absorber_blocking", "full_stack_permeable"),
            "domain_mode",
        ),
    )
    frenkel_lattice = cast(
        Literal["finite_site_depletion", "dilute_constant_lattice"],
        _as_literal(
            t2.get("frenkel_lattice_closure", "dilute_constant_lattice"),
            ("finite_site_depletion", "dilute_constant_lattice"),
            "frenkel_lattice_closure",
        ),
    )

    pvk_chem = IodineLayerSpec.from_cgs(
        "absorber",
        D_minus_cm2_s=float(t1["D_minus_cm2_s"]),
        D_atom_cm2_s=float(t1["D_atom_cm2_s"]),
        D_mol_cm2_s=float(t1["D_mol_cm2_s"]),
        initial_iodide_cm3=float(t1["initial_iodide_cm3"]),
        compensating_donor_cm3=0.0,
        rate_mode=rate_mode,
        k_a_cm3_s=float(t4["k_a_cm3_s"]),
        k_b_s_1=float(t4["k_b_s_1"]),
        K_diss_cm3=float(t4["K_diss_cm3"]),
        n_e_star_cm3=float(t4["n_e_star_cm3"]),
        vacancy_mode=vacancy_mode,
        D_vacancy_cm2_s=float(t1["D_vacancy_cm2_s"]),
        initial_vacancy_cm3=float(t1["initial_vacancy_cm3"]),
        k_f_s_1=float(t2["k_f_s_1"]),
        k_minus_f_cm3_s=float(t2["k_minus_f_cm3_s"]),
        N_lat_cm3=float(t2["N_lat_cm3"]),
        k_g_cm3_s=float(t4["k_g_cm3_s"]),
        frenkel_redr_exponent=float(t2["frenkel_redr_exponent"]),
        frenkel_redr_reference_cm3=float(t2["frenkel_redr_reference_cm3"]),
        vacancy_srh_sigma_n_cm2=sigma_n,
        vacancy_srh_sigma_p_cm2=sigma_p,
        vacancy_srh_yield=1.0 if has_bulk_srh else 0.0,
        vacancy_srh_threshold_cm3=float(t3["bulk_threshold_cm3"]),
        vacancy_srh_scale_cm3=float(t3["bulk_scale_cm3"]),
        vacancy_mobility_scatter_V_s_cm=float(t1["vacancy_mobility_scatter_V_s_cm"]),
    )

    chem = IodineChemistryDeclaration(
        layers=(pvk_chem,),
        domain_mode=domain_mode,
        left_boundary=IodineBoundaryDeclaration(
            mol_escape_velocity_m_s=float(t4["htl_left_mol_escape_velocity_m_s"])
        ),
        right_boundary=IodineBoundaryDeclaration(
            mol_escape_velocity_m_s=float(t4["etl_right_mol_escape_velocity_m_s"])
        ),
        initialize_equilibrium_split=False,
        vacancy_mode=vacancy_mode,
        frenkel_lattice_closure=frenkel_lattice,
        interface_vacancy_srh=_htl_interface_specs(t3),
    )
    return compile_iodine_device_1d(prepared, chem, intervals_per_layer=intervals)


def make_corrosion_rs_law(t4: dict[str, Any]) -> Any:
    """Build threshold-nucleation contact corrosion law ``R_s(L_I)``."""
    rs0 = float(t4["rs0_ohm_cm2"])
    l_th = float(t4["rs_l_th"])
    kappa = float(t4["rs_kappa_ohm_cm2"])
    power = float(t4["rs_power"])

    def _rs_law(ctx: IodineExternalCircuitContext) -> ExternalCircuitProtocol:
        excess = max(ctx.fractional_iodine_loss - l_th, 0.0)
        rs_ohm_cm2 = rs0 + kappa * (excess**power)
        return ExternalCircuitProtocol(series_resistance_ohm_m2=rs_ohm_cm2 * 1.0e-4)

    return _rs_law


def make_phase_bleaching_generation_law(t5: dict[str, Any]) -> Any:
    """Build state-coupled optical generation retention law ``G_eff(L_I)``."""
    sat_amp = float(t5.get("g_sat_amp", 0.0))
    sat_scale = float(t5.get("g_sat_scale", 1.0))
    g_lin = float(t5.get("g_lin", 0.0))
    l_th = float(t5.get("g_l_th", 1.0))
    kappa = float(t5.get("g_kappa", 0.0))
    power = float(t5.get("g_power", 1.0))
    floor = float(t5.get("g_min_floor", 0.2))

    def _g_law(ctx: IodineExternalCircuitContext) -> float:
        l_i = max(ctx.fractional_iodine_loss, 0.0)
        sat_drop = (
            sat_amp * (1.0 - math.exp(-l_i / sat_scale))
            if sat_amp > 0.0 and sat_scale > 0.0
            else 0.0
        )
        nucl_drop = kappa * (max(l_i - l_th, 0.0) ** power) if kappa > 0.0 else 0.0
        return max(floor, 1.0 - sat_drop - g_lin * l_i - nucl_drop)

    return _g_law


def _metrics_dict(m: Any) -> dict[str, float | None]:
    if m is None:
        return {"voc_V": None, "jsc_mA_cm2": None, "ff_pct": None, "pce_pct": None}
    return {
        "voc_V": None
        if m.open_circuit_voltage_V is None
        else float(m.open_circuit_voltage_V),
        "jsc_mA_cm2": (
            None
            if m.short_circuit_current_A_m2 is None
            else float(m.short_circuit_current_A_m2) * 0.1
        ),
        "ff_pct": None if m.fill_factor is None else float(m.fill_factor) * 100.0,
        "pce_pct": None if m.efficiency is None else float(m.efficiency) * 100.0,
    }


def _probe_metrics(
    ck: IodineMPPTCheckpoint, *, dynamic: bool
) -> tuple[
    dict[str, float | None],
    dict[str, float | None],
    dict[str, float | None],
    float | None,
]:
    """Read terminal scans from the external circuit or a lossless connection."""
    if ck.external_circuit.series_resistance_ohm_m2 > 0 or (
        ck.external_circuit.shunt_resistance_ohm_m2 is not None
    ):
        frozen = ck.external_frozen_jv.branch.metrics if ck.external_frozen_jv else None
        ext = ck.external_dynamic_jv
        if dynamic and ext is None:
            raise ValueError("Missing terminal dynamic scan at a loaded checkpoint")
        if ext is not None:
            rev, fwd, hi = ext.metrics_rev, ext.metrics_fwd, ext.hysteresis_index
        else:
            rev = fwd = frozen
            hi = None
    else:
        # The solver omits the identity circuit transform at zero parasitics.
        frozen = ck.frozen_jv.metrics if ck.frozen_jv else None
        raw = ck.dynamic_jv
        if dynamic and raw is None:
            raise ValueError("Missing dynamic scan at a lossless checkpoint")
        if raw is not None:
            rev, fwd, hi = (
                raw.reverse_metrics,
                raw.forward_metrics,
                raw.hysteresis_index,
            )
        else:
            rev = fwd = frozen
            hi = None
    return (
        _metrics_dict(frozen),
        _metrics_dict(rev),
        _metrics_dict(fwd),
        None if hi is None else 100.0 * float(hi),
    )


def _display(value: float | None, digits: int) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _current_git_commit() -> str | None:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "HEAD"],
                cwd=Path(__file__).resolve().parents[2],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            or None
        )
    except Exception:
        return None


def _compute_t80_hours(mppt_series: list[dict[str, Any]]) -> float | None:
    for i in range(1, len(mppt_series)):
        y0 = float(mppt_series[i - 1]["norm_pmax"])
        y1 = float(mppt_series[i]["norm_pmax"])
        if y0 > 0.80 >= y1:
            ta = float(mppt_series[i - 1]["t_h"])
            tb = float(mppt_series[i]["t_h"])
            return float(ta + (y0 - 0.80) / max(y0 - y1, 1.0e-12) * (tb - ta))
    return None


def _serialize_mppt_points(res: IodineMPPTResult) -> list[dict[str, Any]]:
    inv0 = float(res.reference_iodine_inventory_m2)
    p0 = float(res.mppt_points[0].efficiency) * 100.0
    rows: list[dict[str, Any]] = []
    for pt in res.mppt_points:
        pce = float(pt.efficiency) * 100.0
        l_i = (
            float(pt.cumulative_escaped_iodine_atoms_m2)
            + float(pt.cumulative_immobilized_iodine_atoms_m2)
        ) / inv0
        rows.append(
            {
                "t_h": float(pt.time_s) / 3600.0,
                "g_eff": float(pt.generation_scale),
                "rs_ohm_cm2": float(pt.series_resistance_ohm_m2) * 1.0e4,
                "rsh_ohm_cm2": (
                    None
                    if pt.shunt_resistance_ohm_m2 is None
                    else float(pt.shunt_resistance_ohm_m2) * 1.0e4
                ),
                "power_W_m2": float(pt.power_W_m2),
                "v_junc_V": float(pt.junction_voltage_V),
                "v_term_V": float(pt.terminal_voltage_V),
                "j_term_mA_cm2": float(pt.terminal_current_A_m2) * 0.1,
                "pce_pct": pce,
                "norm_pmax": pce / p0 if p0 > 0.0 else 0.0,
                "fractional_iodine_loss": l_i,
            }
        )
    return rows


def serialize_aging_result(
    result: IodineMPPTResult, protocol: IodineMPPTProtocol
) -> dict[str, Any]:
    """Collect terminal MPPT and probe observations from one completed protocol.

    Caller-defined generation and circuit laws have already been applied by
    the solver. This adapter never re-evaluates them or combines trajectories.
    """
    if not result.completed or not result.mppt_points:
        raise ValueError("A complete MPPT trajectory is required")
    if result.protocol_sha256 != protocol.sha256:
        raise ValueError("Result and protocol fingerprints differ")
    if len(result.checkpoints) != protocol.n_cycles + 1:
        raise ValueError("Incomplete set of cycle checkpoints")
    if not math.isclose(
        result.mppt_points[-1].time_s, protocol.total_duration_s, abs_tol=1e-7
    ):
        raise ValueError("MPPT trajectory ends outside the requested duration")
    inv0 = float(result.reference_iodine_inventory_m2)
    if not math.isfinite(inv0) or inv0 <= 0:
        raise ValueError("Expected a positive reference iodine inventory")
    dynamic = protocol.probe.mode in ("both", "dynamic_jv_scan")
    checkpoints_out: list[dict[str, Any]] = []
    for ck in result.checkpoints:
        diag = ck.diagnostics
        frozen_m, rev_m, fwd_m, hi_pct = _probe_metrics(ck, dynamic=dynamic)
        checkpoints_out.append(
            {
                "cycle": int(ck.cycle_index),
                "t_h": float(ck.time_s) / 3600.0,
                "g_eff": float(ck.generation_scale),
                "rs_ohm_cm2": float(ck.external_circuit.series_resistance_ohm_m2)
                * 1.0e4,
                "rsh_ohm_cm2": (
                    None
                    if ck.external_circuit.shunt_resistance_ohm_m2 is None
                    else float(ck.external_circuit.shunt_resistance_ohm_m2) * 1.0e4
                ),
                "fractional_iodine_loss": (
                    float(ck.cumulative_escaped_iodine_atoms_m2)
                    + float(ck.cumulative_immobilized_iodine_atoms_m2)
                )
                / inv0,
                "vacancy_inventory_ratio": float(
                    ck.state.total_vacancy_inventory_m2 or 0.0
                )
                / inv0,
                "ld_over_d": (
                    float(diag.absorber_summary.diffusion_length_ratio)
                    if (diag is not None and diag.absorber_summary is not None)
                    else None
                ),
                "ldrift_over_d": (
                    float(diag.absorber_summary.drift_length_ratio)
                    if (diag is not None and diag.absorber_summary is not None)
                    else None
                ),
                "frozen": frozen_m,
                "rev": rev_m,
                "fwd": fwd_m,
                "hi_pct": hi_pct,
                "rel_cons_err": abs(float(ck.conservation_residual_m2)) / inv0,
            }
        )

    return {
        "scientific_qualification": False,
        "device_sha256": result.device_sha256,
        "protocol_sha256": result.protocol_sha256,
        "probe_mode": protocol.probe.mode,
        "max_relative_conservation_error": float(
            result.max_relative_conservation_error
        ),
        "mppt_main": _serialize_mppt_points(result),
        "checkpoints": checkpoints_out,
    }


def run_recipe_benchmark(
    recipe_key: str,
    doc: dict[str, Any],
    *,
    mode: str = "coupled",
    include_dynamic_jv: bool = True,
    total_hours_override: float | None = None,
    mppt_step_hours_override: float | None = None,
    include_inset: bool = True,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute one aging recipe via ``run_iodine_mppt_protocol`` and return summary payload."""
    t0_wall = time.perf_counter()
    global_cond = doc.get("global_operating_conditions", {})
    recipe_cfg = doc["recipes"][recipe_key]
    proto_cfg = recipe_cfg["protocol"]
    t4 = recipe_cfg["term4_iodine_oxidation_escape_and_corrosion_Rs"]
    t5 = recipe_cfg["term5_phase_bleaching_optics_Geff"]

    dev = compile_recipe_device(recipe_cfg)
    rs_law = make_corrosion_rs_law(t4)
    rs_id = (
        f"corrosion_rs({recipe_key},rs0={t4['rs0_ohm_cm2']},"
        f"l_th={t4['rs_l_th']},kappa={t4['rs_kappa_ohm_cm2']},p={t4['rs_power']})"
    )
    use_geff = mode == "coupled"
    g_law = make_phase_bleaching_generation_law(t5) if use_geff else None
    g_id = (
        f"phase_bleaching_geff({recipe_key},lin={t5['g_lin']},"
        f"l_th={t5['g_l_th']},kappa={t5['g_kappa']},p={t5['g_power']})"
        if use_geff
        else None
    )

    total_h = float(
        proto_cfg["total_aging_h"]
        if total_hours_override is None
        else total_hours_override
    )
    cycle_h = min(float(proto_cfg["jv_cycle_h"]), total_h)
    n_cycles = max(1, int(round(total_h / cycle_h)))
    late_step_h = float(
        proto_cfg["late_mppt_step_h"]
        if mppt_step_hours_override is None
        else mppt_step_hours_override
    )
    early_step_h = float(global_cond.get("early_mppt_step_h", 5.0))
    scan_rate = float(global_cond.get("dynamic_jv_scan_rate_V_s", 0.095))
    v_min = float(proto_cfg.get("v_scan_min_V", 0.0))
    v_max = float(proto_cfg["v_scan_max_V"])
    v_grid = tuple(float(v) for v in np.linspace(v_min, v_max, 19))
    bdf_opts = replace(default_aging_bdf_options(), max_step_s=5.0e4)

    proto_main = IodineMPPTProtocol(
        cycle_duration_s=cycle_h * 3600.0,
        n_cycles=n_cycles,
        mppt_update_interval_s=min(late_step_h, cycle_h) * 3600.0,
        generation_scale=1.0,
        generation_law=g_law,
        generation_law_id=g_id,
        v_min_V=v_min,
        v_max_V=v_max,
        max_step_s=5.0e4,
        probe=IodineProbeSpec(
            mode="both" if include_dynamic_jv else "frozen_chemistry_jv",
            voltages_V=v_grid,
            scan_rate_V_s=scan_rate,
            generation_scale=1.0,
            incident_power_W_m2=1000.0,
        ),
        external_circuit_law=rs_law,
        external_circuit_law_id=rs_id,
        bdf_options=bdf_opts,
        collect_diagnostics=True,
    )
    res_main = run_iodine_mppt_protocol(dev, proto_main)
    observables = serialize_aging_result(res_main, proto_main)
    mppt_main = observables["mppt_main"]
    checkpoints_out = observables["checkpoints"]
    inset_h = min(100.0, total_h)
    if include_inset and early_step_h < late_step_h and inset_h > early_step_h:
        proto_inset = IodineMPPTProtocol(
            cycle_duration_s=inset_h * 3600.0,
            n_cycles=1,
            mppt_update_interval_s=early_step_h * 3600.0,
            generation_scale=1.0,
            generation_law=g_law,
            generation_law_id=g_id,
            v_min_V=v_min,
            v_max_V=v_max,
            max_step_s=9000.0,
            probe=IodineProbeSpec(mode="none"),
            external_circuit_law=rs_law,
            external_circuit_law_id=rs_id,
            bdf_options=replace(default_aging_bdf_options(), max_step_s=9000.0),
        )
        res_inset = run_iodine_mppt_protocol(dev, proto_inset)
        mppt_inset = _serialize_mppt_points(res_inset)
        mppt_merged = mppt_inset + [
            pt for pt in mppt_main if pt["t_h"] > inset_h + 1.0e-6
        ]
    else:
        mppt_inset = [pt for pt in mppt_main if pt["t_h"] <= 100.0 + 1.0e-6]
        mppt_merged = mppt_main

    wall_s = time.perf_counter() - t0_wall
    t80_h = _compute_t80_hours(mppt_merged)
    payload: dict[str, Any] = {
        **observables,
        "git_commit": _current_git_commit(),
        "recipe": recipe_key,
        "mode": "state_coupled_geff_and_rs" if use_geff else "constant_optics_rs",
        "wall_s": round(wall_s, 2),
        "t80_mppt_hours": t80_h,
        "mppt_inset": mppt_inset,
        "mppt_merged": mppt_merged,
    }

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        prefix = "sim_geff" if use_geff else "sim_constant_optics"
        out_path = output_dir / f"{prefix}_{recipe_key.replace('.', 'p')}.json"
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    ce = checkpoints_out[-1]["rev"]
    print(
        f"[{mode.upper()} {recipe_key:12s}] wall={wall_s:5.1f}s "
        f"cons={res_main.max_relative_conservation_error:.2e} "
        f"T80={None if t80_h is None else round(t80_h, 1)} | "
        f"end(Jsc={_display(ce['jsc_mA_cm2'], 2)}, FF={_display(ce['ff_pct'], 1)}%, "
        f"Voc={_display(ce['voc_V'], 4)}V, PCE={_display(ce['pce_pct'], 2)}%, "
        f"Geff={checkpoints_out[-1]['g_eff']:.3f})",
        flush=True,
    )
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run reproducible 1D iodine-vacancy MPPT + J-V aging benchmarks."
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Path to YAML/JSON aging recipe configuration (e.g. AgingParametersAllRecipesV1.yaml).",
    )
    parser.add_argument(
        "--recipe",
        action="append",
        help="Recipe key to execute (may be passed multiple times; defaults to all recipes).",
    )
    parser.add_argument(
        "--mode",
        choices=("coupled", "constant_optics"),
        default="coupled",
        help="Coupled G_eff(L_I) + R_s(L_I) mode or constant-optics G_eff=1 baseline.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where simulation JSON payloads are written.",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Skip dynamic J-V scans and inset trace (frozen-chemistry J-V checkpoints only).",
    )
    parser.add_argument(
        "--total-hours",
        type=float,
        default=None,
        help="Optional total aging horizon override in hours (for smoke tests).",
    )
    parser.add_argument(
        "--mppt-step-hours",
        type=float,
        default=None,
        help="Optional MPPT tracking update interval override in hours.",
    )
    args = parser.parse_args(argv)

    doc = load_recipe_document(args.config)
    available = list(doc["recipes"].keys())
    selected = args.recipe if args.recipe else available
    unknown = [key for key in selected if key not in doc["recipes"]]
    if unknown:
        parser.error(f"Unknown recipe(s) {unknown}; available: {available}")

    for recipe_key in selected:
        run_recipe_benchmark(
            recipe_key,
            doc,
            mode=args.mode,
            include_dynamic_jv=not args.quick,
            total_hours_override=args.total_hours,
            mppt_step_hours_override=args.mppt_step_hours,
            include_inset=not args.quick,
            output_dir=args.output_dir,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
