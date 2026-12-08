"""Spatially resolved minority-carrier lifetime, transport-length, and recombination diagnostics.

Implements Phase 5A (M4a) diagnostics for 1D coupled iodine-chemistry devices
(:class:`~solarlab.equations.iodine_1d.CompiledIodineDevice1D` and
:class:`~solarlab.equations.iodine_1d.IodineState1D`):

- Node-resolved differential inverse lifetimes ``tau_rad^{-1}(x)``,
  ``tau_SRH^{-1}(x, c_V)`` (including M3 local vacancy-SRH coupling),
  ``tau_Auger^{-1}(x)``, quasi-steady-state iodine redox
  ``tau_redox^{-1}(x) = d(-S_p)/dp|_qss`` (and electron counterpart), and
  effective lifetime ``tau_eff(x)`` for electrons, holes, and the local
  minority carrier.
- Effective diffusivities ``D_eff(x)`` and mobilities ``mu_eff(x)`` incorporating
  M3 Matthiessen ionized-defect scattering retention factors ``lambda(c_-, c_V)``
  (and optional field-dependent transport) without cross-layer interface smearing.
- Spatially resolved diffusion length ``L_D(x) = sqrt(D_eff * tau_eff)``,
  drift length ``L_drift(x) = mu_eff * |E(x)| * tau_eff``, dimensionless
  collection ratios ``L_D / d`` and ``L_drift / d``, and absorber / per-layer
  weighted summaries.
- Channel-resolved recombination currents (``J_rad``, ``J_SRH,0``,
  ``Delta J_SRH,vac``, ``J_Auger``, ``J_redox``, ``J_if``, contact leakage) with
  exact interior finite-volume electron/hole continuity closure residuals.
- Optional EIS feature extraction (``R_DC``, ``R_HF``, ``C_HF``, ``C_LF``) from
  :class:`~solarlab.solvers.linear.iodine_impedance.IodineImpedanceResult`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray

from solarlab.contracts import ContractError, Vector, frozen_array
from solarlab.contracts.units import ELEMENTARY_CHARGE_C
from solarlab.equations.assembly.iodine_1d import (
    AssembledIodine1DProblem,
    IodineSystem,
    iodine_system,
)
from solarlab.equations.iodine_1d import (
    CompiledIodineDevice1D,
    IodineState1D,
    VacancyCouplingParameters1D,
)
from solarlab.physics.chemistry.iodine_kinetics import (
    IodineKineticsParameters,
    evaluate_iodine_kinetics,
    evaluate_vacancy_generation_channels,
)
from solarlab.solvers.linear.iodine_impedance import (
    ChemResponseMode,
    IodineImpedanceResult,
)

__all__ = [
    "IODINE_DIAGNOSTICS_SCHEMA",
    "IodineCarrierTransportDiagnostics",
    "IodineImpedanceSummary",
    "IodineLayerTransportSummary",
    "IodineRecombinationCurrents",
    "diagnose_iodine_carrier_transport",
    "summarize_iodine_impedance",
]

IODINE_DIAGNOSTICS_SCHEMA = "solarlab.iodine_diagnostics.v1"
Q = ELEMENTARY_CHARGE_C


def _json_float(val: float | None) -> float | None:
    if val is None:
        return None
    fval = float(val)
    return fval if math.isfinite(fval) else None


def _frozen_bool_array(values: NDArray[np.bool_]) -> NDArray[np.bool_]:
    arr = np.array(values, dtype=np.bool_, copy=True)
    arr.setflags(write=False)
    return arr


def _smooth_excess(
    cv_m3: NDArray[np.float64],
    threshold_m3: NDArray[np.float64],
    scale_m3: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Smooth non-negative vacancy excess matching M3 VacancyCouplingParameters1D."""
    has_scale = scale_m3 > 0.0
    safe_scale = np.where(has_scale, scale_m3, 1.0)
    arg = np.where(has_scale, (cv_m3 - threshold_m3) / safe_scale, 0.0)
    sp = np.logaddexp(0.0, arg) * safe_scale
    return np.where(has_scale, sp, cv_m3)


def _rate_form_srh_value_and_carrier_partials(
    n: NDArray[np.float64],
    p: NDArray[np.float64],
    ni_sq: NDArray[np.float64],
    r_n: NDArray[np.float64],
    r_p: NDArray[np.float64],
    n1: NDArray[np.float64],
    p1: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate rate-form SRH ``R`` and subtraction-free non-negative ``(dR/dn, dR/dp)``."""
    np_ex = n * p - ni_sq
    n_p_n1 = n + n1
    p_p_p1 = p + p1
    denom = r_n * n_p_n1 + r_p * p_p_p1
    pos = denom > 0.0
    safe_d = np.where(pos, denom, 1.0)
    rate = np.where(pos, (r_n * r_p * np_ex) / safe_d, 0.0)
    inv_d2 = np.where(pos, 1.0 / (safe_d * safe_d), 0.0)
    rn_rp = r_n * r_p
    d_dn = rn_rp * (r_p * p * p_p_p1 + r_n * (p * n1 + ni_sq)) * inv_d2
    d_dp = rn_rp * (r_n * n * n_p_n1 + r_p * (n * p1 + ni_sq)) * inv_d2
    return rate, d_dn, d_dp


def _bulk_vacancy_srh_delta_and_eff_partials(
    vc: VacancyCouplingParameters1D,
    n_chem: NDArray[np.float64],
    p_chem: NDArray[np.float64],
    cv: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], Vector, Vector]:
    """Return ``(Delta R_SRH, dR_eff/dn, dR_eff/dp, tau_n_eff, tau_p_eff)`` on ``chem``."""
    assert (
        vc.srh_r_n0_s_1 is not None
        and vc.srh_r_p0_s_1 is not None
        and vc.srh_ni_sq_m6 is not None
        and vc.srh_n1_m3 is not None
        and vc.srh_p1_m3 is not None
        and vc.srh_rate_coeff_n_m3_s is not None
        and vc.srh_rate_coeff_p_m3_s is not None
        and vc.srh_threshold_m3 is not None
        and vc.srh_scale_m3 is not None
    )
    tau_n_eff, tau_p_eff = vc.effective_bulk_srh_lifetimes_s(cv)
    excess = _smooth_excess(cv, vc.srh_threshold_m3, vc.srh_scale_m3)
    dr_n = vc.srh_rate_coeff_n_m3_s * excess
    dr_p = vc.srh_rate_coeff_p_m3_s * excess
    r_n0 = vc.srh_r_n0_s_1
    r_p0 = vc.srh_r_p0_s_1
    r_n = r_n0 + dr_n
    r_p = r_p0 + dr_p

    np_ex = n_chem * p_chem - vc.srh_ni_sq_m6
    n_p_n1 = n_chem + vc.srh_n1_m3
    p_p_p1 = p_chem + vc.srh_p1_m3
    d_eff = r_n * n_p_n1 + r_p * p_p_p1
    d_0 = r_n0 * n_p_n1 + r_p0 * p_p_p1
    eff_pos = d_eff > 0.0
    base_pos = d_0 > 0.0
    safe_deff = np.where(eff_pos, d_eff, 1.0)
    safe_d0 = np.where(base_pos, d_0, 1.0)

    r_eff, d_eff_dn, d_eff_dp = _rate_form_srh_value_and_carrier_partials(
        n_chem, p_chem, vc.srh_ni_sq_m6, r_n, r_p, vc.srh_n1_m3, vc.srh_p1_m3
    )
    both_pos = eff_pos & base_pos
    num_delta = r_n0 * r_n * dr_p * n_p_n1 + r_p0 * r_p * dr_n * p_p_p1
    delta_r = np.where(both_pos, np_ex * (num_delta / (safe_deff * safe_d0)), r_eff)
    return delta_r, d_eff_dn, d_eff_dp, tau_n_eff, tau_p_eff


def _qss_redox_inverse_lifetimes(
    n_chem: NDArray[np.float64],
    p_chem: NDArray[np.float64],
    cm: NDArray[np.float64],
    c0: NDArray[np.float64],
    c2: NDArray[np.float64],
    params: IodineKineticsParameters,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute exact subtraction-free QSS redox inverse lifetimes ``(1/tau_n, 1/tau_p)``.

    Eliminates neutral redox intermediates ``(c_0, c_2)`` at fixed local elemental
    iodine density ``c_tot = c_- + c_0 + 2 c_2`` via the 2x2 Schur complement
    (falling back to the 1x1 ``c_0``-QSS when ``S_2`` has zero ``(c_2, c_-)``
    restoring rate).
    """
    size = params.size
    k_a = params.k_a_m3_s
    k_b = params.k_b_s_1
    k_c = params.k_c_m3_s
    k_d = params.k_d_m3_s
    k_e = params.k_e_m3_s
    assert params.k_e_3body_m6_s is not None and params.n_1_iodine_m3 is not None
    k_e3 = params.k_e_3body_m6_s
    reversible = params.thermodynamic_mode == "wegscheider_detailed_balance"
    n1 = params.n_1_iodine_m3 if reversible else np.zeros(size, dtype=np.float64)
    k_diss = params.K_diss_m3
    n_star = params.n_e_star_m3

    u = k_a * p_chem + k_c * n1
    v = k_b + k_c * n_chem
    d0 = 2.0 * k_d * c0
    d2 = k_d * k_diss if reversible else np.zeros(size, dtype=np.float64)
    alpha_e = (
        (n1 * n1) / k_diss if reversible else np.zeros(size, dtype=np.float64)
    )

    if params.reaction_e_order == "bimolecular_n":
        if reversible:
            denom = n_chem + n_star
            safe_denom = np.where(denom > 0.0, denom, 1.0)
            inv_d = np.where(k_e > 0.0, 1.0 / safe_denom, 0.0)
            e2 = k_e * (n_chem * n_chem) * inv_d
            em = 2.0 * k_e * alpha_e * cm * inv_d
            dr_e_dn = (
                k_e
                * (c2 * n_chem * (n_chem + 2.0 * n_star) + alpha_e * (cm * cm))
                * (inv_d * inv_d)
            )
        else:
            e2 = k_e * n_chem
            em = np.zeros(size, dtype=np.float64)
            dr_e_dn = k_e * c2
    else:
        e2 = k_e3 * (n_chem * n_chem)
        em = (
            2.0 * k_e3 * alpha_e * cm
            if reversible
            else np.zeros(size, dtype=np.float64)
        )
        dr_e_dn = 2.0 * k_e3 * c2 * n_chem

    c_n = k_c * c0
    e_n = 2.0 * dr_e_dn

    # 2x2 Schur complement when molecular iodine has a positive restoring rate
    det_2 = (
        u * (d2 + e2 + 2.0 * d0)
        + v * (d2 + e2 + 2.0 * em)
        + 2.0 * d0 * (e2 + 2.0 * em)
        + 2.0 * d2 * em
    )
    has_c2_qss = ((d2 + e2 + 2.0 * em) > 0.0) & (det_2 > 0.0)
    safe_det2 = np.where(has_c2_qss, det_2, 1.0)

    num_p_2 = (k_a * cm) * (
        k_c * n_chem * (d2 + e2 + 2.0 * em)
        + k_c * n1 * (d2 + e2 + 2.0 * d0)
        + 2.0 * d0 * (e2 + 2.0 * em)
        + 2.0 * d2 * em
    )
    num_n_2 = c_n * (
        k_b * (d2 + e2 + 2.0 * em) + (k_a * p_chem) * (d2 + e2 + 2.0 * d0)
    ) + e_n * (
        (k_b + k_a * p_chem) * d2
        + 2.0 * (k_a * p_chem) * d0
        + k_c * (k_a * p_chem * n_chem - k_b * n1)
    )
    inv_p_2 = np.where(has_c2_qss, num_p_2 / safe_det2, 0.0)
    inv_n_2 = np.where(has_c2_qss, num_n_2 / safe_det2, 0.0)

    # 1x1 c_0-QSS fallback when molecular iodine is decoupled (k_d == 0 and k_e == 0,
    # or irreversible k_d > 0 with k_e == 0 where S_2 has no c_2 dependence).
    det_1 = u + v + 2.0 * d0
    has_c0_qss = (~has_c2_qss) & (det_1 > 0.0)
    safe_det1 = np.where(has_c0_qss, det_1, 1.0)
    inv_p_1 = np.where(
        has_c0_qss,
        (k_a * cm) * (k_c * (n_chem + n1) + 2.0 * d0) / safe_det1,
        0.0,
    )
    inv_n_1 = np.where(
        has_c0_qss,
        c_n * (k_b + k_a * p_chem) / safe_det1,
        0.0,
    )

    inv_p = np.where(has_c2_qss, inv_p_2, inv_p_1)
    inv_n = np.where(has_c2_qss, inv_n_2, inv_n_1)
    return np.maximum(inv_n, 0.0), np.maximum(inv_p, 0.0)


def _nodal_electric_field_V_m(
    nodes_m: NDArray[np.float64], phi_V: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Dual-cell exact nodal electric field ``E(x) = -d(phi)/dx`` [V/m]."""
    e_node = np.empty_like(phi_V)
    e_node[0] = -(phi_V[1] - phi_V[0]) / (nodes_m[1] - nodes_m[0])
    e_node[-1] = -(phi_V[-1] - phi_V[-2]) / (nodes_m[-1] - nodes_m[-2])
    if phi_V.size > 2:
        e_node[1:-1] = -(phi_V[2:] - phi_V[:-2]) / (nodes_m[2:] - nodes_m[:-2])
    return e_node


def _layer_intervals_m(
    device: CompiledIodineDevice1D,
) -> list[tuple[str, str, float, float, float, NDArray[np.bool_]]]:
    """Return ``(name, role, thickness_m, x_start_m, x_end_m, mask)`` per electrical layer."""
    comp = device.electronic_component
    x0 = float(comp.nodes_m[0])
    cursor = x0
    out: list[tuple[str, str, float, float, float, NDArray[np.bool_]]] = []
    for layer, mask in zip(comp.parameters.layers, comp.parameters.layer_masks):
        x_end = cursor + float(layer.thickness_m)
        out.append(
            (
                layer.name,
                layer.role,
                float(layer.thickness_m),
                cursor,
                x_end,
                np.asarray(mask, dtype=np.bool_),
            )
        )
        cursor = x_end
    return out


def _face_to_node_without_cross_layer_smearing(
    face_values: NDArray[np.float64],
    nodes_m: NDArray[np.float64],
    layer_intervals: list[tuple[str, str, float, float, float, NDArray[np.bool_]]],
) -> NDArray[np.float64]:
    """Map face quantities onto nodes averaging only adjacent faces in the node's layer."""
    n_nodes = nodes_m.size
    face_mid = 0.5 * (nodes_m[:-1] + nodes_m[1:])
    node_layer = np.zeros(n_nodes, dtype=np.intp)
    face_layer = np.zeros(n_nodes - 1, dtype=np.intp)
    for k, (_, _, _, x_start, x_end, mask) in enumerate(layer_intervals):
        node_layer[mask] = k
        if k == len(layer_intervals) - 1:
            f_mask = face_mid >= x_start
        else:
            f_mask = (face_mid >= x_start) & (face_mid < x_end)
        face_layer[f_mask] = k

    nodal = np.empty(n_nodes, dtype=np.float64)
    for i in range(n_nodes):
        lk = node_layer[i]
        has_left = i > 0 and face_layer[i - 1] == lk
        has_right = i < n_nodes - 1 and face_layer[i] == lk
        if has_left and has_right:
            nodal[i] = 0.5 * (face_values[i - 1] + face_values[i])
        elif has_right:
            nodal[i] = face_values[i]
        elif has_left:
            nodal[i] = face_values[i - 1]
        else:
            nodal[i] = face_values[min(i, n_nodes - 2)]
    return nodal


def _safe_reciprocal(rate_s_1: NDArray[np.float64]) -> NDArray[np.float64]:
    with np.errstate(divide="ignore"):
        return np.where(rate_s_1 > 0.0, 1.0 / rate_s_1, np.inf)


def _safe_diffusion_length(
    diffusivity_m2_s: NDArray[np.float64], tau_s: NDArray[np.float64]
) -> NDArray[np.float64]:
    prod = np.where(
        np.isfinite(tau_s),
        diffusivity_m2_s * tau_s,
        np.where(diffusivity_m2_s > 0.0, np.inf, 0.0),
    )
    return np.sqrt(np.maximum(prod, 0.0))


def _safe_drift_length(
    mobility_m2_V_s: NDArray[np.float64],
    abs_field_V_m: NDArray[np.float64],
    tau_s: NDArray[np.float64],
) -> NDArray[np.float64]:
    vel = mobility_m2_V_s * abs_field_V_m
    return np.where(
        np.isfinite(tau_s),
        vel * tau_s,
        np.where(vel > 0.0, np.inf, 0.0),
    )


def _weighted_mean(values: NDArray[np.float64], weights: NDArray[np.float64]) -> float:
    w_sum = math.fsum(weights.tolist())
    if w_sum <= 0.0:
        return 0.0
    active = weights > 0.0
    if not np.any(active):
        return 0.0
    v_act = values[active]
    w_act = weights[active]
    if np.any(np.isinf(v_act)):
        return math.inf
    return float(math.fsum((w_act * v_act).tolist()) / w_sum)


@dataclass(frozen=True, slots=True)
class IodineRecombinationCurrents:
    """Device-integrated channel-resolved recombination currents and closure checks."""

    generation_current_A_m2: float
    radiative_current_A_m2: float
    baseline_srh_current_A_m2: float
    vacancy_srh_excess_current_A_m2: float
    total_srh_current_A_m2: float
    auger_current_A_m2: float
    additional_bulk_current_A_m2: float
    redox_electron_current_A_m2: float
    redox_hole_current_A_m2: float
    hole_vacancy_generation_current_A_m2: float
    interface_model_electron_current_A_m2: float
    interface_model_hole_current_A_m2: float
    vacancy_interface_current_A_m2: float
    vacancy_interface_currents_by_label_A_m2: dict[str, float]
    total_interface_electron_current_A_m2: float
    total_interface_hole_current_A_m2: float
    hole_contact_reaction_current_A_m2: float
    contact_minority_leakage_current_A_m2: float
    terminal_output_current_A_m2: float
    electron_continuity_balance_residual_A_m2: float
    hole_continuity_balance_residual_A_m2: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "generation_current_A_m2": _json_float(self.generation_current_A_m2),
            "radiative_current_A_m2": _json_float(self.radiative_current_A_m2),
            "baseline_srh_current_A_m2": _json_float(self.baseline_srh_current_A_m2),
            "vacancy_srh_excess_current_A_m2": _json_float(
                self.vacancy_srh_excess_current_A_m2
            ),
            "total_srh_current_A_m2": _json_float(self.total_srh_current_A_m2),
            "auger_current_A_m2": _json_float(self.auger_current_A_m2),
            "additional_bulk_current_A_m2": _json_float(
                self.additional_bulk_current_A_m2
            ),
            "redox_electron_current_A_m2": _json_float(
                self.redox_electron_current_A_m2
            ),
            "redox_hole_current_A_m2": _json_float(self.redox_hole_current_A_m2),
            "hole_vacancy_generation_current_A_m2": _json_float(
                self.hole_vacancy_generation_current_A_m2
            ),
            "interface_model_electron_current_A_m2": _json_float(
                self.interface_model_electron_current_A_m2
            ),
            "interface_model_hole_current_A_m2": _json_float(
                self.interface_model_hole_current_A_m2
            ),
            "vacancy_interface_current_A_m2": _json_float(
                self.vacancy_interface_current_A_m2
            ),
            "vacancy_interface_currents_by_label_A_m2": {
                k: _json_float(v)
                for k, v in self.vacancy_interface_currents_by_label_A_m2.items()
            },
            "total_interface_electron_current_A_m2": _json_float(
                self.total_interface_electron_current_A_m2
            ),
            "total_interface_hole_current_A_m2": _json_float(
                self.total_interface_hole_current_A_m2
            ),
            "hole_contact_reaction_current_A_m2": _json_float(
                self.hole_contact_reaction_current_A_m2
            ),
            "contact_minority_leakage_current_A_m2": _json_float(
                self.contact_minority_leakage_current_A_m2
            ),
            "terminal_output_current_A_m2": _json_float(
                self.terminal_output_current_A_m2
            ),
            "electron_continuity_balance_residual_A_m2": _json_float(
                self.electron_continuity_balance_residual_A_m2
            ),
            "hole_continuity_balance_residual_A_m2": _json_float(
                self.hole_continuity_balance_residual_A_m2
            ),
        }


@dataclass(frozen=True, slots=True)
class IodineLayerTransportSummary:
    """Layer-weighted minority-carrier lifetime, mobility, and collection ratios."""

    layer_name: str
    role: str
    thickness_m: float
    mean_electron_mobility_retention: float
    mean_hole_mobility_retention: float
    mean_effective_electron_mobility_m2_V_s: float
    mean_effective_hole_mobility_m2_V_s: float
    harmonic_mean_minority_lifetime_s: float
    min_minority_lifetime_s: float
    harmonic_mean_electron_lifetime_s: float
    harmonic_mean_hole_lifetime_s: float
    mean_diffusion_length_m: float
    effective_diffusion_length_m: float
    diffusion_length_ratio: float
    mean_drift_length_m: float
    effective_drift_length_m: float
    drift_length_ratio: float
    mean_electric_field_V_m: float
    mean_vacancy_density_m3: float | None
    mean_iodide_density_m3: float | None
    minority_hole_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer_name": self.layer_name,
            "role": self.role,
            "thickness_m": _json_float(self.thickness_m),
            "mean_electron_mobility_retention": _json_float(
                self.mean_electron_mobility_retention
            ),
            "mean_hole_mobility_retention": _json_float(
                self.mean_hole_mobility_retention
            ),
            "mean_effective_electron_mobility_m2_V_s": _json_float(
                self.mean_effective_electron_mobility_m2_V_s
            ),
            "mean_effective_hole_mobility_m2_V_s": _json_float(
                self.mean_effective_hole_mobility_m2_V_s
            ),
            "harmonic_mean_minority_lifetime_s": _json_float(
                self.harmonic_mean_minority_lifetime_s
            ),
            "min_minority_lifetime_s": _json_float(self.min_minority_lifetime_s),
            "harmonic_mean_electron_lifetime_s": _json_float(
                self.harmonic_mean_electron_lifetime_s
            ),
            "harmonic_mean_hole_lifetime_s": _json_float(
                self.harmonic_mean_hole_lifetime_s
            ),
            "mean_diffusion_length_m": _json_float(self.mean_diffusion_length_m),
            "effective_diffusion_length_m": _json_float(
                self.effective_diffusion_length_m
            ),
            "diffusion_length_ratio": _json_float(self.diffusion_length_ratio),
            "mean_drift_length_m": _json_float(self.mean_drift_length_m),
            "effective_drift_length_m": _json_float(self.effective_drift_length_m),
            "drift_length_ratio": _json_float(self.drift_length_ratio),
            "mean_electric_field_V_m": _json_float(self.mean_electric_field_V_m),
            "mean_vacancy_density_m3": _json_float(self.mean_vacancy_density_m3),
            "mean_iodide_density_m3": _json_float(self.mean_iodide_density_m3),
            "minority_hole_fraction": _json_float(self.minority_hole_fraction),
        }


@dataclass(frozen=True, slots=True)
class IodineImpedanceSummary:
    """Characteristic EIS features ``(R_DC, R_HF, C_HF, C_LF)`` from AC sweep."""

    operating_voltage_V: float
    generation_scale: float
    chem_mode: ChemResponseMode
    r_dc_ohm_m2: float
    r_hf_ohm_m2: float
    series_resistance_ohm_m2: float
    c_hf_F_m2: float | None
    c_lf_F_m2: float | None
    min_frequency_Hz: float
    min_positive_frequency_Hz: float | None
    max_frequency_Hz: float
    max_maxwell_spread_A_m2_V: float
    max_backward_error: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "operating_voltage_V": _json_float(self.operating_voltage_V),
            "generation_scale": _json_float(self.generation_scale),
            "chem_mode": self.chem_mode,
            "r_dc_ohm_m2": _json_float(self.r_dc_ohm_m2),
            "r_hf_ohm_m2": _json_float(self.r_hf_ohm_m2),
            "series_resistance_ohm_m2": _json_float(self.series_resistance_ohm_m2),
            "c_hf_F_m2": _json_float(self.c_hf_F_m2),
            "c_lf_F_m2": _json_float(self.c_lf_F_m2),
            "min_frequency_Hz": _json_float(self.min_frequency_Hz),
            "min_positive_frequency_Hz": _json_float(self.min_positive_frequency_Hz),
            "max_frequency_Hz": _json_float(self.max_frequency_Hz),
            "max_maxwell_spread_A_m2_V": _json_float(self.max_maxwell_spread_A_m2_V),
            "max_backward_error": _json_float(self.max_backward_error),
        }


@dataclass(frozen=True, slots=True)
class IodineCarrierTransportDiagnostics:
    """Spatially resolved M4a carrier-lifetime, transport-length, and current audit."""

    device_sha256: str
    voltage_V: float
    generation_scale: float
    nodes_m: Vector
    electric_field_V_m: Vector
    electron_density_m3: Vector
    hole_density_m3: Vector
    minority_is_hole: NDArray[np.bool_]
    effective_electron_diffusivity_m2_s: Vector
    effective_hole_diffusivity_m2_s: Vector
    effective_electron_mobility_m2_V_s: Vector
    effective_hole_mobility_m2_V_s: Vector
    electron_mobility_retention: Vector
    hole_mobility_retention: Vector
    effective_srh_tau_n_s: Vector
    effective_srh_tau_p_s: Vector
    inv_tau_rad_n_s_1: Vector
    inv_tau_rad_p_s_1: Vector
    inv_tau_srh_n_s_1: Vector
    inv_tau_srh_p_s_1: Vector
    inv_tau_auger_n_s_1: Vector
    inv_tau_auger_p_s_1: Vector
    inv_tau_redox_n_s_1: Vector
    inv_tau_redox_p_s_1: Vector
    inv_tau_eff_n_s_1: Vector
    inv_tau_eff_p_s_1: Vector
    inv_tau_eff_minority_s_1: Vector
    tau_eff_n_s: Vector
    tau_eff_p_s: Vector
    tau_eff_minority_s: Vector
    diffusion_length_n_m: Vector
    diffusion_length_p_m: Vector
    diffusion_length_minority_m: Vector
    drift_length_n_m: Vector
    drift_length_p_m: Vector
    drift_length_minority_m: Vector
    absorber_thickness_m: float
    diffusion_length_ratio_minority: Vector
    drift_length_ratio_minority: Vector
    absorber_summary: IodineLayerTransportSummary
    layer_summaries: dict[str, IodineLayerTransportSummary]
    vacancy_interface_velocities_m_s: dict[str, tuple[float, float]]
    recombination_currents: IodineRecombinationCurrents
    impedance_summary: IodineImpedanceSummary | None = None
    scientific_qualification: bool = False

    def to_summary_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scalar summary suitable for checkpoint manifests."""
        return {
            "schema": IODINE_DIAGNOSTICS_SCHEMA,
            "scientific_qualification": self.scientific_qualification,
            "device_sha256": self.device_sha256,
            "voltage_V": _json_float(self.voltage_V),
            "generation_scale": _json_float(self.generation_scale),
            "absorber_thickness_m": _json_float(self.absorber_thickness_m),
            "absorber_summary": self.absorber_summary.to_dict(),
            "layer_summaries": {
                name: summary.to_dict()
                for name, summary in self.layer_summaries.items()
            },
            "vacancy_interface_velocities_m_s": {
                lbl: [_json_float(sn), _json_float(sp)]
                for lbl, (sn, sp) in self.vacancy_interface_velocities_m_s.items()
            },
            "recombination_currents": self.recombination_currents.to_dict(),
            "impedance_summary": (
                None
                if self.impedance_summary is None
                else self.impedance_summary.to_dict()
            ),
        }


def summarize_iodine_impedance(
    impedance_result: IodineImpedanceResult,
    *,
    series_resistance_ohm_m2: float = 0.0,
) -> IodineImpedanceSummary:
    """Extract ``(R_DC, R_HF, C_HF, C_LF)`` summary metrics from an AC sweep."""
    rs = float(series_resistance_ohm_m2)
    if not math.isfinite(rs) or rs < 0.0:
        raise ContractError("series_resistance_ohm_m2_must_be_finite_nonnegative")
    freqs = np.asarray(impedance_result.frequencies_Hz, dtype=np.float64)
    z_arr = np.asarray(impedance_result.impedance_Ohm_m2, dtype=np.complex128)
    c_arr = np.asarray(impedance_result.apparent_capacitance_F_m2, dtype=np.float64)
    if freqs.size == 0:
        raise ContractError("impedance_result_has_no_frequencies")

    order = np.argsort(freqs)
    f_sorted = freqs[order]
    z_sorted = z_arr[order]
    c_sorted = c_arr[order]

    r_dc = float(np.real(z_sorted[0])) + rs
    r_hf = float(np.real(z_sorted[-1])) + rs
    pos_mask = f_sorted > 0.0
    if np.any(pos_mask):
        pos_idx = np.flatnonzero(pos_mask)
        min_pos_f: float | None = float(f_sorted[pos_idx[0]])
        c_lf: float | None = float(c_sorted[pos_idx[0]])
        c_hf: float | None = float(c_sorted[pos_idx[-1]])
    else:
        min_pos_f = None
        c_lf = None
        c_hf = None

    return IodineImpedanceSummary(
        operating_voltage_V=impedance_result.operating_voltage_V,
        generation_scale=impedance_result.generation_scale,
        chem_mode=impedance_result.chem_mode,
        r_dc_ohm_m2=r_dc,
        r_hf_ohm_m2=r_hf,
        series_resistance_ohm_m2=rs,
        c_hf_F_m2=c_hf,
        c_lf_F_m2=c_lf,
        min_frequency_Hz=float(f_sorted[0]),
        min_positive_frequency_Hz=min_pos_f,
        max_frequency_Hz=float(f_sorted[-1]),
        max_maxwell_spread_A_m2_V=impedance_result.max_maxwell_spread_A_m2_V,
        max_backward_error=impedance_result.max_backward_error,
    )


def _summarize_region(
    *,
    name: str,
    role: str,
    thickness_m: float,
    mask: NDArray[np.bool_],
    weights_m: NDArray[np.float64],
    chem_mask_on_nodes: NDArray[np.bool_],
    cv_on_nodes: NDArray[np.float64],
    cm_on_nodes: NDArray[np.float64],
    lam_e: NDArray[np.float64],
    lam_h: NDArray[np.float64],
    mu_e: NDArray[np.float64],
    mu_h: NDArray[np.float64],
    d_min: NDArray[np.float64],
    mu_min: NDArray[np.float64],
    abs_field: NDArray[np.float64],
    inv_tau_n: NDArray[np.float64],
    inv_tau_p: NDArray[np.float64],
    inv_tau_min: NDArray[np.float64],
    tau_min: NDArray[np.float64],
    l_d_min: NDArray[np.float64],
    l_drift_min: NDArray[np.float64],
    minority_is_hole: NDArray[np.bool_],
) -> IodineLayerTransportSummary:
    w = np.where(mask, weights_m, 0.0)
    mean_lam_e = _weighted_mean(lam_e, w)
    mean_lam_h = _weighted_mean(lam_h, w)
    mean_mu_e = _weighted_mean(mu_e, w)
    mean_mu_h = _weighted_mean(mu_h, w)
    mean_inv_n = _weighted_mean(inv_tau_n, w)
    mean_inv_p = _weighted_mean(inv_tau_p, w)
    mean_inv_min = _weighted_mean(inv_tau_min, w)
    tau_harm_n = 1.0 / mean_inv_n if mean_inv_n > 0.0 else math.inf
    tau_harm_p = 1.0 / mean_inv_p if mean_inv_p > 0.0 else math.inf
    tau_harm_min = 1.0 / mean_inv_min if mean_inv_min > 0.0 else math.inf
    min_tau = float(np.min(tau_min[mask])) if np.any(mask) else math.inf

    mean_d_min = _weighted_mean(d_min, w)
    mean_v_drift = _weighted_mean(mu_min * abs_field, w)
    eff_ld = (
        math.sqrt(mean_d_min * tau_harm_min)
        if math.isfinite(tau_harm_min)
        else (math.inf if mean_d_min > 0.0 else 0.0)
    )
    eff_ldrift = (
        mean_v_drift * tau_harm_min
        if math.isfinite(tau_harm_min)
        else (math.inf if mean_v_drift > 0.0 else 0.0)
    )
    mean_ld = _weighted_mean(l_d_min, w)
    mean_ldrift = _weighted_mean(l_drift_min, w)
    d_safe = max(float(thickness_m), 1.0e-30)

    w_chem = np.where(mask & chem_mask_on_nodes, weights_m, 0.0)
    if math.fsum(w_chem.tolist()) > 0.0:
        mean_cv: float | None = _weighted_mean(cv_on_nodes, w_chem)
        mean_cm: float | None = _weighted_mean(cm_on_nodes, w_chem)
    else:
        mean_cv = None
        mean_cm = None

    return IodineLayerTransportSummary(
        layer_name=name,
        role=role,
        thickness_m=float(thickness_m),
        mean_electron_mobility_retention=mean_lam_e,
        mean_hole_mobility_retention=mean_lam_h,
        mean_effective_electron_mobility_m2_V_s=mean_mu_e,
        mean_effective_hole_mobility_m2_V_s=mean_mu_h,
        harmonic_mean_minority_lifetime_s=tau_harm_min,
        min_minority_lifetime_s=min_tau,
        harmonic_mean_electron_lifetime_s=tau_harm_n,
        harmonic_mean_hole_lifetime_s=tau_harm_p,
        mean_diffusion_length_m=mean_ld,
        effective_diffusion_length_m=eff_ld,
        diffusion_length_ratio=eff_ld / d_safe,
        mean_drift_length_m=mean_ldrift,
        effective_drift_length_m=eff_ldrift,
        drift_length_ratio=eff_ldrift / d_safe,
        mean_electric_field_V_m=_weighted_mean(abs_field, w),
        mean_vacancy_density_m3=mean_cv,
        mean_iodide_density_m3=mean_cm,
        minority_hole_fraction=_weighted_mean(minority_is_hole.astype(np.float64), w),
    )


def diagnose_iodine_carrier_transport(
    device: CompiledIodineDevice1D,
    state: IodineState1D,
    *,
    generation_scale: float = 0.0,
    impedance_result: IodineImpedanceResult | None = None,
    series_resistance_ohm_m2: float = 0.0,
    binding: IodineSystem | None = None,
) -> IodineCarrierTransportDiagnostics:
    """Compute M4a spatially resolved carrier-lifetime, transport-length, and current audit."""
    if state.device_sha256 != device.identity:
        raise ContractError("diagnostics_state_device_mismatch")
    g_scale = float(generation_scale)
    if not math.isfinite(g_scale) or g_scale < 0.0:
        raise ContractError("generation_scale_must_be_finite_nonnegative")

    comp = device.electronic_component
    n_count = device.node_count
    nodes_m = comp.nodes_m
    w_elec = comp.geometry.cell_measures_m
    w_chem = device.chem_geometry.cell_measures_m
    idx = device.chem_node_indices
    ratio = device.chem_weight_ratio
    vt = comp.thermal_voltage_V

    phi = state.electronic_state.potential_V
    n = state.electronic_state.electron_density_m3
    p = state.electronic_state.hole_density_m3
    cm = state.iodide_density_m3
    c0 = state.iodine_atom_density_m3
    c2 = state.iodine_molecule_density_m3
    cv = (
        state.iodide_vacancy_density_m3
        if state.iodide_vacancy_density_m3 is not None
        else device.compensating_donor_m3
    )

    e_field = _nodal_electric_field_V_m(nodes_m, phi)
    abs_e = np.abs(e_field)
    layer_intervals = _layer_intervals_m(device)

    # Effective face/nodal mobility retention and diffusivity (M3 + optional field transport)
    if device.has_vacancy_mobility_coupling:
        assert device.vacancy_coupling is not None
        lam_e_faces, lam_h_faces = device.vacancy_coupling.mobility_retention_factors(
            cm, cv
        )
    else:
        lam_e_faces = np.ones(n_count - 1, dtype=np.float64)
        lam_h_faces = np.ones(n_count - 1, dtype=np.float64)

    if comp.field_transport is not None:
        ft = comp.field_transport.evaluate(phi)
        ft_ratio_e = ft.electron_diffusivity_m2_s / comp.electron_diffusivity_faces_m2_s
        ft_ratio_h = ft.hole_diffusivity_m2_s / comp.hole_diffusivity_faces_m2_s
    else:
        ft_ratio_e = np.ones(n_count - 1, dtype=np.float64)
        ft_ratio_h = np.ones(n_count - 1, dtype=np.float64)

    lam_e_node = _face_to_node_without_cross_layer_smearing(
        np.asarray(lam_e_faces, dtype=np.float64), nodes_m, layer_intervals
    )
    lam_h_node = _face_to_node_without_cross_layer_smearing(
        np.asarray(lam_h_faces, dtype=np.float64), nodes_m, layer_intervals
    )
    ft_e_node = _face_to_node_without_cross_layer_smearing(
        np.asarray(ft_ratio_e, dtype=np.float64), nodes_m, layer_intervals
    )
    ft_h_node = _face_to_node_without_cross_layer_smearing(
        np.asarray(ft_ratio_h, dtype=np.float64), nodes_m, layer_intervals
    )

    d_e_eff = comp.parameters.electron_diffusivity_m2_s * lam_e_node * ft_e_node
    d_h_eff = comp.parameters.hole_diffusivity_m2_s * lam_h_node * ft_h_node
    mu_e_eff = d_e_eff / vt
    mu_h_eff = d_h_eff / vt

    # Bulk recombination channels (radiative, baseline SRH, Auger, optional extra)
    bulk_eval = comp.recombination.evaluate(n, p, derivatives=True)
    assert (
        bulk_eval.radiative.d_rate_dn is not None
        and bulk_eval.radiative.d_rate_dp is not None
        and bulk_eval.srh.d_rate_dn is not None
        and bulk_eval.srh.d_rate_dp is not None
        and bulk_eval.auger.d_rate_dn is not None
        and bulk_eval.auger.d_rate_dp is not None
    )
    r_rad = np.asarray(bulk_eval.radiative.rate, dtype=np.float64)
    inv_tau_rad_n = np.maximum(
        np.asarray(bulk_eval.radiative.d_rate_dn, dtype=np.float64), 0.0
    )
    inv_tau_rad_p = np.maximum(
        np.asarray(bulk_eval.radiative.d_rate_dp, dtype=np.float64), 0.0
    )

    r_srh_0 = np.asarray(bulk_eval.srh.rate, dtype=np.float64)
    inv_tau_srh_n = np.maximum(
        np.asarray(bulk_eval.srh.d_rate_dn, dtype=np.float64), 0.0
    ).copy()
    inv_tau_srh_p = np.maximum(
        np.asarray(bulk_eval.srh.d_rate_dp, dtype=np.float64), 0.0
    ).copy()
    eff_srh_tau_n = np.array(
        comp.recombination.coefficients.tau_n_s, dtype=np.float64, copy=True
    )
    eff_srh_tau_p = np.array(
        comp.recombination.coefficients.tau_p_s, dtype=np.float64, copy=True
    )
    r_srh_vac_excess_nodes: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)

    if device.has_vacancy_srh_coupling:
        assert device.vacancy_coupling is not None
        delta_r_srh, d_eff_dn, d_eff_dp, tau_n_c, tau_p_c = (
            _bulk_vacancy_srh_delta_and_eff_partials(
                device.vacancy_coupling, n[idx], p[idx], cv
            )
        )
        r_srh_vac_excess_nodes[idx] = ratio * delta_r_srh
        # Exact embedded convex combination (1 - r_j)*dR_0 + r_j*dR_eff >= 0
        inv_tau_srh_n[idx] = (1.0 - ratio) * inv_tau_srh_n[idx] + ratio * d_eff_dn
        inv_tau_srh_p[idx] = (1.0 - ratio) * inv_tau_srh_p[idx] + ratio * d_eff_dp
        eff_srh_tau_n[idx] = np.asarray(tau_n_c, dtype=np.float64)
        eff_srh_tau_p[idx] = np.asarray(tau_p_c, dtype=np.float64)

    r_srh_total = r_srh_0 + r_srh_vac_excess_nodes

    r_auger = np.asarray(bulk_eval.auger.rate, dtype=np.float64)
    inv_tau_auger_n = np.maximum(
        np.asarray(bulk_eval.auger.d_rate_dn, dtype=np.float64), 0.0
    )
    inv_tau_auger_p = np.maximum(
        np.asarray(bulk_eval.auger.d_rate_dp, dtype=np.float64), 0.0
    )

    if comp.additional_recombination is not None:
        add_eval = comp.additional_recombination.evaluate(n, p)
        r_other = np.asarray(add_eval.rate, dtype=np.float64)
        inv_tau_other_n = (
            np.maximum(np.asarray(add_eval.d_rate_dn, dtype=np.float64), 0.0)
            if add_eval.d_rate_dn is not None
            else np.zeros(n_count, dtype=np.float64)
        )
        inv_tau_other_p = (
            np.maximum(np.asarray(add_eval.d_rate_dp, dtype=np.float64), 0.0)
            if add_eval.d_rate_dp is not None
            else np.zeros(n_count, dtype=np.float64)
        )
    else:
        r_other = np.zeros(n_count, dtype=np.float64)
        inv_tau_other_n = np.zeros(n_count, dtype=np.float64)
        inv_tau_other_p = np.zeros(n_count, dtype=np.float64)

    # Iodine redox kinetics (exact instantaneous rates + QSS differential inverse lifetimes)
    rxn_base = evaluate_iodine_kinetics(
        n[idx], p[idx], cm, c0, c2, device.kinetics, derivatives=False
    )
    r_redox_n_nodes: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    r_redox_p_nodes: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    r_redox_n_nodes[idx] = ratio * (-rxn_base.sources_m3_s[0])
    r_redox_p_nodes[idx] = ratio * (-rxn_base.sources_m3_s[1])

    r_rg_nodes: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    if device.has_dynamic_vacancy_generation:
        vac_rxn = evaluate_vacancy_generation_channels(
            n[idx], p[idx], cm, c0, cv, device.kinetics, derivatives=False
        )
        r_rg_nodes[idx] = ratio * (-vac_rxn.sources_m3_s[1])

    inv_redox_n_c, inv_redox_p_c = _qss_redox_inverse_lifetimes(
        n[idx], p[idx], cm, c0, c2, device.kinetics
    )
    inv_tau_redox_n: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    inv_tau_redox_p: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    inv_tau_redox_n[idx] = ratio * inv_redox_n_c
    inv_tau_redox_p[idx] = ratio * inv_redox_p_c

    inv_tau_eff_n = (
        inv_tau_rad_n
        + inv_tau_srh_n
        + inv_tau_auger_n
        + inv_tau_redox_n
        + inv_tau_other_n
    )
    inv_tau_eff_p = (
        inv_tau_rad_p
        + inv_tau_srh_p
        + inv_tau_auger_p
        + inv_tau_redox_p
        + inv_tau_other_p
    )
    tau_eff_n = _safe_reciprocal(inv_tau_eff_n)
    tau_eff_p = _safe_reciprocal(inv_tau_eff_p)

    minority_is_hole = p <= n
    inv_tau_eff_min = np.where(minority_is_hole, inv_tau_eff_p, inv_tau_eff_n)
    tau_eff_min = np.where(minority_is_hole, tau_eff_p, tau_eff_n)

    l_d_n = _safe_diffusion_length(d_e_eff, tau_eff_n)
    l_d_p = _safe_diffusion_length(d_h_eff, tau_eff_p)
    l_d_min = np.where(minority_is_hole, l_d_p, l_d_n)

    l_drift_n = _safe_drift_length(mu_e_eff, abs_e, tau_eff_n)
    l_drift_p = _safe_drift_length(mu_h_eff, abs_e, tau_eff_p)
    l_drift_min = np.where(minority_is_hole, l_drift_p, l_drift_n)

    # Interface recombination currents (electronic interface_model + M3 vacancy_interface_srh)
    if comp.interface_model is not None and comp.interface_model.has_carrier_port:
        if_eval = comp.interface_model.evaluate_state(
            comp, state.electronic_state.u, phi, n, p, derivatives=False
        )
        j_if_model_n = float(Q * math.fsum((-if_eval.e_port_val).tolist()))
        j_if_model_p = float(Q * math.fsum((-if_eval.h_port_val).tolist()))
    else:
        j_if_model_n = 0.0
        j_if_model_p = 0.0

    vac_if_vels: dict[str, tuple[float, float]] = {}
    vac_if_currents: dict[str, float] = {}
    j_vac_if_total = 0.0
    j_vac_if_interior = 0.0
    if device.has_vacancy_interface_srh_coupling:
        vc = device.vacancy_coupling
        assert (
            vc is not None
            and vc.interface_elec_nodes is not None
            and vc.interface_chem_nodes is not None
            and vc.interface_ni_sq_m6 is not None
            and vc.interface_n1_m3 is not None
            and vc.interface_p1_m3 is not None
        )
        sn_eff, sp_eff = vc.effective_interface_velocities_m_s(cv)
        e_if = vc.interface_elec_nodes
        r_if_arr, _, _ = _rate_form_srh_value_and_carrier_partials(
            n[e_if],
            p[e_if],
            vc.interface_ni_sq_m6,
            np.asarray(sn_eff, dtype=np.float64),
            np.asarray(sp_eff, dtype=np.float64),
            vc.interface_n1_m3,
            vc.interface_p1_m3,
        )
        for k, lbl in enumerate(vc.interface_labels):
            j_k = float(Q * r_if_arr[k])
            vac_if_vels[lbl] = (float(sn_eff[k]), float(sp_eff[k]))
            vac_if_currents[lbl] = j_k
            j_vac_if_total += j_k
            if 1 <= int(e_if[k]) <= n_count - 2:
                j_vac_if_interior += j_k

    # Carrier fluxes and boundary chemical hole oxidation via assembled problem
    sys_bind = (
        iodine_system(device, constrained_steady=False) if binding is None else binding
    )
    prob = AssembledIodine1DProblem(
        device=device,
        voltage_V=state.voltage_V,
        generation_scale=g_scale,
        binding=sys_bind,
    )
    c_fluxes = prob.carrier_fluxes(state.u)
    b_rates = prob.boundary_rates_m2_s(state.u)

    j_hole_ct_total = 0.0
    j_hole_ct_interior = 0.0
    for bspec, rate_key in (
        (device.left_boundary, "contact_oxidation_left_m2_s"),
        (device.right_boundary, "contact_oxidation_right_m2_s"),
    ):
        if (
            bspec.contact_reaction_mode
            in ("hole_oxidation_to_I0", "immobilized_product_sheet")
            and bspec.contact_oxidation_rate_m4_s > 0.0
        ):
            j_ct = float(Q * b_rates[rate_key])
            j_hole_ct_total += j_ct
            if 1 <= bspec.elec_node <= n_count - 2:
                j_hole_ct_interior += j_ct

    # Channel-resolved integrated currents [A/m^2]
    g_profile = g_scale * comp.generation.source_m3_s
    j_gen = float(Q * math.fsum((w_elec * g_profile).tolist()))
    j_rad = float(Q * math.fsum((w_elec * r_rad).tolist()))
    j_srh_0 = float(Q * math.fsum((w_elec * r_srh_0).tolist()))
    j_srh_vac = float(Q * math.fsum((w_elec * r_srh_vac_excess_nodes).tolist()))
    j_srh_tot = j_srh_0 + j_srh_vac
    j_auger = float(Q * math.fsum((w_elec * r_auger).tolist()))
    j_other = float(Q * math.fsum((w_elec * r_other).tolist()))
    j_redox_n = float(Q * math.fsum((w_chem * (-rxn_base.sources_m3_s[0])).tolist()))
    j_redox_p = float(Q * math.fsum((w_chem * (-rxn_base.sources_m3_s[1])).tolist()))
    j_rg = float(Q * math.fsum((w_elec * r_rg_nodes).tolist()))

    # Exact interior finite-volume continuity balance residuals on nodes 1..N-2
    w_int = w_elec[1:-1]
    j_gen_int = float(Q * math.fsum((w_int * g_profile[1:-1]).tolist()))
    r_tot_n_int = (
        r_rad[1:-1]
        + r_srh_total[1:-1]
        + r_auger[1:-1]
        + r_other[1:-1]
        + r_redox_n_nodes[1:-1]
    )
    r_tot_p_int = (
        r_rad[1:-1]
        + r_srh_total[1:-1]
        + r_auger[1:-1]
        + r_other[1:-1]
        + r_redox_p_nodes[1:-1]
        + r_rg_nodes[1:-1]
    )
    j_rec_n_int = (
        float(Q * math.fsum((w_int * r_tot_n_int).tolist()))
        + j_if_model_n
        + j_vac_if_interior
    )
    j_rec_p_int = (
        float(Q * math.fsum((w_int * r_tot_p_int).tolist()))
        + j_if_model_p
        + j_vac_if_interior
        + j_hole_ct_interior
    )
    dq_n = float(Q * (c_fluxes.electron.flux[-1] - c_fluxes.electron.flux[0]))
    dq_p = float(Q * (c_fluxes.hole.flux[-1] - c_fluxes.hole.flux[0]))
    res_e_balance = dq_n - (j_gen_int - j_rec_n_int)
    res_h_balance = dq_p - (j_gen_int - j_rec_p_int)

    pol = float(comp.voltage_polarity)
    j_term_out = float(-pol * prob.steady_current_density_A_m2(state.u))
    if pol > 0.0:
        j_contact_leak = float(
            Q * (-c_fluxes.electron.flux[0] + c_fluxes.hole.flux[-1])
        )
    else:
        j_contact_leak = float(
            Q * (-c_fluxes.hole.flux[0] + c_fluxes.electron.flux[-1])
        )

    recomb_currents = IodineRecombinationCurrents(
        generation_current_A_m2=j_gen,
        radiative_current_A_m2=j_rad,
        baseline_srh_current_A_m2=j_srh_0,
        vacancy_srh_excess_current_A_m2=j_srh_vac,
        total_srh_current_A_m2=j_srh_tot,
        auger_current_A_m2=j_auger,
        additional_bulk_current_A_m2=j_other,
        redox_electron_current_A_m2=j_redox_n,
        redox_hole_current_A_m2=j_redox_p,
        hole_vacancy_generation_current_A_m2=j_rg,
        interface_model_electron_current_A_m2=j_if_model_n,
        interface_model_hole_current_A_m2=j_if_model_p,
        vacancy_interface_current_A_m2=j_vac_if_total,
        vacancy_interface_currents_by_label_A_m2=vac_if_currents,
        total_interface_electron_current_A_m2=j_if_model_n + j_vac_if_total,
        total_interface_hole_current_A_m2=j_if_model_p + j_vac_if_total,
        hole_contact_reaction_current_A_m2=j_hole_ct_total,
        contact_minority_leakage_current_A_m2=j_contact_leak,
        terminal_output_current_A_m2=j_term_out,
        electron_continuity_balance_residual_A_m2=res_e_balance,
        hole_continuity_balance_residual_A_m2=res_h_balance,
    )

    # Layer-interior geometric overlap weights & per-layer / absorber summaries
    cell_faces = comp.geometry.cell_faces_m
    chem_mask_nodes: NDArray[np.bool_] = np.zeros(n_count, dtype=np.bool_)
    chem_mask_nodes[idx] = True
    cv_nodes: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    cm_nodes: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    cv_nodes[idx] = cv
    cm_nodes[idx] = cm

    d_min = np.where(minority_is_hole, d_h_eff, d_e_eff)
    mu_min = np.where(minority_is_hole, mu_h_eff, mu_e_eff)

    layer_summaries: dict[str, IodineLayerTransportSummary] = {}
    abs_mask: NDArray[np.bool_] = np.zeros(n_count, dtype=np.bool_)
    abs_weights: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
    abs_thickness = 0.0
    abs_names: list[str] = []

    for lyr_name, lyr_role, lyr_thick, x_start, x_end, lyr_mask in layer_intervals:
        overlap = np.maximum(
            0.0, np.minimum(cell_faces[1:], x_end) - np.maximum(cell_faces[:-1], x_start)
        )
        summary = _summarize_region(
            name=lyr_name,
            role=lyr_role,
            thickness_m=lyr_thick,
            mask=lyr_mask,
            weights_m=overlap,
            chem_mask_on_nodes=chem_mask_nodes,
            cv_on_nodes=cv_nodes,
            cm_on_nodes=cm_nodes,
            lam_e=lam_e_node,
            lam_h=lam_h_node,
            mu_e=mu_e_eff,
            mu_h=mu_h_eff,
            d_min=d_min,
            mu_min=mu_min,
            abs_field=abs_e,
            inv_tau_n=inv_tau_eff_n,
            inv_tau_p=inv_tau_eff_p,
            inv_tau_min=inv_tau_eff_min,
            tau_min=tau_eff_min,
            l_d_min=l_d_min,
            l_drift_min=l_drift_min,
            minority_is_hole=minority_is_hole,
        )
        layer_summaries[lyr_name] = summary
        if lyr_role.lower() == "absorber":
            abs_mask |= lyr_mask
            abs_weights += np.where(lyr_mask, overlap, 0.0)
            abs_thickness += lyr_thick
            abs_names.append(lyr_name)

    if abs_thickness > 0.0 and len(abs_names) == 1:
        absorber_summary = layer_summaries[abs_names[0]]
    elif abs_thickness > 0.0:
        absorber_summary = _summarize_region(
            name="+".join(abs_names),
            role="absorber",
            thickness_m=abs_thickness,
            mask=abs_mask,
            weights_m=abs_weights,
            chem_mask_on_nodes=chem_mask_nodes,
            cv_on_nodes=cv_nodes,
            cm_on_nodes=cm_nodes,
            lam_e=lam_e_node,
            lam_h=lam_h_node,
            mu_e=mu_e_eff,
            mu_h=mu_h_eff,
            d_min=d_min,
            mu_min=mu_min,
            abs_field=abs_e,
            inv_tau_n=inv_tau_eff_n,
            inv_tau_p=inv_tau_eff_p,
            inv_tau_min=inv_tau_eff_min,
            tau_min=tau_eff_min,
            l_d_min=l_d_min,
            l_drift_min=l_drift_min,
            minority_is_hole=minority_is_hole,
        )
    else:
        abs_thickness = float(device.chem_geometry.extent_m)
        fallback_w: NDArray[np.float64] = np.zeros(n_count, dtype=np.float64)
        fallback_w[idx] = w_chem
        absorber_summary = _summarize_region(
            name="chem_domain",
            role="chem_domain",
            thickness_m=abs_thickness,
            mask=chem_mask_nodes,
            weights_m=fallback_w,
            chem_mask_on_nodes=chem_mask_nodes,
            cv_on_nodes=cv_nodes,
            cm_on_nodes=cm_nodes,
            lam_e=lam_e_node,
            lam_h=lam_h_node,
            mu_e=mu_e_eff,
            mu_h=mu_h_eff,
            d_min=d_min,
            mu_min=mu_min,
            abs_field=abs_e,
            inv_tau_n=inv_tau_eff_n,
            inv_tau_p=inv_tau_eff_p,
            inv_tau_min=inv_tau_eff_min,
            tau_min=tau_eff_min,
            l_d_min=l_d_min,
            l_drift_min=l_drift_min,
            minority_is_hole=minority_is_hole,
        )

    imp_summary = (
        None
        if impedance_result is None
        else summarize_iodine_impedance(
            impedance_result,
            series_resistance_ohm_m2=series_resistance_ohm_m2,
        )
    )

    d_abs_safe = max(abs_thickness, 1.0e-30)
    return IodineCarrierTransportDiagnostics(
        device_sha256=device.identity,
        voltage_V=state.voltage_V,
        generation_scale=g_scale,
        nodes_m=frozen_array(nodes_m),
        electric_field_V_m=frozen_array(e_field),
        electron_density_m3=frozen_array(n),
        hole_density_m3=frozen_array(p),
        minority_is_hole=_frozen_bool_array(minority_is_hole),
        effective_electron_diffusivity_m2_s=frozen_array(d_e_eff),
        effective_hole_diffusivity_m2_s=frozen_array(d_h_eff),
        effective_electron_mobility_m2_V_s=frozen_array(mu_e_eff),
        effective_hole_mobility_m2_V_s=frozen_array(mu_h_eff),
        electron_mobility_retention=frozen_array(lam_e_node),
        hole_mobility_retention=frozen_array(lam_h_node),
        effective_srh_tau_n_s=frozen_array(eff_srh_tau_n),
        effective_srh_tau_p_s=frozen_array(eff_srh_tau_p),
        inv_tau_rad_n_s_1=frozen_array(inv_tau_rad_n),
        inv_tau_rad_p_s_1=frozen_array(inv_tau_rad_p),
        inv_tau_srh_n_s_1=frozen_array(inv_tau_srh_n),
        inv_tau_srh_p_s_1=frozen_array(inv_tau_srh_p),
        inv_tau_auger_n_s_1=frozen_array(inv_tau_auger_n),
        inv_tau_auger_p_s_1=frozen_array(inv_tau_auger_p),
        inv_tau_redox_n_s_1=frozen_array(inv_tau_redox_n),
        inv_tau_redox_p_s_1=frozen_array(inv_tau_redox_p),
        inv_tau_eff_n_s_1=frozen_array(inv_tau_eff_n),
        inv_tau_eff_p_s_1=frozen_array(inv_tau_eff_p),
        inv_tau_eff_minority_s_1=frozen_array(inv_tau_eff_min),
        tau_eff_n_s=frozen_array(tau_eff_n),
        tau_eff_p_s=frozen_array(tau_eff_p),
        tau_eff_minority_s=frozen_array(tau_eff_min),
        diffusion_length_n_m=frozen_array(l_d_n),
        diffusion_length_p_m=frozen_array(l_d_p),
        diffusion_length_minority_m=frozen_array(l_d_min),
        drift_length_n_m=frozen_array(l_drift_n),
        drift_length_p_m=frozen_array(l_drift_p),
        drift_length_minority_m=frozen_array(l_drift_min),
        absorber_thickness_m=abs_thickness,
        diffusion_length_ratio_minority=frozen_array(l_d_min / d_abs_safe),
        drift_length_ratio_minority=frozen_array(l_drift_min / d_abs_safe),
        absorber_summary=absorber_summary,
        layer_summaries=layer_summaries,
        vacancy_interface_velocities_m_s=vac_if_vels,
        recombination_currents=recomb_currents,
        impedance_summary=imp_summary,
        scientific_qualification=False,
    )
