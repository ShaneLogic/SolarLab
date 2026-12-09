"""Composable 1D assembly terms for mobile iodide vacancies ``V_I^+`` (M1+).

Strictly honors SolarLab's assembly architecture and engineering constraints:
- All vacancy space-charge, physical storage, Scharfetter-Gummel drift-diffusion,
  and steady-state inventory/profile constraint ``Term`` implementations live
  here rather than inflating :mod:`solarlab.equations.assembly.iodine_1d`.
- Terms bind only to standard :class:`~solarlab.equations.assembly.layout.SystemLayout`
  block/field names (``"potential"``, ``"iodide_vacancy"``, ``"potential_V"``,
  ``"mass:iodide_vacancy"``) and explicit immutable physical arrays, with zero
  private coupling to ``CompiledIodineDevice1D`` internals.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Final, cast

import numpy as np
from numpy.typing import NDArray

from solarlab.contracts import Vector, frozen_array
from solarlab.contracts.units import (
    AREA,
    COULOMB,
    ELEMENTARY_CHARGE_C,
    PARTICLE,
    SECOND,
    VOLUME,
    Unit,
)
from solarlab.equations.assembly.classical_1d import CarrierTransport
from solarlab.equations.assembly.terms import (
    CELL_SOURCE,
    CHAIN_DIVERGENCE,
    CONSTRAINT,
    FACE_FLUX,
    PORT_FLUX,
    STORAGE,
    Contribution,
    EvaluationState,
    FaceValue,
    LocalValue,
    ReductionValue,
    TermValue,
)
from solarlab.physics.chemistry import SpeciesCoordinateMap, species_sg_face_flux
from solarlab.physics.transport.electrochemical_flux import (
    CarrierFaceFlux,
    CarrierFaceFluxes,
)

__all__ = [
    "IODIDE_VACANCY",
    "VACANCY_INTERFACE_PORT",
    "VACANCY_MASS_FIELD",
    "IodineNetStoichiometryTerm",
    "IodineVacancyChemReactionTerm",
    "IodineVacancyHoleReactionTerm",
    "IodineVacancyInventoryTerm",
    "IodineVacancyProfileTerm",
    "IodineVacancySpaceChargeTerm",
    "IodineVacancyStorageTerm",
    "IodineVacancyTransportTerm",
    "VacancyCoupledCarrierTransportTerm",
    "VacancyCoupledInterfaceRecombinationTerm",
    "VacancyCoupledSRHTerm",
]

Q = ELEMENTARY_CHARGE_C
NODES: Final = "nodes"
CHEM_NODES: Final = "chem"
POTENTIAL: Final = "potential"
ELECTRON: Final = "electron"
HOLE: Final = "hole"
IODIDE: Final = "iodide"
IODINE_ATOM: Final = "iodine_atom"
IODINE_MOLECULE: Final = "iodine_molecule"
IODIDE_VACANCY: Final = "iodide_vacancy"
VACANCY_MASS_FIELD: Final = "mass:iodide_vacancy"
VACANCY_INTERFACE_PORT: Final = "vacancy_interfaces"

CHARGE_UNIT = COULOMB / VOLUME
FLUX_UNIT = PARTICLE / (AREA * SECOND)
SOURCE_UNIT = PARTICLE / (VOLUME * SECOND)
DENSITY_UNIT = PARTICLE / VOLUME
TERM_SCHEMA = "solarlab.iodine_vacancy.terms.v1"


def _identity(*parts: object) -> str:
    return sha256(
        json.dumps((TERM_SCHEMA, *parts), separators=(",", ":")).encode()
    ).hexdigest()


@dataclass(frozen=True)
class IodineVacancySpaceChargeTerm:
    """Positive mobile iodide-vacancy space charge ``+q c_V`` on ``potential``."""

    node_count: int
    chem_node_indices: NDArray[np.intp]
    binding_identity: str
    id: str = "potential.iodide_vacancy_space_charge"
    kind: str = CELL_SOURCE
    support: str = NODES
    equations: tuple[str, ...] = (POTENTIAL,)
    dependencies: tuple[str, ...] = (IODIDE_VACANCY,)
    unit: Unit = CHARGE_UNIT
    port: str | None = None

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        idx = self.chem_node_indices
        ratio = state.embedding_ratio(CHEM_NODES)
        cv = state.field(IODIDE_VACANCY)
        rho_vac: NDArray[np.float64] = np.zeros(self.node_count, dtype=np.float64)
        rho_vac[idx] = Q * ratio * cv
        if not derivatives:
            return {POTENTIAL: LocalValue(rho_vac)}
        d_vac: NDArray[np.float64] = np.zeros(self.node_count, dtype=np.float64)
        d_vac[idx] = Q * ratio * state.field(VACANCY_MASS_FIELD)
        return {POTENTIAL: LocalValue(rho_vac, {IODIDE_VACANCY: d_vac})}


@dataclass(frozen=True)
class IodineVacancyStorageTerm:
    """Physical storage ``c_V`` and subtraction-free BDF secants on ``chem``."""

    vacancy_map: SpeciesCoordinateMap
    binding_identity: str
    id: str = "chem.storage.iodide_vacancy"
    kind: str = STORAGE
    support: str = CHEM_NODES
    equations: tuple[str, ...] = (IODIDE_VACANCY,)
    dependencies: tuple[str, ...] = (IODIDE_VACANCY,)
    unit: Unit = DENSITY_UNIT
    port: str | None = None

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity, self.vacancy_map.identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        dens = state.field(IODIDE_VACANCY)
        if not derivatives:
            return {IODIDE_VACANCY: LocalValue(dens)}
        return {
            IODIDE_VACANCY: LocalValue(
                dens, {IODIDE_VACANCY: state.field(VACANCY_MASS_FIELD)}
            )
        }

    def increment(
        self, state: EvaluationState, previous: EvaluationState
    ) -> Mapping[str, Contribution]:
        return {
            IODIDE_VACANCY: self.vacancy_map.secant_increment_m3(
                state.block(IODIDE_VACANCY), previous.block(IODIDE_VACANCY)
            )
        }


@dataclass(frozen=True)
class IodineVacancyTransportTerm:
    """Scharfetter-Gummel drift-diffusion of positively charged ``V_I^+`` (z = +1)."""

    chem_node_indices: NDArray[np.intp]
    face_widths_m: Vector
    diffusivity_faces_m2_s: Vector
    log_partition_faces: Vector
    thermal_voltage_V: float
    binding_identity: str
    site_limit_m3: Vector | None = None
    steric_diffusion_only: bool = True
    id: str = "chem.transport.iodide_vacancy"
    kind: str = FACE_FLUX
    support: str = CHEM_NODES
    equations: tuple[str, ...] = (IODIDE_VACANCY,)
    dependencies: tuple[str, ...] = (POTENTIAL, IODIDE_VACANCY)
    unit: Unit = FLUX_UNIT
    port: str | None = None
    divergence: str = CHAIN_DIVERGENCE

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def flux_evaluation(
        self, state: EvaluationState, *, derivatives: bool
    ) -> tuple[Vector, dict[str, Contribution], dict[str, Contribution]]:
        phi = state.field("potential_V")[self.chem_node_indices]
        dens = state.field(IODIDE_VACANCY)
        mass = state.field(VACANCY_MASS_FIELD)
        ev = species_sg_face_flux(
            phi,
            dens,
            self.face_widths_m,
            self.diffusivity_faces_m2_s,
            self.thermal_voltage_V,
            charge_number=+1,
            log_partition_step=self.log_partition_faces,
            steric_site_limit_m3=self.site_limit_m3,
            steric_diffusion_only=self.steric_diffusion_only,
            derivatives=derivatives,
        )
        if not derivatives:
            return ev.flux_m2_s, {}, {}
        assert (
            ev.dflux_dc_left is not None
            and ev.dflux_dc_right is not None
            and ev.dflux_dphi_left is not None
            and ev.dflux_dphi_right is not None
        )
        left: dict[str, Contribution] = {
            POTENTIAL: ev.dflux_dphi_left,
            IODIDE_VACANCY: ev.dflux_dc_left * mass[:-1],
        }
        right: dict[str, Contribution] = {
            POTENTIAL: ev.dflux_dphi_right,
            IODIDE_VACANCY: ev.dflux_dc_right * mass[1:],
        }
        return ev.flux_m2_s, left, right

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        flux, left, right = self.flux_evaluation(state, derivatives=derivatives)
        if not derivatives:
            return {IODIDE_VACANCY: FaceValue(flux)}
        return {IODIDE_VACANCY: FaceValue(flux, left, right)}


@dataclass(frozen=True)
class IodineVacancyInventoryTerm:
    """Closed-domain steady inventory constraint ``sum w (c_V - c_V,ref) = 0``."""

    reference_vacancy_m3: Vector
    binding_identity: str
    id: str = "chem.inventory.iodide_vacancy"
    kind: str = CONSTRAINT
    support: str = CHEM_NODES
    equations: tuple[str, ...] = (IODIDE_VACANCY,)
    dependencies: tuple[str, ...] = (IODIDE_VACANCY,)
    unit: Unit = DENSITY_UNIT
    port: str | None = None
    measure: str = "cell"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reference_vacancy_m3", frozen_array(self.reference_vacancy_m3)
        )

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        cv = state.field(IODIDE_VACANCY)
        if not derivatives:
            return {
                IODIDE_VACANCY: ReductionValue(cv, reference=self.reference_vacancy_m3)
            }
        return {
            IODIDE_VACANCY: ReductionValue(
                cv,
                tangents={IODIDE_VACANCY: state.field(VACANCY_MASS_FIELD)},
                reference=self.reference_vacancy_m3,
            )
        }


@dataclass(frozen=True)
class IodineVacancyProfileTerm:
    """Pointwise steady constraint ``c_V - c_V,ref = 0`` for exact ``D_V = 0`` limit."""

    reference_vacancy_m3: Vector
    binding_identity: str
    id: str = "chem.profile.iodide_vacancy"
    kind: str = CONSTRAINT
    support: str = CHEM_NODES
    equations: tuple[str, ...] = (IODIDE_VACANCY,)
    dependencies: tuple[str, ...] = (IODIDE_VACANCY,)
    unit: Unit = DENSITY_UNIT
    port: str | None = None
    measure: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "reference_vacancy_m3", frozen_array(self.reference_vacancy_m3)
        )

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        diff = state.field(IODIDE_VACANCY) - self.reference_vacancy_m3
        if not derivatives:
            return {IODIDE_VACANCY: LocalValue(diff)}
        return {
            IODIDE_VACANCY: LocalValue(
                diff, {IODIDE_VACANCY: state.field(VACANCY_MASS_FIELD)}
            )
        }


def _carrier_chain_tangents(
    dn_coeff: Vector,
    dp_coeff: Vector,
    n: Vector,
    p: Vector,
    thermal_V: float,
) -> tuple[Vector, Vector, Vector]:
    """Chain rule from ``(d/dn, d/dp)`` to ``(d/dphi, d/dzn, d/dzp)``."""
    t_zn = dn_coeff * n
    t_zp = -dp_coeff * p
    t_phi = (t_zn + t_zp) / thermal_V
    return t_phi, t_zn, t_zp


@dataclass(frozen=True)
class IodineVacancyChemReactionTerm:
    """M2 bulk Frenkel (``R_f``) and hole-oxidation (``R_g``) sources on ``chem``."""

    chem_node_indices: NDArray[np.intp]
    thermal_voltage_V: float
    binding_identity: str
    id: str = "chem.vacancy_reactions"
    kind: str = CELL_SOURCE
    support: str = CHEM_NODES
    equations: tuple[str, ...] = (IODIDE, IODINE_ATOM, IODIDE_VACANCY)
    dependencies: tuple[str, ...] = (
        POTENTIAL,
        ELECTRON,
        HOLE,
        IODIDE,
        IODINE_ATOM,
        IODIDE_VACANCY,
    )
    unit: Unit = SOURCE_UNIT
    port: str | None = None

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        sources = state.field("vac_rxn:sources")
        if not derivatives:
            return {
                IODIDE: LocalValue(sources[2]),
                IODINE_ATOM: LocalValue(sources[3]),
                IODIDE_VACANCY: LocalValue(sources[5]),
            }
        ds = state.field("vac_rxn:dsources")
        idx = self.chem_node_indices
        n_chem = state.field("electron_density_m3")[idx]
        p_chem = state.field("hole_density_m3")[idx]
        vt = self.thermal_voltage_V
        mm = state.field("mass:iodide")
        m0 = state.field("mass:iodine_atom")
        mv = state.field(VACANCY_MASS_FIELD)

        out: dict[str, TermValue] = {}
        for sp_row, block in (
            (2, IODIDE),
            (3, IODINE_ATOM),
            (5, IODIDE_VACANCY),
        ):
            t_phi, t_zn, t_zp = _carrier_chain_tangents(
                ds[sp_row, 0], ds[sp_row, 1], n_chem, p_chem, vt
            )
            tangents: dict[str, Contribution] = {
                POTENTIAL: t_phi,
                ELECTRON: t_zn,
                HOLE: t_zp,
                IODIDE: ds[sp_row, 2] * mm,
                IODINE_ATOM: ds[sp_row, 3] * m0,
                IODIDE_VACANCY: ds[sp_row, 5] * mv,
            }
            out[block] = LocalValue(sources[sp_row], tangents)
        return out


@dataclass(frozen=True)
class IodineVacancyHoleReactionTerm:
    """M2 hole consumption ``-R_g`` from lattice-iodine oxidation on ``nodes``."""

    node_count: int
    chem_node_indices: NDArray[np.intp]
    thermal_voltage_V: float
    binding_identity: str
    id: str = "hole.vacancy_reactions"
    kind: str = CELL_SOURCE
    support: str = NODES
    equations: tuple[str, ...] = (HOLE,)
    dependencies: tuple[str, ...] = (POTENTIAL, HOLE, IODINE_ATOM, IODIDE_VACANCY)
    unit: Unit = SOURCE_UNIT
    port: str | None = None

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        n_total = self.node_count
        idx = self.chem_node_indices
        ratio = state.embedding_ratio(CHEM_NODES)
        sources = state.field("vac_rxn:sources")
        s_p: NDArray[np.float64] = np.zeros(n_total, dtype=np.float64)
        s_p[idx] = ratio * sources[1]
        if not derivatives:
            return {HOLE: LocalValue(s_p)}

        ds = state.field("vac_rxn:dsources")
        p_chem = state.field("hole_density_m3")[idx]
        vt = self.thermal_voltage_V
        m0 = state.field("mass:iodine_atom")
        mv = state.field(VACANCY_MASS_FIELD)
        t_zp_c = -ds[1, 1] * p_chem
        t_phi_c = t_zp_c / vt

        tangents: dict[str, Contribution] = {}
        for dep, chem_tan in (
            (POTENTIAL, t_phi_c),
            (HOLE, t_zp_c),
            (IODINE_ATOM, ds[1, 3] * m0),
            (IODIDE_VACANCY, ds[1, 5] * mv),
        ):
            full: NDArray[np.float64] = np.zeros(n_total, dtype=np.float64)
            full[idx] = ratio * chem_tan
            tangents[dep] = full
        return {HOLE: LocalValue(s_p, tangents)}


@dataclass(frozen=True)
class IodineNetStoichiometryTerm:
    """M2 closed-domain signed net-stoichiometry constraint ``int(c_-+c_0+2c_2-c_V)``."""

    reference_net_stoichiometry_m3: Vector
    binding_identity: str
    id: str = "chem.net_stoichiometry_inventory"
    kind: str = CONSTRAINT
    support: str = CHEM_NODES
    equations: tuple[str, ...] = (IODIDE,)
    dependencies: tuple[str, ...] = (
        IODIDE,
        IODINE_ATOM,
        IODINE_MOLECULE,
        IODIDE_VACANCY,
    )
    unit: Unit = DENSITY_UNIT
    port: str | None = None
    measure: str = "cell"

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "reference_net_stoichiometry_m3",
            frozen_array(self.reference_net_stoichiometry_m3),
        )

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        cm = state.field(IODIDE)
        c0 = state.field(IODINE_ATOM)
        c2 = state.field(IODINE_MOLECULE)
        cv = state.field(IODIDE_VACANCY)
        summand = cm + c0 + 2.0 * c2 - cv
        if not derivatives:
            return {
                IODIDE: ReductionValue(
                    summand, reference=self.reference_net_stoichiometry_m3
                )
            }
        return {
            IODIDE: ReductionValue(
                summand,
                tangents={
                    IODIDE: state.field("mass:iodide"),
                    IODINE_ATOM: state.field("mass:iodine_atom"),
                    IODINE_MOLECULE: 2.0 * state.field("mass:iodine_molecule"),
                    IODIDE_VACANCY: -state.field(VACANCY_MASS_FIELD),
                },
                reference=self.reference_net_stoichiometry_m3,
            )
        }


def _smooth_vacancy_excess_and_deriv(
    cv_m3: NDArray[np.float64],
    threshold_m3: NDArray[np.float64],
    scale_m3: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Overflow-free smooth vacancy excess and exact ``d(excess)/d(c_V)``."""
    has_scale = scale_m3 > 0.0
    safe_scale = np.where(has_scale, scale_m3, 1.0)
    x = np.where(has_scale, (cv_m3 - threshold_m3) / safe_scale, 0.0)
    excess = np.where(has_scale, np.logaddexp(0.0, x) * safe_scale, cv_m3)
    pos = x >= 0.0
    safe_neg_x = np.where(pos, -x, 0.0)
    safe_pos_x = np.where(pos, 0.0, x)
    exp_pos = np.exp(safe_pos_x)
    sigmoid = np.where(
        pos,
        1.0 / (1.0 + np.exp(safe_neg_x)),
        exp_pos / (1.0 + exp_pos),
    )
    deriv = np.where(has_scale, sigmoid, 1.0)
    return excess, deriv


def _rate_form_srh_and_partials(
    n: NDArray[np.float64],
    p: NDArray[np.float64],
    ni_sq: NDArray[np.float64],
    r_n0: NDArray[np.float64],
    r_p0: NDArray[np.float64],
    dr_n: NDArray[np.float64],
    dr_p: NDArray[np.float64],
    n1: NDArray[np.float64],
    p1: NDArray[np.float64],
    *,
    delta_only: bool,
    derivatives: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Rate-form SRH ``R = r_n r_p (np - n_i^2) / (r_n(n+n1) + r_p(p+p1))`` and partials.

    When ``delta_only=True``, returns the subtraction-free excess
    ``Delta R = R_eff - R_0`` with exact ``(d/dn, d/dp, d/dr_n, d/dr_p)``.
    """
    r_n = r_n0 + dr_n
    r_p = r_p0 + dr_p
    np_ex = n * p - ni_sq
    n_p_n1 = n + n1
    p_p_p1 = p + p1
    d_eff = r_n * n_p_n1 + r_p * p_p_p1
    d_0 = r_n0 * n_p_n1 + r_p0 * p_p_p1
    eff_pos = d_eff > 0.0
    base_pos = d_0 > 0.0
    safe_deff = np.where(eff_pos, d_eff, 1.0)
    safe_d0 = np.where(base_pos, d_0, 1.0)

    r_eff = np.where(eff_pos, (r_n * r_p * np_ex) / safe_deff, 0.0)
    if delta_only:
        both_pos = eff_pos & base_pos
        num_delta = r_n0 * r_n * dr_p * n_p_n1 + r_p0 * r_p * dr_n * p_p_p1
        r_out = np.where(
            both_pos,
            np_ex * (num_delta / (safe_deff * safe_d0)),
            r_eff,
        )
    else:
        r_out = r_eff

    zeros = np.zeros_like(r_out)
    if not derivatives:
        return r_out, zeros, zeros, zeros, zeros

    dr_eff_dn = np.where(eff_pos, (r_n * (r_p * p - r_eff)) / safe_deff, 0.0)
    dr_eff_dp = np.where(eff_pos, (r_p * (r_n * n - r_eff)) / safe_deff, 0.0)
    if delta_only:
        r_0 = np.where(base_pos, (r_n0 * r_p0 * np_ex) / safe_d0, 0.0)
        dr_0_dn = np.where(base_pos, (r_n0 * (r_p0 * p - r_0)) / safe_d0, 0.0)
        dr_0_dp = np.where(base_pos, (r_p0 * (r_n0 * n - r_0)) / safe_d0, 0.0)
        d_dn = dr_eff_dn - dr_0_dn
        d_dp = dr_eff_dp - dr_0_dp
    else:
        d_dn = dr_eff_dn
        d_dp = dr_eff_dp

    inv_deff2 = np.where(eff_pos, 1.0 / (safe_deff * safe_deff), 0.0)
    d_drn = (r_p * r_p * p_p_p1 * np_ex) * inv_deff2
    d_drp = (r_n * r_n * n_p_n1 * np_ex) * inv_deff2
    return r_out, d_dn, d_dp, d_drn, d_drp


@dataclass(frozen=True)
class VacancyCoupledSRHTerm:
    """M3 bulk vacancy-coupled SRH excess ``-Delta R_SRH(n, p, c_V)`` on ``nodes``.

    Depends strictly on standard ``SystemLayout`` field names
    (``electron_density_m3``, ``hole_density_m3``, ``iodide_vacancy``,
    ``mass:iodide_vacancy``) and explicit immutable parameter arrays, with zero
    coupling to ``CompiledIodineDevice1D`` internals.
    """

    node_count: int
    chem_node_indices: NDArray[np.intp]
    r_n0_s_1: Vector
    r_p0_s_1: Vector
    ni_sq_m6: Vector
    n1_m3: Vector
    p1_m3: Vector
    rate_coeff_n_m3_s: Vector
    rate_coeff_p_m3_s: Vector
    threshold_m3: Vector
    scale_m3: Vector
    thermal_voltage_V: float
    binding_identity: str
    frozen_chemistry: bool = False
    id: str = "carrier.recombination.vacancy_srh"
    kind: str = CELL_SOURCE
    support: str = NODES
    equations: tuple[str, ...] = (ELECTRON, HOLE)
    unit: Unit = SOURCE_UNIT
    port: str | None = None

    @property
    def dependencies(self) -> tuple[str, ...]:
        if self.frozen_chemistry:
            return (POTENTIAL, ELECTRON, HOLE)
        return (POTENTIAL, ELECTRON, HOLE, IODIDE_VACANCY)

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity, self.frozen_chemistry)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        n_total = self.node_count
        idx = self.chem_node_indices
        ratio = state.embedding_ratio(CHEM_NODES)
        n_c = state.field("electron_density_m3")[idx]
        p_c = state.field("hole_density_m3")[idx]
        cv = state.field(IODIDE_VACANCY)

        excess, d_ex_dcv = _smooth_vacancy_excess_and_deriv(
            cv, self.threshold_m3, self.scale_m3
        )
        dr_n = self.rate_coeff_n_m3_s * excess
        dr_p = self.rate_coeff_p_m3_s * excess
        delta_r, d_dn, d_dp, d_drn, d_drp = _rate_form_srh_and_partials(
            n_c,
            p_c,
            self.ni_sq_m6,
            self.r_n0_s_1,
            self.r_p0_s_1,
            dr_n,
            dr_p,
            self.n1_m3,
            self.p1_m3,
            delta_only=True,
            derivatives=derivatives,
        )
        loss: NDArray[np.float64] = np.zeros(n_total, dtype=np.float64)
        loss[idx] = -ratio * delta_r
        if not derivatives:
            return {ELECTRON: LocalValue(loss), HOLE: LocalValue(loss)}

        t_phi_c, t_zn_c, t_zp_c = _carrier_chain_tangents(
            -ratio * d_dn, -ratio * d_dp, n_c, p_c, self.thermal_voltage_V
        )
        tangents: dict[str, Contribution] = {}
        for dep, chem_vec in (
            (POTENTIAL, t_phi_c),
            (ELECTRON, t_zn_c),
            (HOLE, t_zp_c),
        ):
            full: NDArray[np.float64] = np.zeros(n_total, dtype=np.float64)
            full[idx] = chem_vec
            tangents[dep] = full
        if not self.frozen_chemistry:
            mv = state.field(VACANCY_MASS_FIELD)
            d_r_dcv = (
                d_drn * self.rate_coeff_n_m3_s + d_drp * self.rate_coeff_p_m3_s
            ) * d_ex_dcv
            full_v: NDArray[np.float64] = np.zeros(n_total, dtype=np.float64)
            full_v[idx] = -ratio * d_r_dcv * mv
            tangents[IODIDE_VACANCY] = full_v
        return {
            ELECTRON: LocalValue(loss, tangents),
            HOLE: LocalValue(loss, tangents),
        }


@dataclass(frozen=True)
class VacancyCoupledCarrierTransportTerm:
    """M3 Matthiessen ionized-defect mobility scattering wrapper on ``nodes`` faces.

    Modulates baseline Scharfetter-Gummel carrier face fluxes by
    ``lambda_f = 1 / (1 + alpha_f * 0.5 * ((c_- + c_V)_L + (c_- + c_V)_R))``
    with exact cross-Jacobian blocks wrt ``(iodide, iodide_vacancy)``.
    Depends strictly on standard ``SystemLayout`` field names and a composable
    ``CarrierTransport`` base term, with zero ``CompiledIodineDevice1D`` coupling.
    """

    base_transport: CarrierTransport
    node_count: int
    chem_node_indices: NDArray[np.intp]
    alpha_e_faces_m3: Vector
    alpha_h_faces_m3: Vector
    binding_identity: str
    frozen_chemistry: bool = False
    id: str = "carrier.transport.vacancy_mobility"
    kind: str = FACE_FLUX
    support: str = NODES
    equations: tuple[str, ...] = (ELECTRON, HOLE)
    unit: Unit = FLUX_UNIT
    port: str | None = None

    @property
    def dependencies(self) -> tuple[str, ...]:
        if self.frozen_chemistry:
            return (POTENTIAL, ELECTRON, HOLE)
        return (POTENTIAL, ELECTRON, HOLE, IODIDE, IODIDE_VACANCY)

    @property
    def identity(self) -> str:
        return _identity(
            self.id,
            self.base_transport.identity,
            self.binding_identity,
            self.frozen_chemistry,
        )

    def _retention_factors(
        self, state: EvaluationState
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        cm = state.field(IODIDE)
        cv = state.field(IODIDE_VACANCY)
        c_sum = cm + cv
        n_faces = self.node_count - 1
        c_face: NDArray[np.float64] = np.zeros(n_faces, dtype=np.float64)
        c0 = int(self.chem_node_indices[0])
        c_face[c0 : c0 + c_sum.size - 1] = 0.5 * (c_sum[:-1] + c_sum[1:])
        lam_e = 1.0 / (1.0 + self.alpha_e_faces_m3 * c_face)
        lam_h = 1.0 / (1.0 + self.alpha_h_faces_m3 * c_face)
        return lam_e, lam_h

    def fluxes(self, state: EvaluationState) -> CarrierFaceFluxes:
        base = self.base_transport.fluxes(state)
        lam_e, lam_h = self._retention_factors(state)
        return CarrierFaceFluxes(
            electron=CarrierFaceFlux(
                flux=lam_e * base.electron.flux,
                left_density_derivative=lam_e * base.electron.left_density_derivative,
                right_density_derivative=lam_e * base.electron.right_density_derivative,
                left_potential_derivative=lam_e * base.electron.left_potential_derivative,
                right_potential_derivative=lam_e * base.electron.right_potential_derivative,
                energy_step=base.electron.energy_step,
                coefficient=lam_e * base.electron.coefficient,
            ),
            hole=CarrierFaceFlux(
                flux=lam_h * base.hole.flux,
                left_density_derivative=lam_h * base.hole.left_density_derivative,
                right_density_derivative=lam_h * base.hole.right_density_derivative,
                left_potential_derivative=lam_h * base.hole.left_potential_derivative,
                right_potential_derivative=lam_h * base.hole.right_potential_derivative,
                energy_step=base.hole.energy_step,
                coefficient=lam_h * base.hole.coefficient,
            ),
        )

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        base_eval = self.base_transport.evaluate(state, derivatives=derivatives)
        lam_e, lam_h = self._retention_factors(state)
        mm_nodes: NDArray[np.float64] | None = None
        mv_nodes: NDArray[np.float64] | None = None
        if derivatives and not self.frozen_chemistry:
            idx = self.chem_node_indices
            mm_nodes = np.zeros(self.node_count, dtype=np.float64)
            mv_nodes = np.zeros(self.node_count, dtype=np.float64)
            mm_nodes[idx] = state.field("mass:iodide")
            mv_nodes[idx] = state.field(VACANCY_MASS_FIELD)

        out: dict[str, TermValue] = {}
        for block, alpha, lam in (
            (ELECTRON, self.alpha_e_faces_m3, lam_e),
            (HOLE, self.alpha_h_faces_m3, lam_h),
        ):
            fv = cast(FaceValue, base_eval[block])
            flux_eff = lam * fv.flux
            if not derivatives:
                out[block] = FaceValue(flux_eff)
                continue
            left: dict[str, Contribution] = {
                dep: lam * np.asarray(val, dtype=np.float64)
                for dep, val in fv.left.items()
            }
            right: dict[str, Contribution] = {
                dep: lam * np.asarray(val, dtype=np.float64)
                for dep, val in fv.right.items()
            }
            if not self.frozen_chemistry:
                assert mm_nodes is not None and mv_nodes is not None
                dlam_dc = -0.5 * alpha * (lam * lam) * fv.flux
                left[IODIDE] = dlam_dc * mm_nodes[:-1]
                right[IODIDE] = dlam_dc * mm_nodes[1:]
                left[IODIDE_VACANCY] = dlam_dc * mv_nodes[:-1]
                right[IODIDE_VACANCY] = dlam_dc * mv_nodes[1:]
            out[block] = FaceValue(flux_eff, left, right)
        return out


@dataclass(frozen=True)
class VacancyCoupledInterfaceRecombinationTerm:
    """M3 areal heterointerface SRH ``R_if(n, p, c_V|_if)`` [m^-2 s^-1] port term.

    Emits outward loss flux ``+R_if`` on port ``vacancy_interfaces`` (outward
    normal ``+1``) for one carrier block (``electron`` or ``hole``), so the
    Assembler subtracts ``-R_if`` at every configured heterointerface node.
    """

    block: str
    interface_elec_nodes: NDArray[np.intp]
    interface_chem_nodes: NDArray[np.intp]
    ni_sq_m6: Vector
    n1_m3: Vector
    p1_m3: Vector
    S_n0_m_s: Vector
    S_p0_m_s: Vector
    k_Sn_m4_s: Vector
    k_Sp_m4_s: Vector
    threshold_m3: Vector
    scale_m3: Vector
    thermal_voltage_V: float
    binding_identity: str
    frozen_chemistry: bool = False
    kind: str = PORT_FLUX
    support: str = NODES
    port: str = VACANCY_INTERFACE_PORT
    unit: Unit = FLUX_UNIT

    @property
    def id(self) -> str:
        return f"{self.block}.interface.vacancy_srh"

    @property
    def equations(self) -> tuple[str, ...]:
        return (self.block,)

    @property
    def dependencies(self) -> tuple[str, ...]:
        if self.frozen_chemistry:
            return (POTENTIAL, ELECTRON, HOLE)
        return (POTENTIAL, ELECTRON, HOLE, IODIDE_VACANCY)

    @property
    def identity(self) -> str:
        return _identity(self.id, self.binding_identity, self.frozen_chemistry)

    def evaluate(
        self, state: EvaluationState, *, derivatives: bool
    ) -> Mapping[str, TermValue]:
        e_idx = self.interface_elec_nodes
        c_idx = self.interface_chem_nodes
        n_if = state.field("electron_density_m3")[e_idx]
        p_if = state.field("hole_density_m3")[e_idx]
        cv_if = state.field(IODIDE_VACANCY)[c_idx]

        excess, d_ex_dcv = _smooth_vacancy_excess_and_deriv(
            cv_if, self.threshold_m3, self.scale_m3
        )
        ds_n = self.k_Sn_m4_s * excess
        ds_p = self.k_Sp_m4_s * excess
        r_if, d_dn, d_dp, d_dsn, d_dsp = _rate_form_srh_and_partials(
            n_if,
            p_if,
            self.ni_sq_m6,
            self.S_n0_m_s,
            self.S_p0_m_s,
            ds_n,
            ds_p,
            self.n1_m3,
            self.p1_m3,
            delta_only=False,
            derivatives=derivatives,
        )
        if not derivatives:
            return {self.block: LocalValue(r_if)}

        t_phi, t_zn, t_zp = _carrier_chain_tangents(
            d_dn, d_dp, n_if, p_if, self.thermal_voltage_V
        )
        tangents: dict[str, Contribution] = {
            POTENTIAL: t_phi,
            ELECTRON: t_zn,
            HOLE: t_zp,
        }
        if not self.frozen_chemistry:
            mv_if = state.field(VACANCY_MASS_FIELD)[c_idx]
            d_r_dcv = (d_dsn * self.k_Sn_m4_s + d_dsp * self.k_Sp_m4_s) * d_ex_dcv
            tangents[IODIDE_VACANCY] = d_r_dcv * mv_if
        return {self.block: LocalValue(r_if, tangents)}
