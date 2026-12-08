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
from typing import Final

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
from solarlab.equations.assembly.terms import (
    CELL_SOURCE,
    CHAIN_DIVERGENCE,
    CONSTRAINT,
    FACE_FLUX,
    STORAGE,
    Contribution,
    EvaluationState,
    FaceValue,
    LocalValue,
    ReductionValue,
    TermValue,
)
from solarlab.physics.chemistry import SpeciesCoordinateMap, species_sg_face_flux

__all__ = [
    "IODIDE_VACANCY",
    "VACANCY_MASS_FIELD",
    "IodineVacancyInventoryTerm",
    "IodineVacancyProfileTerm",
    "IodineVacancySpaceChargeTerm",
    "IodineVacancyStorageTerm",
    "IodineVacancyTransportTerm",
]

Q = ELEMENTARY_CHARGE_C
NODES: Final = "nodes"
CHEM_NODES: Final = "chem"
POTENTIAL: Final = "potential"
IODIDE_VACANCY: Final = "iodide_vacancy"
VACANCY_MASS_FIELD: Final = "mass:iodide_vacancy"

CHARGE_UNIT = COULOMB / VOLUME
FLUX_UNIT = PARTICLE / (AREA * SECOND)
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
