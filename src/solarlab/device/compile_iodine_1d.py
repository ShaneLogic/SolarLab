"""Compile a PreparedDevice and IodineChemistryDeclaration into CompiledIodineDevice1D.

Preserves existing :class:`~solarlab.device.inputs.DeviceInput` and frontend
configuration schemas untouched while binding multi-layer or absorber-confined
``I^- / I^0 / I_2`` chemistry onto SolarLab's shared 1D geometry and electronic
component projection.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Literal, get_args

import numpy as np
from numpy.typing import NDArray

from solarlab.config.resolve_device import resolve_device
from solarlab.contracts import ContractError, frozen_array
from solarlab.device.compile_1d import compile_device_1d
from solarlab.device.inputs import DeviceInput
from solarlab.device.resolved import PreparedDevice
from solarlab.equations.dc_1d import CapabilityError, TERegularizationName
from solarlab.equations.iodine_1d import (
    CompiledIodineDevice1D,
    ContactReactionMode,
    IodineBoundaryPortSpec,
    IodineDomainMode,
    VacancyCouplingParameters1D,
    VacancyMode,
)
from solarlab.mesh.geometry import (
    PHYSICAL_HALF_ENDPOINT_V2,
    half_endpoint_geometry,
    physical_half_endpoint_geometry,
)
from solarlab.physics.band_structure.temperature import ion_diffusivity_at_temperature
from solarlab.physics.chemistry import (
    BoundedSpeciesMap,
    IodineKineticsParameters,
    IodineThermodynamicMode,
    ReactionEOrder,
    SoftplusSpeciesMap,
    SpeciesCoordinateMap,
    equilibrium_iodine_populations_m3,
    harmonic_face_diffusivity_m2_s,
    smoluchowski_rate_m3_s,
)
from solarlab.physics.chemistry.iodine_kinetics import (
    FrenkelLatticeClosure,
    equilibrium_iodine_vacancy_populations_m3,
)
from solarlab.physics.transport.electrochemical_flux import LEGACY_SUMMED_POTENTIAL_V1
from solarlab.solvers.nonlinear.steady_1d import SteadyOptions, solve_equilibrium

__all__ = [
    "IodineBoundaryDeclaration",
    "IodineChemistryDeclaration",
    "IodineLayerSpec",
    "IodineRateParameterization",
    "bitton_tessler_2023_table_s1_chemistry",
    "compile_iodine_device_1d",
]

IODINE_COMPILER_SCHEMA = "solarlab.compiled_iodine_device_1d.v1"

IodineRateParameterization = Literal[
    "explicit_rates",
    "smoluchowski_capture_radius",
]
_RATE_MODES: frozenset[str] = frozenset(get_args(IodineRateParameterization))
_VACANCY_MODES: frozenset[str] = frozenset(get_args(VacancyMode))
_FRENKEL_CLOSURES: frozenset[str] = frozenset(get_args(FrenkelLatticeClosure))


@dataclass(frozen=True, slots=True)
class IodineLayerSpec:
    """Per-layer SI transport, reaction, partition, and initial-population inputs."""

    layer_id: str
    D_minus_m2_s: float
    D_atom_m2_s: float
    D_mol_m2_s: float
    initial_iodide_m3: float = 0.0
    initial_atom_m3: float = 0.0
    initial_mol_m3: float = 0.0
    compensating_donor_m3: float | None = None
    E_a_minus_eV: float = 0.0
    E_a_atom_eV: float = 0.0
    E_a_mol_eV: float = 0.0
    rate_mode: IodineRateParameterization = "explicit_rates"
    k_a_m3_s: float = 0.0
    k_b_s_1: float = 0.0
    k_c_m3_s: float = 0.0
    k_d_m3_s: float = 0.0
    k_e_m3_s: float = 0.0
    k_e_3body_m6_s: float = 0.0
    capture_radius_m: float = 0.2e-9
    K_diss_m3: float = 1.0e14
    n_e_star_m3: float = 1.0e14
    partition_minus: float = 1.0
    partition_atom: float = 1.0
    partition_mol: float = 1.0
    iodide_site_limit_m3: float | None = None
    volumetric_mol_escape_s_1: float = 0.0
    vacancy_mode: VacancyMode | None = None
    D_vacancy_m2_s: float = 0.0
    E_a_vacancy_eV: float = 0.0
    initial_vacancy_m3: float | None = None
    partition_vacancy: float = 1.0
    vacancy_site_limit_m3: float | None = None
    # Optional M2 dynamic vacancy generation rates (Frenkel R_f and hole oxidation R_g)
    k_f_s_1: float = 0.0
    k_minus_f_m3_s: float = 0.0
    N_lat_m3: float = 0.0
    k_g_m3_s: float = 0.0
    k_minus_g_m3_s: float | None = None
    frenkel_redr_exponent: float = 0.0
    frenkel_redr_reference_m3: float = 1.0e20
    # Optional M3 local vacancy-to-SRH and ionized-defect mobility scattering
    vacancy_srh_sigma_n_m2: float = 0.0
    vacancy_srh_sigma_p_m2: float = 0.0
    vacancy_srh_yield: float = 0.0
    vacancy_srh_threshold_m3: float = 0.0
    vacancy_srh_scale_m3: float | None = None
    vacancy_srh_thermal_velocity_m_s: float = 1.0e5
    vacancy_mobility_scatter: float = 0.0
    vacancy_mobility_scatter_n: float | None = None
    vacancy_mobility_scatter_p: float | None = None

    def __post_init__(self) -> None:
        if not self.layer_id:
            raise ContractError("layer_id_must_be_nonempty")
        if self.rate_mode not in _RATE_MODES:
            raise ContractError("unknown_iodine_rate_parameterization")
        if self.vacancy_mode is not None and self.vacancy_mode not in _VACANCY_MODES:
            raise ContractError("unknown_iodine_vacancy_mode")
        for name in (
            "D_minus_m2_s",
            "D_atom_m2_s",
            "D_mol_m2_s",
            "D_vacancy_m2_s",
            "initial_iodide_m3",
            "initial_atom_m3",
            "initial_mol_m3",
            "E_a_minus_eV",
            "E_a_atom_eV",
            "E_a_mol_eV",
            "E_a_vacancy_eV",
            "k_a_m3_s",
            "k_b_s_1",
            "k_c_m3_s",
            "k_d_m3_s",
            "k_e_m3_s",
            "k_e_3body_m6_s",
            "capture_radius_m",
            "n_e_star_m3",
            "volumetric_mol_escape_s_1",
            "k_f_s_1",
            "k_minus_f_m3_s",
            "N_lat_m3",
            "k_g_m3_s",
            "frenkel_redr_exponent",
            "vacancy_srh_sigma_n_m2",
            "vacancy_srh_sigma_p_m2",
            "vacancy_srh_yield",
            "vacancy_srh_threshold_m3",
            "vacancy_mobility_scatter",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ContractError(f"{name}_must_be_finite_nonnegative")
            object.__setattr__(self, name, val)

        for pname in (
            "K_diss_m3",
            "partition_minus",
            "partition_atom",
            "partition_mol",
            "partition_vacancy",
            "frenkel_redr_reference_m3",
            "vacancy_srh_thermal_velocity_m_s",
        ):
            pval = float(getattr(self, pname))
            if not math.isfinite(pval) or pval <= 0.0:
                raise ContractError(f"{pname}_must_be_strictly_positive")
            object.__setattr__(self, pname, pval)

        if self.frenkel_redr_exponent > 4.0:
            raise ContractError("frenkel_redr_exponent_exceeds_physical_bound")
        if self.k_minus_g_m3_s is not None:
            kmg_val = float(self.k_minus_g_m3_s)
            if not math.isfinite(kmg_val) or kmg_val < 0.0:
                raise ContractError("k_minus_g_m3_s_must_be_finite_nonnegative")
            object.__setattr__(self, "k_minus_g_m3_s", kmg_val)

        if self.vacancy_srh_scale_m3 is not None:
            vsc = float(self.vacancy_srh_scale_m3)
            if not math.isfinite(vsc) or vsc < 0.0:
                raise ContractError("vacancy_srh_scale_m3_must_be_finite_nonnegative")
            if self.vacancy_srh_threshold_m3 > 0.0 and vsc <= 0.0:
                raise ContractError("vacancy_srh_threshold_requires_positive_scale")
            object.__setattr__(self, "vacancy_srh_scale_m3", vsc)
        elif self.vacancy_srh_threshold_m3 > 0.0:
            object.__setattr__(
                self, "vacancy_srh_scale_m3", 0.1 * self.vacancy_srh_threshold_m3
            )

        for opt_mob in ("vacancy_mobility_scatter_n", "vacancy_mobility_scatter_p"):
            raw_m = getattr(self, opt_mob)
            if raw_m is not None:
                mval = float(raw_m)
                if not math.isfinite(mval) or mval < 0.0:
                    raise ContractError(f"{opt_mob}_must_be_finite_nonnegative")
                object.__setattr__(self, opt_mob, mval)

        comp_donor = (
            self.initial_iodide_m3
            if self.compensating_donor_m3 is None
            else float(self.compensating_donor_m3)
        )
        if not math.isfinite(comp_donor) or comp_donor < 0.0:
            raise ContractError("compensating_donor_m3_must_be_finite_nonnegative")
        object.__setattr__(self, "compensating_donor_m3", comp_donor)

        init_vac = (
            comp_donor
            if self.initial_vacancy_m3 is None
            else float(self.initial_vacancy_m3)
        )
        if not math.isfinite(init_vac) or init_vac < 0.0:
            raise ContractError("initial_vacancy_m3_must_be_finite_nonnegative")
        object.__setattr__(self, "initial_vacancy_m3", init_vac)

        if self.iodide_site_limit_m3 is not None:
            slim = float(self.iodide_site_limit_m3)
            if not math.isfinite(slim) or slim <= 0.0 or self.initial_iodide_m3 >= slim:
                raise ContractError("initial_iodide_must_be_below_positive_site_limit")
            object.__setattr__(self, "iodide_site_limit_m3", slim)

        if self.vacancy_site_limit_m3 is not None:
            vlim = float(self.vacancy_site_limit_m3)
            if not math.isfinite(vlim) or vlim <= 0.0 or init_vac >= vlim:
                raise ContractError("initial_vacancy_must_be_below_positive_site_limit")
            object.__setattr__(self, "vacancy_site_limit_m3", vlim)

        has_vac_rxn = (
            self.k_f_s_1 > 0.0
            or self.k_minus_f_m3_s > 0.0
            or self.k_g_m3_s > 0.0
            or (self.k_minus_g_m3_s is not None and self.k_minus_g_m3_s > 0.0)
        )
        if has_vac_rxn and self.vacancy_mode == "static":
            raise ContractError("dynamic_vacancy_generation_requires_mobile_vacancy_mode")
        if (self.k_f_s_1 > 0.0 or self.k_g_m3_s > 0.0) and (
            self.N_lat_m3 <= 0.0 or init_vac >= self.N_lat_m3
        ):
            raise ContractError("initial_vacancy_must_be_below_positive_N_lat_m3")

        has_vac_coupling = (
            (
                self.vacancy_srh_yield > 0.0
                and (
                    self.vacancy_srh_sigma_n_m2 > 0.0
                    or self.vacancy_srh_sigma_p_m2 > 0.0
                )
            )
            or self.vacancy_mobility_scatter > 0.0
            or (
                self.vacancy_mobility_scatter_n is not None
                and self.vacancy_mobility_scatter_n > 0.0
            )
            or (
                self.vacancy_mobility_scatter_p is not None
                and self.vacancy_mobility_scatter_p > 0.0
            )
        )
        if has_vac_coupling and self.vacancy_mode == "static":
            raise ContractError("vacancy_coupling_requires_mobile_vacancy_mode")

    @classmethod
    def from_cgs(
        cls,
        layer_id: str,
        *,
        D_minus_cm2_s: float,
        D_atom_cm2_s: float,
        D_mol_cm2_s: float,
        initial_iodide_cm3: float = 0.0,
        initial_atom_cm3: float = 0.0,
        initial_mol_cm3: float = 0.0,
        compensating_donor_cm3: float | None = None,
        rate_mode: IodineRateParameterization = "explicit_rates",
        k_a_cm3_s: float = 0.0,
        k_b_s_1: float = 0.0,
        k_c_cm3_s: float = 0.0,
        k_d_cm3_s: float = 0.0,
        k_e_cm3_s: float = 0.0,
        k_e_3body_cm6_s: float = 0.0,
        capture_radius_nm: float = 0.2,
        K_diss_cm3: float = 1.0e8,
        n_e_star_cm3: float = 1.0e8,
        partition_minus: float = 1.0,
        partition_atom: float = 1.0,
        partition_mol: float = 1.0,
        iodide_site_limit_cm3: float | None = None,
        volumetric_mol_escape_s_1: float = 0.0,
        vacancy_mode: VacancyMode | None = None,
        D_vacancy_cm2_s: float = 0.0,
        E_a_vacancy_eV: float = 0.0,
        initial_vacancy_cm3: float | None = None,
        partition_vacancy: float = 1.0,
        vacancy_site_limit_cm3: float | None = None,
        k_f_s_1: float = 0.0,
        k_minus_f_cm3_s: float = 0.0,
        N_lat_cm3: float = 0.0,
        k_g_cm3_s: float = 0.0,
        k_minus_g_cm3_s: float | None = None,
        frenkel_redr_exponent: float = 0.0,
        frenkel_redr_reference_cm3: float = 1.0e14,
        vacancy_srh_sigma_n_cm2: float = 0.0,
        vacancy_srh_sigma_p_cm2: float = 0.0,
        vacancy_srh_yield: float = 0.0,
        vacancy_srh_threshold_cm3: float = 0.0,
        vacancy_srh_scale_cm3: float | None = None,
        vacancy_srh_thermal_velocity_cm_s: float = 1.0e7,
        vacancy_mobility_scatter_V_s_cm: float = 0.0,
        vacancy_mobility_scatter_n_V_s_cm: float | None = None,
        vacancy_mobility_scatter_p_V_s_cm: float | None = None,
    ) -> IodineLayerSpec:
        """Construct SI layer specification directly from literature CGS units."""
        return cls(
            layer_id=layer_id,
            D_minus_m2_s=D_minus_cm2_s * 1.0e-4,
            D_atom_m2_s=D_atom_cm2_s * 1.0e-4,
            D_mol_m2_s=D_mol_cm2_s * 1.0e-4,
            initial_iodide_m3=initial_iodide_cm3 * 1.0e6,
            initial_atom_m3=initial_atom_cm3 * 1.0e6,
            initial_mol_m3=initial_mol_cm3 * 1.0e6,
            compensating_donor_m3=(
                None
                if compensating_donor_cm3 is None
                else compensating_donor_cm3 * 1.0e6
            ),
            rate_mode=rate_mode,
            k_a_m3_s=k_a_cm3_s * 1.0e-6,
            k_b_s_1=k_b_s_1,
            k_c_m3_s=k_c_cm3_s * 1.0e-6,
            k_d_m3_s=k_d_cm3_s * 1.0e-6,
            k_e_m3_s=k_e_cm3_s * 1.0e-6,
            k_e_3body_m6_s=k_e_3body_cm6_s * 1.0e-12,
            capture_radius_m=capture_radius_nm * 1.0e-9,
            K_diss_m3=K_diss_cm3 * 1.0e6,
            n_e_star_m3=n_e_star_cm3 * 1.0e6,
            partition_minus=partition_minus,
            partition_atom=partition_atom,
            partition_mol=partition_mol,
            iodide_site_limit_m3=(
                None
                if iodide_site_limit_cm3 is None
                else iodide_site_limit_cm3 * 1.0e6
            ),
            volumetric_mol_escape_s_1=volumetric_mol_escape_s_1,
            vacancy_mode=vacancy_mode,
            D_vacancy_m2_s=D_vacancy_cm2_s * 1.0e-4,
            E_a_vacancy_eV=E_a_vacancy_eV,
            initial_vacancy_m3=(
                None if initial_vacancy_cm3 is None else initial_vacancy_cm3 * 1.0e6
            ),
            partition_vacancy=partition_vacancy,
            vacancy_site_limit_m3=(
                None
                if vacancy_site_limit_cm3 is None
                else vacancy_site_limit_cm3 * 1.0e6
            ),
            k_f_s_1=k_f_s_1,
            k_minus_f_m3_s=k_minus_f_cm3_s * 1.0e-6,
            N_lat_m3=N_lat_cm3 * 1.0e6,
            k_g_m3_s=k_g_cm3_s * 1.0e-6,
            k_minus_g_m3_s=(
                None if k_minus_g_cm3_s is None else k_minus_g_cm3_s * 1.0e-6
            ),
            frenkel_redr_exponent=frenkel_redr_exponent,
            frenkel_redr_reference_m3=frenkel_redr_reference_cm3 * 1.0e6,
            vacancy_srh_sigma_n_m2=vacancy_srh_sigma_n_cm2 * 1.0e-4,
            vacancy_srh_sigma_p_m2=vacancy_srh_sigma_p_cm2 * 1.0e-4,
            vacancy_srh_yield=vacancy_srh_yield,
            vacancy_srh_threshold_m3=vacancy_srh_threshold_cm3 * 1.0e6,
            vacancy_srh_scale_m3=(
                None
                if vacancy_srh_scale_cm3 is None
                else vacancy_srh_scale_cm3 * 1.0e6
            ),
            vacancy_srh_thermal_velocity_m_s=vacancy_srh_thermal_velocity_cm_s * 1.0e-2,
            vacancy_mobility_scatter=vacancy_mobility_scatter_V_s_cm * 1.0e-2,
            vacancy_mobility_scatter_n=(
                None
                if vacancy_mobility_scatter_n_V_s_cm is None
                else vacancy_mobility_scatter_n_V_s_cm * 1.0e-2
            ),
            vacancy_mobility_scatter_p=(
                None
                if vacancy_mobility_scatter_p_V_s_cm is None
                else vacancy_mobility_scatter_p_V_s_cm * 1.0e-2
            ),
        )


@dataclass(frozen=True, slots=True)
class IodineInterfaceVacancySRHSpec:
    """Optional heterointerface SRH velocity ``S_if(c_V|_if)`` declaration (M3).

    Associates an adjacent layer interface ``(left_layer_id, right_layer_id)``
    with surface recombination velocities
    ``S_{n,p}(c_V) = S_{n,p,0} + k_{S,{n,p}} * softplus_scaled(c_V - c_th)``
    in SI units [m/s], where ``k_S = sigma_if * v_th * gamma_if`` [m^4/s].
    """

    left_layer_id: str
    right_layer_id: str
    S_n_0_m_s: float = 0.0
    S_p_0_m_s: float = 0.0
    k_S_n_m4_s: float = 0.0
    k_S_p_m4_s: float = 0.0
    threshold_m3: float = 0.0
    scale_m3: float | None = None

    def __post_init__(self) -> None:
        if not self.left_layer_id or not self.right_layer_id:
            raise ContractError("interface_vacancy_srh_requires_layer_ids")
        if self.left_layer_id == self.right_layer_id:
            raise ContractError("interface_vacancy_srh_requires_distinct_layers")
        for name in (
            "S_n_0_m_s",
            "S_p_0_m_s",
            "k_S_n_m4_s",
            "k_S_p_m4_s",
            "threshold_m3",
        ):
            val = float(getattr(self, name))
            if not math.isfinite(val) or val < 0.0:
                raise ContractError(f"{name}_must_be_finite_nonnegative")
            object.__setattr__(self, name, val)
        if self.scale_m3 is not None:
            sc = float(self.scale_m3)
            if not math.isfinite(sc) or sc < 0.0:
                raise ContractError("scale_m3_must_be_finite_nonnegative")
            if self.threshold_m3 > 0.0 and sc <= 0.0:
                raise ContractError("vacancy_interface_srh_threshold_requires_positive_scale")
            object.__setattr__(self, "scale_m3", sc)
        elif self.threshold_m3 > 0.0:
            object.__setattr__(self, "scale_m3", 0.1 * self.threshold_m3)

    @classmethod
    def from_cgs(
        cls,
        left_layer_id: str,
        right_layer_id: str,
        *,
        S_n_0_cm_s: float = 0.0,
        S_p_0_cm_s: float = 0.0,
        k_S_n_cm4_s: float = 0.0,
        k_S_p_cm4_s: float = 0.0,
        threshold_cm3: float = 0.0,
        scale_cm3: float | None = None,
    ) -> IodineInterfaceVacancySRHSpec:
        """Construct SI interface vacancy-SRH spec from CGS units."""
        return cls(
            left_layer_id=left_layer_id,
            right_layer_id=right_layer_id,
            S_n_0_m_s=S_n_0_cm_s * 1.0e-2,
            S_p_0_m_s=S_p_0_cm_s * 1.0e-2,
            k_S_n_m4_s=k_S_n_cm4_s * 1.0e-8,
            k_S_p_m4_s=k_S_p_cm4_s * 1.0e-8,
            threshold_m3=threshold_cm3 * 1.0e6,
            scale_m3=None if scale_cm3 is None else scale_cm3 * 1.0e6,
        )


@dataclass(frozen=True, slots=True)
class IodineBoundaryDeclaration:
    """User-level boundary closure for volatile ``I_2`` escape and contact oxidation."""

    mol_escape_velocity_m_s: float = 0.0
    contact_reaction_mode: ContactReactionMode = "none"
    contact_oxidation_rate_m4_s: float = 0.0
    contact_corrosion_velocity_m_s: float = 0.0


@dataclass(frozen=True, slots=True)
class IodineChemistryDeclaration:
    """Complete iodine chemistry configuration bound to a PreparedDevice."""

    layers: tuple[IodineLayerSpec, ...]
    domain_mode: IodineDomainMode = "absorber_blocking"
    thermodynamic_mode: IodineThermodynamicMode = "wegscheider_detailed_balance"
    reaction_e_order: ReactionEOrder = "bimolecular_n"
    left_boundary: IodineBoundaryDeclaration = field(
        default_factory=IodineBoundaryDeclaration
    )
    right_boundary: IodineBoundaryDeclaration = field(
        default_factory=IodineBoundaryDeclaration
    )
    initialize_equilibrium_split: bool = False
    enforce_spatial_wegscheider: bool = True
    steric_diffusion_only: bool = True
    vacancy_mode: VacancyMode | None = None
    frenkel_lattice_closure: FrenkelLatticeClosure | None = None
    interface_vacancy_srh: tuple[IodineInterfaceVacancySRHSpec, ...] = ()

    def __post_init__(self) -> None:
        items = tuple(self.layers)
        if not items:
            raise ContractError("iodine_chemistry_requires_at_least_one_layer_spec")
        ids = [item.layer_id for item in items]
        if len(set(ids)) != len(ids):
            raise ContractError("duplicate_iodine_layer_id")
        ifaces = tuple(self.interface_vacancy_srh)
        iface_pairs = [(item.left_layer_id, item.right_layer_id) for item in ifaces]
        if len(set(iface_pairs)) != len(iface_pairs):
            raise ContractError("duplicate_interface_vacancy_srh_spec")
        if self.vacancy_mode is not None and self.vacancy_mode not in _VACANCY_MODES:
            raise ContractError("unknown_iodine_vacancy_mode")
        if (
            self.frenkel_lattice_closure is not None
            and self.frenkel_lattice_closure not in _FRENKEL_CLOSURES
        ):
            raise ContractError("unknown_frenkel_lattice_closure")
        layer_modes = {
            item.vacancy_mode for item in items if item.vacancy_mode is not None
        }
        if len(layer_modes) > 1:
            raise ContractError("conflicting_layer_vacancy_modes")
        resolved: VacancyMode
        if self.vacancy_mode is not None:
            if layer_modes and next(iter(layer_modes)) != self.vacancy_mode:
                raise ContractError("conflicting_declaration_and_layer_vacancy_mode")
            resolved = self.vacancy_mode
        elif layer_modes:
            resolved = next(iter(layer_modes))
        else:
            resolved = "static"
        any_vac_rxn = any(
            item.k_f_s_1 > 0.0
            or item.k_minus_f_m3_s > 0.0
            or item.k_g_m3_s > 0.0
            or (item.k_minus_g_m3_s is not None and item.k_minus_g_m3_s > 0.0)
            for item in items
        )
        if any_vac_rxn and resolved != "mobile":
            raise ContractError("dynamic_vacancy_generation_requires_mobile_vacancy_mode")
        any_vac_coupling = bool(ifaces) or any(
            (
                item.vacancy_srh_yield > 0.0
                and (
                    item.vacancy_srh_sigma_n_m2 > 0.0
                    or item.vacancy_srh_sigma_p_m2 > 0.0
                )
            )
            or item.vacancy_mobility_scatter > 0.0
            or (
                item.vacancy_mobility_scatter_n is not None
                and item.vacancy_mobility_scatter_n > 0.0
            )
            or (
                item.vacancy_mobility_scatter_p is not None
                and item.vacancy_mobility_scatter_p > 0.0
            )
            for item in items
        )
        if any_vac_coupling and resolved != "mobile":
            raise ContractError("vacancy_coupling_requires_mobile_vacancy_mode")
        object.__setattr__(self, "layers", items)
        object.__setattr__(self, "interface_vacancy_srh", ifaces)
        object.__setattr__(self, "vacancy_mode", resolved)


def bitton_tessler_2023_table_s1_chemistry(
    *,
    hbl_layer_id: str = "hbl",
    absorber_layer_id: str = "absorber",
    ebl_layer_id: str = "ebl",
    domain_mode: IodineDomainMode = "full_stack_permeable",
    thermodynamic_mode: IodineThermodynamicMode = "wegscheider_detailed_balance",
    reaction_e_order: ReactionEOrder = "bimolecular_n",
    rate_mode: IodineRateParameterization = "explicit_rates",
    perovskite_ka_cm3_s: float = 1.0e-11,
    left_escape_m_s: float = 0.0,
    right_escape_m_s: float = 0.0,
    hbl_volumetric_mol_escape_s_1: float = 0.0,
    perovskite_volumetric_mol_escape_s_1: float = 0.0,
    ebl_volumetric_mol_escape_s_1: float = 0.0,
    left_boundary: IodineBoundaryDeclaration | None = None,
    right_boundary: IodineBoundaryDeclaration | None = None,
    initialize_equilibrium_split: bool = True,
    vacancy_mode: VacancyMode = "static",
    perovskite_D_vacancy_cm2_s: float = 0.0,
    transport_D_vacancy_cm2_s: float = 0.0,
    transport_partition_vacancy: float = 1.0,
    perovskite_k_f_s_1: float = 0.0,
    perovskite_k_minus_f_cm3_s: float = 0.0,
    perovskite_N_lat_cm3: float = 0.0,
    perovskite_k_g_cm3_s: float = 0.0,
    frenkel_lattice_closure: FrenkelLatticeClosure | None = None,
    frenkel_redr_exponent: float = 0.0,
    frenkel_redr_reference_cm3: float = 1.0e14,
    perovskite_vacancy_srh_sigma_n_cm2: float = 0.0,
    perovskite_vacancy_srh_sigma_p_cm2: float = 0.0,
    perovskite_vacancy_srh_yield: float = 0.0,
    perovskite_vacancy_srh_threshold_cm3: float = 0.0,
    perovskite_vacancy_srh_scale_cm3: float | None = None,
    perovskite_vacancy_mobility_scatter_V_s_cm: float = 0.0,
    hbl_vacancy_mobility_scatter_V_s_cm: float = 0.0,
    ebl_vacancy_mobility_scatter_V_s_cm: float = 0.0,
    interface_vacancy_srh: tuple[IodineInterfaceVacancySRHSpec, ...] = (),
) -> IodineChemistryDeclaration:
    """Return Bitton & Tessler (2023) SI Table S1 iodine parameters."""
    unreactive = float(perovskite_ka_cm3_s) == 0.0
    eff_rate_mode: IodineRateParameterization = (
        "explicit_rates" if unreactive else rate_mode
    )
    pvk = IodineLayerSpec.from_cgs(
        absorber_layer_id,
        D_minus_cm2_s=1.0e-8,
        D_atom_cm2_s=1.0e-8,
        D_mol_cm2_s=1.0e-9,
        initial_iodide_cm3=1.0e18,
        compensating_donor_cm3=1.0e18,
        rate_mode=eff_rate_mode,
        k_a_cm3_s=0.0 if unreactive else perovskite_ka_cm3_s,
        k_b_s_1=0.0 if unreactive else 3.0e5,
        k_c_cm3_s=0.0 if unreactive else 5.0e-7,
        k_d_cm3_s=0.0 if unreactive else 5.0e-15,
        k_e_cm3_s=0.0 if unreactive else 1.3e-8,
        capture_radius_nm=0.2,
        K_diss_cm3=1.0e8,
        n_e_star_cm3=1.0e8,
        volumetric_mol_escape_s_1=perovskite_volumetric_mol_escape_s_1,
        D_vacancy_cm2_s=perovskite_D_vacancy_cm2_s,
        k_f_s_1=perovskite_k_f_s_1,
        k_minus_f_cm3_s=perovskite_k_minus_f_cm3_s,
        N_lat_cm3=perovskite_N_lat_cm3,
        k_g_cm3_s=perovskite_k_g_cm3_s,
        frenkel_redr_exponent=frenkel_redr_exponent,
        frenkel_redr_reference_cm3=frenkel_redr_reference_cm3,
        vacancy_srh_sigma_n_cm2=perovskite_vacancy_srh_sigma_n_cm2,
        vacancy_srh_sigma_p_cm2=perovskite_vacancy_srh_sigma_p_cm2,
        vacancy_srh_yield=perovskite_vacancy_srh_yield,
        vacancy_srh_threshold_cm3=perovskite_vacancy_srh_threshold_cm3,
        vacancy_srh_scale_cm3=perovskite_vacancy_srh_scale_cm3,
        vacancy_mobility_scatter_V_s_cm=perovskite_vacancy_mobility_scatter_V_s_cm,
    )
    if domain_mode == "absorber_blocking":
        layers: tuple[IodineLayerSpec, ...] = (pvk,)
    else:
        hbl = IodineLayerSpec.from_cgs(
            hbl_layer_id,
            D_minus_cm2_s=1.0e-12,
            D_atom_cm2_s=1.0e-12,
            D_mol_cm2_s=1.0e-13,
            initial_iodide_cm3=0.0,
            compensating_donor_cm3=0.0,
            rate_mode=eff_rate_mode,
            k_a_cm3_s=0.0 if unreactive else 6.5e-13,
            k_b_s_1=0.0 if unreactive else 6.0e3,
            k_c_cm3_s=0.0 if unreactive else 2.5e-11,
            k_d_cm3_s=0.0 if unreactive else 5.0e-19,
            k_e_cm3_s=0.0 if unreactive else 1.3e-10,
            capture_radius_nm=0.2,
            K_diss_cm3=1.0e8,
            n_e_star_cm3=1.0e6,
            volumetric_mol_escape_s_1=hbl_volumetric_mol_escape_s_1,
            D_vacancy_cm2_s=transport_D_vacancy_cm2_s,
            partition_vacancy=transport_partition_vacancy,
            vacancy_mobility_scatter_V_s_cm=hbl_vacancy_mobility_scatter_V_s_cm,
        )
        ebl = IodineLayerSpec.from_cgs(
            ebl_layer_id,
            D_minus_cm2_s=1.0e-12,
            D_atom_cm2_s=1.0e-12,
            D_mol_cm2_s=1.0e-13,
            initial_iodide_cm3=0.0,
            compensating_donor_cm3=0.0,
            rate_mode=eff_rate_mode,
            k_a_cm3_s=0.0 if unreactive else 6.5e-13,
            k_b_s_1=0.0 if unreactive else 6.0e-12,
            k_c_cm3_s=0.0 if unreactive else 2.5e-11,
            k_d_cm3_s=0.0 if unreactive else 5.0e-19,
            k_e_cm3_s=0.0 if unreactive else 1.3e-10,
            capture_radius_nm=0.2,
            K_diss_cm3=1.0e8,
            n_e_star_cm3=1.0e6,
            volumetric_mol_escape_s_1=ebl_volumetric_mol_escape_s_1,
            D_vacancy_cm2_s=transport_D_vacancy_cm2_s,
            partition_vacancy=transport_partition_vacancy,
            vacancy_mobility_scatter_V_s_cm=ebl_vacancy_mobility_scatter_V_s_cm,
        )
        layers = (hbl, pvk, ebl)
    lb = (
        IodineBoundaryDeclaration(mol_escape_velocity_m_s=left_escape_m_s)
        if left_boundary is None
        else left_boundary
    )
    rb = (
        IodineBoundaryDeclaration(mol_escape_velocity_m_s=right_escape_m_s)
        if right_boundary is None
        else right_boundary
    )
    return IodineChemistryDeclaration(
        layers=layers,
        domain_mode=domain_mode,
        thermodynamic_mode=thermodynamic_mode,
        reaction_e_order=reaction_e_order,
        left_boundary=lb,
        right_boundary=rb,
        initialize_equilibrium_split=initialize_equilibrium_split and not unreactive,
        vacancy_mode=vacancy_mode,
        frenkel_lattice_closure=frenkel_lattice_closure,
        interface_vacancy_srh=interface_vacancy_srh,
    )


def _default_positive_maps(
    m_count: int,
    initial_iodide_m3: np.ndarray,
    site_limit_m3: np.ndarray | None,
) -> tuple[SpeciesCoordinateMap, SpeciesCoordinateMap, SpeciesCoordinateMap]:
    max_iodide = max(float(np.max(initial_iodide_m3)), 1.0e20)
    if site_limit_m3 is not None:
        eff_init = np.maximum(initial_iodide_m3, 1.0e6)
        theta = np.clip(eff_init / site_limit_m3, 1.0e-18, 0.999999)
        logit_ref = np.log(theta) - np.log1p(-theta)
        iodide_map: SpeciesCoordinateMap = BoundedSpeciesMap(
            site_limit_m3=site_limit_m3,
            logit_reference=logit_ref,
            vacuum_floor_m3=1.0,
        )
    else:
        iodide_map = SoftplusSpeciesMap(
            scale_m3=np.full(m_count, max_iodide * 0.1),
            vacuum_floor_m3=1.0,
        )
    s_0 = max(max_iodide * 1.0e-5, 1.0e17)
    atom_map = SoftplusSpeciesMap(
        scale_m3=np.full(m_count, s_0),
        vacuum_floor_m3=1.0,
    )
    s_2 = max(max_iodide * 1.0e-8, 1.0e14)
    mol_map = SoftplusSpeciesMap(
        scale_m3=np.full(m_count, s_2),
        vacuum_floor_m3=1.0,
    )
    return iodide_map, atom_map, mol_map


def _default_vacancy_map(
    m_count: int,
    initial_vacancy_m3: np.ndarray,
    vacancy_site_limit_m3: np.ndarray | None,
) -> SpeciesCoordinateMap:
    max_vac = max(float(np.max(initial_vacancy_m3)), 1.0e20)
    if vacancy_site_limit_m3 is not None:
        eff_init = np.maximum(initial_vacancy_m3, 1.0e6)
        theta = np.clip(eff_init / vacancy_site_limit_m3, 1.0e-18, 0.999999)
        logit_ref = np.log(theta) - np.log1p(-theta)
        return BoundedSpeciesMap(
            site_limit_m3=vacancy_site_limit_m3,
            logit_reference=logit_ref,
            vacuum_floor_m3=1.0,
        )
    return SoftplusSpeciesMap(
        scale_m3=np.full(m_count, max_vac * 0.1),
        vacuum_floor_m3=1.0,
    )


def compile_iodine_device_1d(
    prepared: PreparedDevice,
    chemistry: IodineChemistryDeclaration,
    *,
    intervals_per_layer: int | Sequence[int] = 40,
    te_softness: float = 0.02,
    te_regularization_mode: TERegularizationName = "legacy_logistic",
    optical_model: Literal["beer_lambert", "beer_lambert_spectral", "tmm"] | None = None,
    dielectric_rule: str | None = None,
    geometry_name: str | None = None,
    band_step_mode: str = LEGACY_SUMMED_POTENTIAL_V1,
    allow_legacy_benchmark_deck: bool = False,
) -> CompiledIodineDevice1D:
    """Compile a PreparedDevice and IodineChemistryDeclaration into a 1D system."""
    if not isinstance(prepared, PreparedDevice):
        raise TypeError("compile_iodine_device_1d requires a PreparedDevice")
    if not isinstance(chemistry, IodineChemistryDeclaration):
        raise TypeError(
            "compile_iodine_device_1d requires an IodineChemistryDeclaration"
        )

    elec_layers = tuple(
        layer for layer in prepared.layers if layer.role != "substrate"
    )
    layer_ids = tuple(layer.id for layer in elec_layers)
    spec_by_id = {spec.layer_id: spec for spec in chemistry.layers}

    domain_layer_ids: tuple[str, ...]
    if chemistry.domain_mode == "absorber_blocking":
        if len(chemistry.layers) != 1:
            raise CapabilityError(
                "absorber_blocking mode requires exactly one IodineLayerSpec"
            )
        target_id = chemistry.layers[0].layer_id
        if target_id not in layer_ids:
            raise CapabilityError(
                f"absorber_blocking layer {target_id!r} not in electrical stack"
            )
        domain_layer_ids = (target_id,)
    else:
        if set(spec_by_id) != set(layer_ids):
            raise CapabilityError(
                "full_stack_permeable mode requires an IodineLayerSpec for every "
                f"non-substrate electrical layer {layer_ids}"
            )
        domain_layer_ids = layer_ids

    # Project out legacy mobile-ion parameters from the electronic component
    projection = prepared.to_input().editing_data()
    for layer_dict in projection["layers"]:
        for key in ("P0", "P0_neg", "D_ion", "D_ion_neg"):
            layer_dict.setdefault("parameters", {})[key] = 0.0
    for key in ("ion_steric_diffusion_only", "ion_steric_shared_site"):
        projection.setdefault("settings", {})[key] = False
    component_prepared = resolve_device(
        DeviceInput.model_validate(projection),
        prepared.defaults,
        prepared.resources,
        sources=prepared.sources,
    )
    component = compile_device_1d(
        component_prepared,
        intervals_per_layer=intervals_per_layer,
        te_softness=te_softness,
        te_regularization_mode=te_regularization_mode,
        optical_model=optical_model,
        dielectric_rule=dielectric_rule,
        geometry_name=geometry_name,
        band_step_mode=band_step_mode,
        allow_legacy_benchmark_deck=allow_legacy_benchmark_deck,
    )

    temp_K = component.parameters.temperature_K
    n_count = component.node_count
    planes = component.geometry.interfaces

    # Resolve layer node spans [left_l, right_l] on the shared-node electrical grid
    layer_spans: list[tuple[str, int, int]] = []
    for l_idx, l_id in enumerate(layer_ids):
        left = 0 if l_idx == 0 else planes[l_idx - 1].shared_node
        right = n_count - 1 if l_idx == len(layer_ids) - 1 else planes[l_idx].shared_node
        if left is None or right is None:
            raise CapabilityError(
                "iodine 1D compiler requires shared electrostatic interface nodes"
            )
        layer_spans.append((l_id, int(left), int(right)))

    if chemistry.domain_mode == "absorber_blocking":
        target_id = domain_layer_ids[0]
        _, left_idx, right_idx = next(
            item for item in layer_spans if item[0] == target_id
        )
        chem_indices: NDArray[np.intp] = np.arange(left_idx, right_idx + 1, dtype=np.intp)
        active_spans = [(target_id, 0, int(chem_indices.size) - 1)]
    else:
        chem_indices = np.arange(n_count, dtype=np.intp)
        active_spans = layer_spans

    chem_geometry = (
        physical_half_endpoint_geometry(component.nodes_m[chem_indices])
        if component.geometry.name == PHYSICAL_HALF_ENDPOINT_V2
        else half_endpoint_geometry(component.nodes_m[chem_indices])
    )

    m_count = chem_geometry.node_count
    m_faces = m_count - 1
    chem_nodes_m = chem_geometry.nodes_m
    chem_dx = np.diff(chem_nodes_m)
    chem_volumes = chem_geometry.cell_measures_m

    # Accumulate cell-measure-weighted quantities per layer so shared interface
    # nodes conserve exact layer sheet inventories and reaction integrals!
    comp_donor: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    init_cm: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    init_c0: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    init_c2: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    init_cv: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_a: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_b: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_c: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_d: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_e: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_e3: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_diss: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    n_star: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    vol_esc: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_f_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_mf_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    n_lat_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    n_lat_w: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_g_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    k_mg_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    redr_exp_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    redr_ref_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    srh_kn_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    srh_kp_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    srh_th_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    srh_sc_arr: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    srh_act_w: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)
    mob_alpha_e_faces: NDArray[np.float64] = np.zeros(n_count - 1, dtype=np.float64)
    mob_alpha_h_faces: NDArray[np.float64] = np.zeros(n_count - 1, dtype=np.float64)
    w_accum: NDArray[np.float64] = np.zeros(m_count, dtype=np.float64)

    d_minus_faces: NDArray[np.float64] = np.zeros(m_faces, dtype=np.float64)
    d_atom_faces: NDArray[np.float64] = np.zeros(m_faces, dtype=np.float64)
    d_mol_faces: NDArray[np.float64] = np.zeros(m_faces, dtype=np.float64)
    d_vac_faces: NDArray[np.float64] = np.zeros(m_faces, dtype=np.float64)
    part_minus_nodes: NDArray[np.float64] = np.ones(m_count, dtype=np.float64)
    part_atom_nodes: NDArray[np.float64] = np.ones(m_count, dtype=np.float64)
    part_mol_nodes: NDArray[np.float64] = np.ones(m_count, dtype=np.float64)
    part_vac_nodes: NDArray[np.float64] = np.ones(m_count, dtype=np.float64)

    has_steric = any(spec.iodide_site_limit_m3 is not None for spec in chemistry.layers)
    if has_steric and not all(
        spec.iodide_site_limit_m3 is not None for spec in chemistry.layers
    ):
        raise CapabilityError(
            "iodide_site_limit_m3 must be set on all active layers or none"
        )
    site_limit: NDArray[np.float64] | None = (
        np.zeros(m_count, dtype=np.float64) if has_steric else None
    )

    has_vac_steric = any(
        spec.vacancy_site_limit_m3 is not None for spec in chemistry.layers
    )
    if has_vac_steric and not all(
        spec.vacancy_site_limit_m3 is not None for spec in chemistry.layers
    ):
        raise CapabilityError(
            "vacancy_site_limit_m3 must be set on all active layers or none"
        )
    vac_site_limit: NDArray[np.float64] | None = (
        np.zeros(m_count, dtype=np.float64) if has_vac_steric else None
    )

    d_elec_chem = component.parameters.electron_diffusivity_m2_s[chem_indices]
    d_hole_chem = component.parameters.hole_diffusivity_m2_s[chem_indices]
    d_e_faces_comp = component.electron_diffusivity_faces_m2_s
    d_h_faces_comp = component.hole_diffusivity_faces_m2_s
    vt_comp = component.thermal_voltage_V
    active_layer_ids = {item[0] for item in active_spans}
    for raw_spec in chemistry.layers:
        if raw_spec.layer_id in active_layer_ids:
            continue
        if raw_spec.vacancy_srh_yield > 0.0 and (
            raw_spec.vacancy_srh_sigma_n_m2 > 0.0
            or raw_spec.vacancy_srh_sigma_p_m2 > 0.0
        ):
            raise ContractError("vacancy_srh_coupling_requires_active_chem_layer")
        if (
            raw_spec.vacancy_mobility_scatter > 0.0
            or (
                raw_spec.vacancy_mobility_scatter_n is not None
                and raw_spec.vacancy_mobility_scatter_n > 0.0
            )
            or (
                raw_spec.vacancy_mobility_scatter_p is not None
                and raw_spec.vacancy_mobility_scatter_p > 0.0
            )
        ):
            raise ContractError("vacancy_mobility_scatter_requires_active_chem_layer")

    for l_id, c_left, c_right in active_spans:
        spec = spec_by_id[l_id]
        # Sub-cell half-interval weights inside layer [c_left, c_right]
        sub_w: NDArray[np.float64] = np.zeros(c_right - c_left + 1, dtype=np.float64)
        layer_dx = chem_dx[c_left:c_right]
        sub_w[:-1] += 0.5 * layer_dx
        sub_w[1:] += 0.5 * layer_dx
        sl = slice(c_left, c_right + 1)

        dm_T = ion_diffusivity_at_temperature(
            spec.D_minus_m2_s, temp_K, spec.E_a_minus_eV
        )
        d0_T = ion_diffusivity_at_temperature(
            spec.D_atom_m2_s, temp_K, spec.E_a_atom_eV
        )
        d2_T = ion_diffusivity_at_temperature(
            spec.D_mol_m2_s, temp_K, spec.E_a_mol_eV
        )
        dv_T = ion_diffusivity_at_temperature(
            spec.D_vacancy_m2_s, temp_K, spec.E_a_vacancy_eV
        )
        d_minus_faces[c_left:c_right] = dm_T
        d_atom_faces[c_left:c_right] = d0_T
        d_mol_faces[c_left:c_right] = d2_T
        d_vac_faces[c_left:c_right] = dv_T

        if spec.rate_mode == "smoluchowski_capture_radius":
            ka_nodes = (
                np.full(sub_w.size, spec.k_a_m3_s)
                if spec.k_a_m3_s > 0.0
                else smoluchowski_rate_m3_s(
                    dm_T, d_hole_chem[sl], spec.capture_radius_m
                )
            )
            kc_nodes = smoluchowski_rate_m3_s(
                d0_T, d_elec_chem[sl], spec.capture_radius_m
            )
            kd_nodes = smoluchowski_rate_m3_s(d0_T, d0_T, spec.capture_radius_m)
            ke_nodes = smoluchowski_rate_m3_s(
                d2_T, d_elec_chem[sl], spec.capture_radius_m
            )
        else:
            ka_nodes = np.full(sub_w.size, spec.k_a_m3_s)
            kc_nodes = np.full(sub_w.size, spec.k_c_m3_s)
            kd_nodes = np.full(sub_w.size, spec.k_d_m3_s)
            ke_nodes = np.full(sub_w.size, spec.k_e_m3_s)

        assert spec.compensating_donor_m3 is not None and spec.initial_vacancy_m3 is not None
        w_accum[sl] += sub_w
        comp_donor[sl] += sub_w * spec.compensating_donor_m3
        init_cm[sl] += sub_w * spec.initial_iodide_m3
        init_c0[sl] += sub_w * spec.initial_atom_m3
        init_c2[sl] += sub_w * spec.initial_mol_m3
        init_cv[sl] += sub_w * spec.initial_vacancy_m3
        k_a[sl] += sub_w * ka_nodes
        k_b[sl] += sub_w * spec.k_b_s_1
        k_c[sl] += sub_w * kc_nodes
        k_d[sl] += sub_w * kd_nodes
        k_e[sl] += sub_w * ke_nodes
        k_e3[sl] += sub_w * spec.k_e_3body_m6_s
        k_diss[sl] += sub_w * spec.K_diss_m3
        n_star[sl] += sub_w * spec.n_e_star_m3
        vol_esc[sl] += sub_w * spec.volumetric_mol_escape_s_1
        k_f_arr[sl] += sub_w * spec.k_f_s_1
        k_mf_arr[sl] += sub_w * spec.k_minus_f_m3_s
        if spec.N_lat_m3 > 0.0:
            n_lat_arr[sl] += sub_w * spec.N_lat_m3
            n_lat_w[sl] += sub_w
        k_g_arr[sl] += sub_w * spec.k_g_m3_s
        if spec.k_minus_g_m3_s is not None:
            k_mg_arr[sl] += sub_w * spec.k_minus_g_m3_s
        redr_exp_arr[sl] += sub_w * spec.frenkel_redr_exponent
        redr_ref_arr[sl] += sub_w * spec.frenkel_redr_reference_m3
        k_srh_n = (
            spec.vacancy_srh_sigma_n_m2
            * spec.vacancy_srh_thermal_velocity_m_s
            * spec.vacancy_srh_yield
        )
        k_srh_p = (
            spec.vacancy_srh_sigma_p_m2
            * spec.vacancy_srh_thermal_velocity_m_s
            * spec.vacancy_srh_yield
        )
        srh_kn_arr[sl] += sub_w * k_srh_n
        srh_kp_arr[sl] += sub_w * k_srh_p
        if k_srh_n > 0.0 or k_srh_p > 0.0:
            srh_th_arr[sl] += sub_w * spec.vacancy_srh_threshold_m3
            srh_sc_arr[sl] += sub_w * (
                0.0 if spec.vacancy_srh_scale_m3 is None else spec.vacancy_srh_scale_m3
            )
            srh_act_w[sl] += sub_w
        beta_n = (
            spec.vacancy_mobility_scatter
            if spec.vacancy_mobility_scatter_n is None
            else spec.vacancy_mobility_scatter_n
        )
        beta_p = (
            spec.vacancy_mobility_scatter
            if spec.vacancy_mobility_scatter_p is None
            else spec.vacancy_mobility_scatter_p
        )
        if beta_n > 0.0 or beta_p > 0.0:
            e_l = int(chem_indices[c_left])
            e_r = int(chem_indices[c_right])
            mob_alpha_e_faces[e_l:e_r] = (d_e_faces_comp[e_l:e_r] / vt_comp) * beta_n
            mob_alpha_h_faces[e_l:e_r] = (d_h_faces_comp[e_l:e_r] / vt_comp) * beta_p
        if site_limit is not None:
            assert spec.iodide_site_limit_m3 is not None
            site_limit[sl] += sub_w * spec.iodide_site_limit_m3
        if vac_site_limit is not None:
            assert spec.vacancy_site_limit_m3 is not None
            vac_site_limit[sl] += sub_w * spec.vacancy_site_limit_m3

        # Interior nodes take exact layer partition; shared heterointerface node
        # takes geometric mean so total chemical step across both adjacent faces
        # equals ln(K_part_right / K_part_left) identically!
        part_minus_nodes[c_left + 1 : c_right] = spec.partition_minus
        part_atom_nodes[c_left + 1 : c_right] = spec.partition_atom
        part_mol_nodes[c_left + 1 : c_right] = spec.partition_mol
        part_vac_nodes[c_left + 1 : c_right] = spec.partition_vacancy

    # Endpoint & shared interface partition geometric means
    first_spec = spec_by_id[active_spans[0][0]]
    last_spec = spec_by_id[active_spans[-1][0]]
    part_minus_nodes[0] = first_spec.partition_minus
    part_atom_nodes[0] = first_spec.partition_atom
    part_mol_nodes[0] = first_spec.partition_mol
    part_vac_nodes[0] = first_spec.partition_vacancy
    part_minus_nodes[-1] = last_spec.partition_minus
    part_atom_nodes[-1] = last_spec.partition_atom
    part_mol_nodes[-1] = last_spec.partition_mol
    part_vac_nodes[-1] = last_spec.partition_vacancy
    for span_i in range(len(active_spans) - 1):
        shared_c = active_spans[span_i][2]
        sp_l = spec_by_id[active_spans[span_i][0]]
        sp_r = spec_by_id[active_spans[span_i + 1][0]]
        part_minus_nodes[shared_c] = math.sqrt(
            sp_l.partition_minus * sp_r.partition_minus
        )
        part_atom_nodes[shared_c] = math.sqrt(sp_l.partition_atom * sp_r.partition_atom)
        part_mol_nodes[shared_c] = math.sqrt(sp_l.partition_mol * sp_r.partition_mol)
        part_vac_nodes[shared_c] = math.sqrt(
            sp_l.partition_vacancy * sp_r.partition_vacancy
        )

    # Normalize accumulated cell integrals by chem_volumes
    # (note: on physical_half_endpoint_v2 vs half_endpoint_v1 w_accum matches chem_volumes)
    inv_w = 1.0 / w_accum
    comp_donor *= inv_w
    init_cm *= inv_w
    init_c0 *= inv_w
    init_c2 *= inv_w
    init_cv *= inv_w
    k_a *= inv_w
    k_b *= inv_w
    k_c *= inv_w
    k_d *= inv_w
    k_e *= inv_w
    k_e3 *= inv_w
    k_diss *= inv_w
    n_star *= inv_w
    vol_esc *= inv_w
    k_f_arr *= inv_w
    k_mf_arr *= inv_w
    n_lat_arr = np.where(n_lat_w > 0.0, n_lat_arr / np.where(n_lat_w > 0.0, n_lat_w, 1.0), 0.0)
    k_g_arr *= inv_w
    k_mg_arr *= inv_w
    redr_exp_arr *= inv_w
    redr_ref_arr *= inv_w
    srh_kn_arr *= inv_w
    srh_kp_arr *= inv_w
    safe_srh_w = np.where(srh_act_w > 0.0, srh_act_w, 1.0)
    srh_th_arr = np.where(srh_act_w > 0.0, srh_th_arr / safe_srh_w, 0.0)
    srh_sc_arr = np.where(srh_act_w > 0.0, srh_sc_arr / safe_srh_w, 0.0)
    for span_i in range(len(active_spans) - 1):
        shared_c = active_spans[span_i][2]
        sp_l = spec_by_id[active_spans[span_i][0]]
        sp_r = spec_by_id[active_spans[span_i + 1][0]]
        if (
            sp_l.volumetric_mol_escape_s_1 == 0.0
            or sp_r.volumetric_mol_escape_s_1 == 0.0
        ):
            vol_esc[shared_c] = 0.0
    if site_limit is not None:
        site_limit *= inv_w
    if vac_site_limit is not None:
        vac_site_limit *= inv_w

    # Harmonic smoothing at faces adjacent to layer transitions if needed
    # (each face already lies inside one layer with uniform layer diffusivity;
    # validate via harmonic_face_diffusivity_m2_s for strict finiteness).
    d_minus_faces = harmonic_face_diffusivity_m2_s(d_minus_faces, d_minus_faces)
    d_atom_faces = harmonic_face_diffusivity_m2_s(d_atom_faces, d_atom_faces)
    d_mol_faces = harmonic_face_diffusivity_m2_s(d_mol_faces, d_mol_faces)
    d_vac_faces = harmonic_face_diffusivity_m2_s(d_vac_faces, d_vac_faces)

    log_part_minus = np.log(part_minus_nodes[1:] / part_minus_nodes[:-1])
    log_part_atom = np.log(part_atom_nodes[1:] / part_atom_nodes[:-1])
    log_part_mol = np.log(part_mol_nodes[1:] / part_mol_nodes[:-1])
    log_part_vac = np.log(part_vac_nodes[1:] / part_vac_nodes[:-1])

    has_any_vac_rxn = bool(
        np.any(k_f_arr > 0.0)
        or np.any(k_mf_arr > 0.0)
        or np.any(k_g_arr > 0.0)
        or np.any(k_mg_arr > 0.0)
    )
    has_explicit_kmg = any(
        spec_by_id[l_id].k_minus_g_m3_s is not None for l_id, _, _ in active_spans
    )
    has_vac_partition = bool(np.any(log_part_vac != 0.0))
    all_active_have_nlat = all(
        spec_by_id[l_id].N_lat_m3 > 0.0 for l_id, _, _ in active_spans
    )

    resolved_frenkel_closure: FrenkelLatticeClosure = "finite_site_depletion"
    if has_any_vac_rxn:
        if chemistry.frenkel_lattice_closure is not None:
            resolved_frenkel_closure = chemistry.frenkel_lattice_closure
            if (
                resolved_frenkel_closure == "finite_site_depletion"
                and vac_site_limit is None
                and not has_vac_partition
                and all_active_have_nlat
                and chemistry.steric_diffusion_only
            ):
                vac_site_limit = n_lat_arr.copy()
        elif (
            not has_vac_partition
            and all_active_have_nlat
            and chemistry.steric_diffusion_only
            and (
                vac_site_limit is None
                or np.allclose(vac_site_limit, n_lat_arr, rtol=1.0e-12, atol=0.0)
            )
        ):
            resolved_frenkel_closure = "finite_site_depletion"
            if vac_site_limit is None:
                vac_site_limit = n_lat_arr.copy()
        else:
            resolved_frenkel_closure = "dilute_constant_lattice"

    ni_sq_chem = component.parameters.intrinsic_product_m6[chem_indices]
    n1_override: np.ndarray | None = None
    if (
        chemistry.thermodynamic_mode == "wegscheider_detailed_balance"
        and chemistry.enforce_spatial_wegscheider
        and np.any((k_a > 0.0) & (k_b > 0.0))
    ):
        # Anchor vacuum I^0/I^- redox level and I_2 dissociation free energy to
        # the primary absorber (or highest initial-iodine layer) so dark thermal
        # equilibrium satisfies zero net flux AND zero net reaction simultaneously
        # across all interior and shared heterointerface nodes.
        ref_span = max(
            active_spans,
            key=lambda item: spec_by_id[item[0]].initial_iodide_m3,
        )
        ref_mid = (ref_span[1] + ref_span[2]) // 2
        n1_ref = float((k_a[ref_mid] * ni_sq_chem[ref_mid]) / k_b[ref_mid])
        kdiss_ref = float(k_diss[ref_mid])
        n_ref_chem = component.reference_electron_density_m3[chem_indices]
        phi_ref_chem = component.reference_potential_V[chem_indices]
        vt_V = component.thermal_voltage_V
        rel_pm = part_minus_nodes / part_minus_nodes[ref_mid]
        rel_p0 = part_atom_nodes / part_atom_nodes[ref_mid]
        rel_p2 = part_mol_nodes / part_mol_nodes[ref_mid]
        n1_spatial = (
            n1_ref
            * (rel_p0 / rel_pm)
            * (n_ref_chem / n_ref_chem[ref_mid])
            * np.exp(-(phi_ref_chem - phi_ref_chem[ref_mid]) / vt_V)
        )
        active_mask = k_a > 0.0
        k_b = np.where(active_mask, (k_a * ni_sq_chem) / n1_spatial, 0.0)
        n1_override = np.where(active_mask, n1_spatial, 0.0)
        k_diss = kdiss_ref * ((rel_p0 * rel_p0) / rel_p2)

        if (
            has_any_vac_rxn
            and resolved_frenkel_closure == "dilute_constant_lattice"
            and k_f_arr[ref_mid] > 0.0
            and k_mf_arr[ref_mid] > 0.0
            and n_lat_arr[ref_mid] > 0.0
        ):
            rel_pv = part_vac_nodes / part_vac_nodes[ref_mid]
            k_fr_ref = float(
                (k_f_arr[ref_mid] * n_lat_arr[ref_mid]) / k_mf_arr[ref_mid]
            )
            act_fr = (k_mf_arr > 0.0) & (n_lat_arr > 0.0)
            k_fr_spatial = k_fr_ref * rel_pm * rel_pv
            k_f_arr = np.where(
                act_fr,
                (k_mf_arr * k_fr_spatial) / np.where(act_fr, n_lat_arr, 1.0),
                0.0,
            )

    kinetics = IodineKineticsParameters(
        k_a_m3_s=k_a,
        k_b_s_1=k_b,
        k_c_m3_s=k_c,
        k_d_m3_s=k_d,
        k_e_m3_s=k_e,
        k_e_3body_m6_s=k_e3,
        n_i_sq_m6=ni_sq_chem,
        K_diss_m3=k_diss,
        n_e_star_m3=n_star,
        n_1_iodine_m3=n1_override,
        thermodynamic_mode=chemistry.thermodynamic_mode,
        reaction_e_order=chemistry.reaction_e_order,
        k_f_s_1=k_f_arr if has_any_vac_rxn else None,
        k_minus_f_m3_s=k_mf_arr if has_any_vac_rxn else None,
        N_lat_m3=n_lat_arr if has_any_vac_rxn else None,
        k_g_m3_s=k_g_arr if has_any_vac_rxn else None,
        k_minus_g_m3_s=(
            k_mg_arr if (has_any_vac_rxn and has_explicit_kmg) else None
        ),
        frenkel_lattice_closure=resolved_frenkel_closure,
        frenkel_redr_exponent=redr_exp_arr if has_any_vac_rxn else None,
        frenkel_redr_reference_m3=redr_ref_arr if has_any_vac_rxn else None,
    )

    if (
        chemistry.initialize_equilibrium_split
        and chemistry.thermodynamic_mode == "wegscheider_detailed_balance"
    ):
        eq_res = solve_equilibrium(component, options=SteadyOptions())
        n_eq = eq_res.state.electron_density_m3[chem_indices]
        tot_i = init_cm + init_c0 + 2.0 * init_c2
        if kinetics.has_vacancy_reactions:
            init_cm, init_c0, init_c2, init_cv = (
                equilibrium_iodine_vacancy_populations_m3(
                    tot_i - init_cv,
                    n_eq,
                    kinetics,
                    fallback_vacancy_m3=init_cv,
                )
            )
        else:
            init_cm, init_c0, init_c2 = equilibrium_iodine_populations_m3(
                tot_i, n_eq, kinetics
            )

    scale_ref = (
        init_cm + init_c0 + 2.0 * init_c2
        if chemistry.initialize_equilibrium_split
        else init_cm
    )
    iodide_map, atom_map, mol_map = _default_positive_maps(
        m_count, np.asarray(scale_ref, dtype=np.float64), site_limit
    )

    reversible_ct = chemistry.thermodynamic_mode == "wegscheider_detailed_balance"
    p1_left = (
        float(k_b[0] / k_a[0]) if k_a[0] > 0.0 and k_b[0] > 0.0 else 0.0
    )
    p1_right = (
        float(k_b[-1] / k_a[-1]) if k_a[-1] > 0.0 and k_b[-1] > 0.0 else 0.0
    )
    left_port = IodineBoundaryPortSpec(
        side="left",
        chem_node=0,
        elec_node=int(chem_indices[0]),
        outward_normal=-1,
        mol_escape_velocity_m_s=chemistry.left_boundary.mol_escape_velocity_m_s,
        contact_reaction_mode=chemistry.left_boundary.contact_reaction_mode,
        contact_oxidation_rate_m4_s=chemistry.left_boundary.contact_oxidation_rate_m4_s,
        contact_corrosion_velocity_m_s=chemistry.left_boundary.contact_corrosion_velocity_m_s,
        p1_iodine_m3=p1_left,
        reversible_contact=reversible_ct
        and chemistry.left_boundary.contact_reaction_mode == "hole_oxidation_to_I0",
    )
    right_port = IodineBoundaryPortSpec(
        side="right",
        chem_node=m_count - 1,
        elec_node=int(chem_indices[-1]),
        outward_normal=1,
        mol_escape_velocity_m_s=chemistry.right_boundary.mol_escape_velocity_m_s,
        contact_reaction_mode=chemistry.right_boundary.contact_reaction_mode,
        contact_oxidation_rate_m4_s=chemistry.right_boundary.contact_oxidation_rate_m4_s,
        contact_corrosion_velocity_m_s=chemistry.right_boundary.contact_corrosion_velocity_m_s,
        p1_iodine_m3=p1_right,
        reversible_contact=reversible_ct
        and chemistry.right_boundary.contact_reaction_mode == "hole_oxidation_to_I0",
    )
    for bport in (left_port, right_port):
        if (
            bport.contact_reaction_mode == "metal_faradaic_corrosion"
            and bport.elec_node not in (0, n_count - 1)
        ):
            raise CapabilityError(
                "metal_faradaic_corrosion requires an external electrode boundary"
            )

    manifest = {
        "schema": IODINE_COMPILER_SCHEMA,
        "original_prepared_sha256": prepared.content_sha256,
        "electronic_component_sha256": component.identity,
        "domain_mode": chemistry.domain_mode,
        "domain_layer_ids": list(domain_layer_ids),
        "chem_node_indices": chem_indices.tolist(),
        "chem_volumes_m": chem_volumes.tolist(),
        "kinetics_identity": kinetics.identity,
        "maps": [iodide_map.identity, atom_map.identity, mol_map.identity],
        "left_boundary": {
            "escape": left_port.mol_escape_velocity_m_s,
            "mode": left_port.contact_reaction_mode,
            "rate": left_port.contact_oxidation_rate_m4_s,
        },
        "right_boundary": {
            "escape": right_port.mol_escape_velocity_m_s,
            "mode": right_port.contact_reaction_mode,
            "rate": right_port.contact_oxidation_rate_m4_s,
        },
        "scientific_qualification": False,
    }
    assert chemistry.vacancy_mode is not None
    vac_mode: VacancyMode = chemistry.vacancy_mode
    vac_map: SpeciesCoordinateMap | None = (
        _default_vacancy_map(m_count, init_cv, vac_site_limit)
        if vac_mode == "mobile"
        else None
    )

    # Compile optional M3 local vacancy-to-electronic coupling parameters
    has_bulk_vac_srh = bool(np.any(srh_kn_arr > 0.0) or np.any(srh_kp_arr > 0.0))
    has_mob_vac_scatter = bool(
        np.any(mob_alpha_e_faces > 0.0) or np.any(mob_alpha_h_faces > 0.0)
    )
    has_iface_vac_srh = len(chemistry.interface_vacancy_srh) > 0
    vac_coupling: VacancyCouplingParameters1D | None = None
    if has_bulk_vac_srh or has_mob_vac_scatter or has_iface_vac_srh:
        if vac_mode != "mobile":
            raise ContractError("vacancy_coupling_requires_mobile_vacancy_mode")
        recomb_coeffs = component.recombination.coefficients
        if has_bulk_vac_srh and component.recombination.explicit_defects is not None:
            raise CapabilityError(
                "bulk vacancy-SRH coupling is not yet supported alongside explicit neutral defect models"
            )
        if has_mob_vac_scatter:
            if component.field_transport is not None:
                raise CapabilityError(
                    "vacancy mobility scattering is incompatible with field-dependent transport"
                )
            if component.interface_model is not None:
                raise CapabilityError(
                    "vacancy mobility scattering is incompatible with two-sided interface plane closures"
                )

        srh_kwargs: dict[str, object] = {}
        if has_bulk_vac_srh:
            tau_n_c = recomb_coeffs.tau_n_s[chem_indices]
            tau_p_c = recomb_coeffs.tau_p_s[chem_indices]
            with np.errstate(divide="ignore"):
                rn0_c = np.where(np.isfinite(tau_n_c), 1.0 / tau_n_c, 0.0)
                rp0_c = np.where(np.isfinite(tau_p_c), 1.0 / tau_p_c, 0.0)
            srh_kwargs = {
                "srh_r_n0_s_1": frozen_array(rn0_c),
                "srh_r_p0_s_1": frozen_array(rp0_c),
                "srh_ni_sq_m6": frozen_array(recomb_coeffs.ni_sq_m6[chem_indices]),
                "srh_n1_m3": frozen_array(recomb_coeffs.n1_m3[chem_indices]),
                "srh_p1_m3": frozen_array(recomb_coeffs.p1_m3[chem_indices]),
                "srh_rate_coeff_n_m3_s": frozen_array(srh_kn_arr),
                "srh_rate_coeff_p_m3_s": frozen_array(srh_kp_arr),
                "srh_threshold_m3": frozen_array(srh_th_arr),
                "srh_scale_m3": frozen_array(srh_sc_arr),
            }

        mob_kwargs: dict[str, object] = {}
        if has_mob_vac_scatter:
            mob_kwargs = {
                "mobility_alpha_e_faces_m3": frozen_array(mob_alpha_e_faces),
                "mobility_alpha_h_faces_m3": frozen_array(mob_alpha_h_faces),
            }

        iface_kwargs: dict[str, object] = {}
        if has_iface_vac_srh:
            adj_map: dict[tuple[str, str], int] = {
                (layer_spans[i][0], layer_spans[i + 1][0]): layer_spans[i][2]
                for i in range(len(layer_spans) - 1)
            }
            c_start = int(chem_indices[0])
            c_end = int(chem_indices[-1])
            e_nodes_list: list[int] = []
            c_nodes_list: list[int] = []
            labels_list: list[str] = []
            sn0_list: list[float] = []
            sp0_list: list[float] = []
            ksn_list: list[float] = []
            ksp_list: list[float] = []
            th_list: list[float] = []
            sc_list: list[float] = []
            for ispec in chemistry.interface_vacancy_srh:
                pair = (ispec.left_layer_id, ispec.right_layer_id)
                if pair not in adj_map:
                    raise ContractError("unknown_or_nonadjacent_interface_vacancy_srh")
                e_node = adj_map[pair]
                if not (c_start <= e_node <= c_end):
                    raise ContractError("interface_vacancy_srh_outside_chem_domain")
                e_nodes_list.append(e_node)
                c_nodes_list.append(e_node - c_start)
                labels_list.append(f"{ispec.left_layer_id}/{ispec.right_layer_id}")
                sn0_list.append(ispec.S_n_0_m_s)
                sp0_list.append(ispec.S_p_0_m_s)
                ksn_list.append(ispec.k_S_n_m4_s)
                ksp_list.append(ispec.k_S_p_m4_s)
                th_list.append(ispec.threshold_m3)
                sc_list.append(0.0 if ispec.scale_m3 is None else ispec.scale_m3)
            e_arr: NDArray[np.intp] = np.asarray(e_nodes_list, dtype=np.intp)
            c_arr: NDArray[np.intp] = np.asarray(c_nodes_list, dtype=np.intp)
            iface_kwargs = {
                "interface_elec_nodes": e_arr,
                "interface_chem_nodes": c_arr,
                "interface_labels": tuple(labels_list),
                "interface_ni_sq_m6": frozen_array(recomb_coeffs.ni_sq_m6[e_arr]),
                "interface_n1_m3": frozen_array(recomb_coeffs.n1_m3[e_arr]),
                "interface_p1_m3": frozen_array(recomb_coeffs.p1_m3[e_arr]),
                "interface_S_n0_m_s": frozen_array(sn0_list),
                "interface_S_p0_m_s": frozen_array(sp0_list),
                "interface_k_Sn_m4_s": frozen_array(ksn_list),
                "interface_k_Sp_m4_s": frozen_array(ksp_list),
                "interface_threshold_m3": frozen_array(th_list),
                "interface_scale_m3": frozen_array(sc_list),
            }

        vac_coupling = VacancyCouplingParameters1D(
            node_count=n_count,
            chem_node_count=m_count,
            chem_node_indices=chem_indices,
            **srh_kwargs,  # type: ignore[arg-type]
            **mob_kwargs,  # type: ignore[arg-type]
            **iface_kwargs,  # type: ignore[arg-type]
        )

    if left_port.contact_corrosion_velocity_m_s > 0.0:
        manifest["left_boundary"]["corrosion_velocity"] = (
            left_port.contact_corrosion_velocity_m_s
        )
    if right_port.contact_corrosion_velocity_m_s > 0.0:
        manifest["right_boundary"]["corrosion_velocity"] = (
            right_port.contact_corrosion_velocity_m_s
        )
    if np.any(vol_esc > 0.0):
        manifest["volumetric_mol_escape_s_1"] = vol_esc.tolist()
    if vac_mode == "mobile":
        assert vac_map is not None
        manifest["vacancy_mode"] = "mobile"
        manifest["vacancy_map"] = vac_map.identity
        manifest["vacancy_diffusivity_faces_m2_s"] = d_vac_faces.tolist()
        manifest["log_partition_vacancy_faces"] = log_part_vac.tolist()
        if kinetics.has_vacancy_reactions:
            manifest["frenkel_lattice_closure"] = kinetics.frenkel_lattice_closure
        if vac_coupling is not None:
            manifest["vacancy_coupling"] = vac_coupling.identity
    manifest_json = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(manifest_json.encode()).hexdigest()

    return CompiledIodineDevice1D(
        device_id=component.device_id,
        sha256=digest,
        original_prepared_sha256=prepared.content_sha256,
        electronic_component=component,
        domain_mode=chemistry.domain_mode,
        domain_layer_ids=domain_layer_ids,
        chem_geometry=chem_geometry,
        chem_node_indices=chem_indices,
        compensating_donor_m3=frozen_array(comp_donor),
        initial_iodide_m3=frozen_array(init_cm),
        initial_atom_m3=frozen_array(init_c0),
        initial_mol_m3=frozen_array(init_c2),
        iodide_map=iodide_map,
        atom_map=atom_map,
        mol_map=mol_map,
        iodide_diffusivity_faces_m2_s=d_minus_faces,
        atom_diffusivity_faces_m2_s=d_atom_faces,
        mol_diffusivity_faces_m2_s=d_mol_faces,
        log_partition_minus_faces=frozen_array(log_part_minus),
        log_partition_atom_faces=frozen_array(log_part_atom),
        log_partition_mol_faces=frozen_array(log_part_mol),
        kinetics=kinetics,
        left_boundary=left_port,
        right_boundary=right_port,
        binding_manifest_json=manifest_json,
        steric_site_limit_m3=None if site_limit is None else frozen_array(site_limit),
        steric_diffusion_only=chemistry.steric_diffusion_only,
        volumetric_mol_escape_s_1=frozen_array(vol_esc),
        vacancy_mode=vac_mode,
        initial_vacancy_m3=frozen_array(init_cv) if vac_mode == "mobile" else None,
        vacancy_map=vac_map,
        vacancy_diffusivity_faces_m2_s=(
            d_vac_faces if vac_mode == "mobile" else None
        ),
        log_partition_vacancy_faces=(
            frozen_array(log_part_vac) if vac_mode == "mobile" else None
        ),
        vacancy_site_limit_m3=(
            None
            if vac_mode != "mobile" or vac_site_limit is None
            else frozen_array(vac_site_limit)
        ),
        vacancy_coupling=vac_coupling,
    )
