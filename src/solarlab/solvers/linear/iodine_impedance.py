"""Small-signal AC impedance solver for 1D iodine reaction-diffusion systems.

Delegates operator linearization, row operations (contact drive, frozen-species
projection, and 0 Hz inventory/profile closures), and Maxwell total-current
observation to :class:`~solarlab.equations.assembly.small_signal.AssembledIodineSmallSignal1D`
and :class:`~solarlab.equations.assembly.small_signal.AssembledACSystem`, then
reuses SolarLab's shared
:func:`~solarlab.solvers.linear.frequency_domain.solve_frequency_systems`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, TypeAlias

import numpy as np
from numpy.typing import ArrayLike, NDArray

from solarlab.contracts import ContractError, Vector, frozen_array
from solarlab.equations.assembly.small_signal import (
    AssembledACSystem,
    assembled_iodine_small_signal,
)
from solarlab.equations.iodine_1d import CompiledIodineDevice1D, IodineState1D
from solarlab.solvers.linear.frequency_domain import (
    FrequencyOptions,
    FrequencySolution,
    solve_frequency_systems,
)

__all__ = [
    "ChemResponseMode",
    "IodineFrequencyResponse",
    "IodineImpedanceResult",
    "solve_iodine_small_signal_1d",
]

ComplexVector: TypeAlias = NDArray[np.complex128]
ChemResponseMode: TypeAlias = Literal["mobile", "frozen"]


def _frozen_complex(values: ArrayLike) -> ComplexVector:
    arr = np.array(values, dtype=np.complex128, copy=True)
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True, slots=True)
class IodineFrequencyResponse:
    """Complex small-signal response at one frequency ``f`` [Hz]."""

    frequency_Hz: float
    omega_rad_s: float
    voltage_phasor_V: complex
    current_density_phasor_A_m2: complex
    admittance_S_m2: complex
    impedance_Ohm_m2: complex
    apparent_capacitance_F_m2: float
    maxwell_spread_A_m2_V: float
    backward_error: float
    perturbation_u: ComplexVector
    species_inventory_perturbation_m2: dict[str, complex]
    ac_system_identity: str = ""


@dataclass(frozen=True, slots=True)
class IodineImpedanceResult:
    """Bounded AC impedance sweep across a distinct frequency grid."""

    frequencies_Hz: Vector
    voltage_phasor_V: complex
    chem_mode: ChemResponseMode
    operating_voltage_V: float
    generation_scale: float
    responses: tuple[IodineFrequencyResponse, ...]
    admittance_S_m2: ComplexVector
    impedance_Ohm_m2: ComplexVector
    apparent_capacitance_F_m2: Vector
    max_maxwell_spread_A_m2_V: float
    max_backward_error: float
    device_sha256: str
    scientific_qualification: bool = False
    ac_operator_identity: str = ""


def solve_iodine_small_signal_1d(
    device: CompiledIodineDevice1D,
    state: IodineState1D,
    frequencies_Hz: ArrayLike,
    *,
    generation_scale: float = 0.0,
    voltage_phasor_V: complex = 1.0,
    chem_mode: ChemResponseMode = "mobile",
    inventory_node: int = 0,
    options: FrequencyOptions | None = None,
) -> IodineImpedanceResult:
    """Solve small-signal AC impedance ``Z(omega)`` via :class:`AssembledACSystem`.

    Supports both 3-species static-vacancy and 4-species mobile-vacancy devices
    transparently without solver-layer matrix slicing.
    """
    if state.device_sha256 != device.identity:
        raise ContractError("iodine_ac_state_device_mismatch")
    if chem_mode not in ("mobile", "frozen"):
        raise ContractError("invalid_chem_mode")
    voltage = complex(voltage_phasor_V)
    if not (math.isfinite(voltage.real) and math.isfinite(voltage.imag)) or voltage == 0.0j:
        raise ContractError("voltage_phasor_V_must_be_finite_nonzero")
    g_scale = float(generation_scale)
    if not math.isfinite(g_scale) or g_scale < 0.0:
        raise ContractError("generation_scale_must_be_finite_nonnegative")

    controls = FrequencyOptions() if options is None else options
    raw_freqs = np.asarray(frequencies_Hz)
    if np.iscomplexobj(raw_freqs):
        raise ValueError("frequencies_Hz must be real")
    freqs = np.asarray(raw_freqs, dtype=np.float64)
    if (
        freqs.ndim != 1
        or freqs.size == 0
        or freqs.size > controls.max_frequencies
        or not np.all(np.isfinite(freqs))
        or np.any(freqs < 0.0)
        or np.unique(freqs).size != freqs.size
    ):
        raise ValueError("frequencies_Hz must be a 1D array of distinct nonnegative Hz")

    operator = assembled_iodine_small_signal(
        device,
        state,
        generation_scale=g_scale,
        inventory_node=inventory_node,
    )

    zero_mask = freqs == 0.0
    pos_freqs = freqs[~zero_mask]
    sol_by_freq: dict[float, FrequencySolution] = {}
    sys_by_freq: dict[float, AssembledACSystem] = {}

    if pos_freqs.size > 0:
        # Operator matrices (J, K, rhs, fixed_coordinates) are shared across all f > 0.
        pos_sys_template = operator.system(
            float(pos_freqs[0]),
            voltage_phasor_V=voltage,
            chem_mode=chem_mode,
        )
        pos_sols = solve_frequency_systems(
            pos_sys_template.jacobian,
            pos_sys_template.storage_jacobian,
            pos_sys_template.rhs,
            pos_freqs,
            options=controls,
            fixed_coordinates=pos_sys_template.fixed_coordinates,
        )
        for sol in pos_sols:
            f_val = float(sol.frequency_Hz)
            sol_by_freq[f_val] = sol
            sys_by_freq[f_val] = (
                pos_sys_template
                if f_val == pos_sys_template.frequency_Hz
                else operator.system(
                    f_val,
                    voltage_phasor_V=voltage,
                    chem_mode=chem_mode,
                )
            )

    if np.any(zero_mask):
        zero_sys = operator.system(
            0.0,
            voltage_phasor_V=voltage,
            chem_mode=chem_mode,
        )
        zero_sol = solve_frequency_systems(
            zero_sys.jacobian,
            zero_sys.storage_jacobian,
            zero_sys.rhs,
            np.array([0.0]),
            options=controls,
            fixed_coordinates=zero_sys.fixed_coordinates,
        )[0]
        sol_by_freq[0.0] = zero_sol
        sys_by_freq[0.0] = zero_sys

    responses: list[IodineFrequencyResponse] = []
    y_list: list[complex] = []
    z_list: list[complex] = []
    c_list: list[float] = []

    for f_hz in freqs:
        f_val = float(f_hz)
        sol = sol_by_freq[f_val]
        ac_sys = sys_by_freq[f_val]
        obs = operator.observe(
            sol.solution,
            f_val,
            voltage_phasor_V=voltage,
            chem_mode=chem_mode,
            system=ac_sys,
        )
        admittance = complex(obs["admittance_S_m2"])
        impedance = complex(obs["impedance_Ohm_m2"])
        c_app = float(obs["apparent_capacitance_F_m2"])
        responses.append(
            IodineFrequencyResponse(
                frequency_Hz=f_val,
                omega_rad_s=float(obs["omega_rad_s"]),
                voltage_phasor_V=voltage,
                current_density_phasor_A_m2=complex(obs["current_density_phasor_A_m2"]),
                admittance_S_m2=admittance,
                impedance_Ohm_m2=impedance,
                apparent_capacitance_F_m2=c_app,
                maxwell_spread_A_m2_V=float(obs["maxwell_spread_A_m2_V"]),
                backward_error=sol.componentwise_backward_error,
                perturbation_u=_frozen_complex(sol.solution),
                species_inventory_perturbation_m2=dict(
                    obs["species_inventory_perturbation_m2"]
                ),
                ac_system_identity=str(obs["ac_system_identity"]),
            )
        )
        y_list.append(admittance)
        z_list.append(impedance)
        c_list.append(c_app)

    c_arr = np.array(c_list, dtype=np.float64, copy=True)
    c_arr.setflags(write=False)
    return IodineImpedanceResult(
        frequencies_Hz=frozen_array(freqs),
        voltage_phasor_V=voltage,
        chem_mode=chem_mode,
        operating_voltage_V=state.voltage_V,
        generation_scale=g_scale,
        responses=tuple(responses),
        admittance_S_m2=_frozen_complex(y_list),
        impedance_Ohm_m2=_frozen_complex(z_list),
        apparent_capacitance_F_m2=c_arr,
        max_maxwell_spread_A_m2_V=max(r.maxwell_spread_A_m2_V for r in responses),
        max_backward_error=max(r.backward_error for r in responses),
        device_sha256=device.identity,
        scientific_qualification=False,
        ac_operator_identity=operator.identity,
    )
