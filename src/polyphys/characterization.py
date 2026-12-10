"""Characterisation: dilute-solution viscometry, light scattering, osmometry and size-exclusion chromatography.

Viscometry (lab units: [eta] in mL/g, concentration c in g/mL)
    relative viscosity    eta_r = eta / eta_s
    specific viscosity    eta_sp = eta_r - 1
    Huggins               eta_sp / c = [eta] + k_H [eta]^2 c
    Kraemer               ln(eta_r) / c = [eta] - k_K [eta]^2 c      (k_H + k_K = 1/2)
    Mark-Houwink          [eta] = K M^a   (a = 0.5 theta, 0.5-0.8 good solvent, 2 rigid rod)
    Flory-Fox             [eta] = Phi <R^2>^(3/2) / M,  Phi = 2.5e23 mol^-1 (R in cm)

Static light scattering (Zimm)
    K c / R_theta = (1/M_w) [1 + q^2 R_g^2 / 3] + 2 A_2 c,   q = (4 pi n / lambda) sin(theta/2)

Dynamic light scattering: Stokes-Einstein R_h = k T / (6 pi eta_s D).

Size-exclusion chromatography: universal calibration log([eta] M) vs. elution volume.

Examples
--------
>>> from polyphys.polymers import MARK_HOUWINK
>>> mh = MARK_HOUWINK[("PS", "THF")]
>>> round(mh.intrinsic_viscosity(1.0e5), 1)     # mL/g
44.6
>>> eta_int, kH = fit_huggins([0.002, 0.004, 0.006, 0.008], [1.094, 1.195, 1.303, 1.418])
>>> round(eta_int, 1), round(kH, 2)
(45.3, 0.43)
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ._solvers import linear_fit
from .constants import K_B, N_A

FLORY_FOX_CONSTANT = 2.5e23
"""Flory-Fox universal constant Phi [1/mol] for theta solvents, with R in cm and [eta] in mL/g."""


# ---------------------------------------------------------------------------- viscometry
def relative_viscosity(viscosity: float, solvent_viscosity: float) -> float:
    """eta_r = eta / eta_s."""
    return viscosity / solvent_viscosity


def specific_viscosity(viscosity: float, solvent_viscosity: float) -> float:
    """eta_sp = eta / eta_s - 1."""
    return viscosity / solvent_viscosity - 1.0


def huggins(c: float, intrinsic_viscosity: float, k_h: float = 0.35) -> float:
    """Reduced viscosity eta_sp / c = [eta] + k_H [eta]^2 c [mL/g]; c in g/mL."""
    return intrinsic_viscosity + k_h * intrinsic_viscosity**2 * c


def kraemer(c: float, intrinsic_viscosity: float, k_k: float = 0.15) -> float:
    """Inherent viscosity ln(eta_r) / c = [eta] - k_K [eta]^2 c [mL/g]."""
    return intrinsic_viscosity - k_k * intrinsic_viscosity**2 * c


def fit_huggins(concentrations: Sequence[float], relative_viscosities: Sequence[float]) -> tuple[float, float]:
    """Fit the Huggins equation; returns ([eta] in mL/g, k_H). Concentrations in g/mL."""
    y = [(eta_r - 1.0) / c for c, eta_r in zip(concentrations, relative_viscosities)]
    slope, intercept, _ = linear_fit(list(concentrations), y)
    return intercept, slope / intercept**2


def fit_kraemer(concentrations: Sequence[float], relative_viscosities: Sequence[float]) -> tuple[float, float]:
    """Fit the Kraemer equation; returns ([eta] in mL/g, k_K)."""
    y = [math.log(eta_r) / c for c, eta_r in zip(concentrations, relative_viscosities)]
    slope, intercept, _ = linear_fit(list(concentrations), y)
    return intercept, -slope / intercept**2


def intrinsic_viscosity_double_extrapolation(
    concentrations: Sequence[float], relative_viscosities: Sequence[float]
) -> float:
    """Average of the Huggins and Kraemer intercepts (the usual lab procedure) [mL/g]."""
    return 0.5 * (
        fit_huggins(concentrations, relative_viscosities)[0] + fit_kraemer(concentrations, relative_viscosities)[0]
    )


def mark_houwink(molar_mass: float, K: float, a: float) -> float:
    """[eta] = K M^a [mL/g] (K in mL/g)."""
    return K * molar_mass**a


def mark_houwink_molar_mass(intrinsic_viscosity: float, K: float, a: float) -> float:
    """Viscosity-average molar mass from [eta] [g/mol]."""
    return (intrinsic_viscosity / K) ** (1.0 / a)


def fit_mark_houwink(molar_masses: Sequence[float], intrinsic_viscosities: Sequence[float]) -> tuple[float, float]:
    """Fit log[eta] = log K + a log M; returns (K, a)."""
    a, log_k, _ = linear_fit([math.log10(m) for m in molar_masses], [math.log10(v) for v in intrinsic_viscosities])
    return 10**log_k, a


def mark_houwink_exponent_from_flory(nu: float) -> float:
    """a = 3 nu - 1: 0.5 (theta), 0.76 (good solvent), 2 (rigid rod, nu = 1).

    >>> round(mark_houwink_exponent_from_flory(0.588), 3)
    0.764
    """
    return 3.0 * nu - 1.0


def flory_fox(molar_mass: float, end_to_end: float, phi: float = FLORY_FOX_CONSTANT) -> float:
    """Flory-Fox intrinsic viscosity [eta] = Phi R^3 / M [mL/g] with R in nm.

    >>> round(flory_fox(1.0e5, 26.9), 1)   # PS, 100 kg/mol, theta conditions (R_0 = 26.9 nm)
    48.7
    """
    r_cm = end_to_end * 1e-7
    return phi * r_cm**3 / molar_mass


def end_to_end_from_intrinsic_viscosity(
    molar_mass: float, intrinsic_viscosity: float, phi: float = FLORY_FOX_CONSTANT
) -> float:
    """Invert Flory-Fox: R = ([eta] M / Phi)^(1/3) [nm]."""
    return (intrinsic_viscosity * molar_mass / phi) ** (1.0 / 3.0) * 1e7


def einstein_viscosity(volume_fraction: float) -> float:
    """Einstein's relative viscosity of a dilute suspension of hard spheres, 1 + 2.5 phi."""
    return 1.0 + 2.5 * volume_fraction


def hydrodynamic_volume(intrinsic_viscosity: float, molar_mass: float) -> float:
    """Hydrodynamic volume per chain, [eta] M / (2.5 N_A) [nm^3] ([eta] in mL/g).

    >>> round(hydrodynamic_volume(44.6, 1.0e5))
    2962
    """
    return intrinsic_viscosity * molar_mass / (2.5 * N_A) * 1e21


# ---------------------------------------------------------------------------- light scattering
def scattering_vector(angle_deg: float, wavelength: float, refractive_index: float = 1.0) -> float:
    """q = (4 pi n / lambda) sin(theta / 2) [1/nm] with lambda in nm.

    >>> round(scattering_vector(90.0, 632.8, 1.33), 5)
    0.01868
    """
    return 4.0 * math.pi * refractive_index / wavelength * math.sin(math.radians(angle_deg) / 2.0)


def optical_constant(refractive_index: float, dn_dc: float, wavelength: float) -> float:
    """K = 4 pi^2 n^2 (dn/dc)^2 / (N_A lambda^4) [mol cm^2 / g^2] for dn/dc in mL/g and lambda in cm.

    >>> round(optical_constant(1.496, 0.108, 632.8e-7) * 1e7, 3)   # PS in toluene, He-Ne laser
    1.067
    """
    return 4.0 * math.pi**2 * refractive_index**2 * dn_dc**2 / (N_A * wavelength**4)


def zimm(c: float, q: float, Mw: float, Rg: float, A2: float = 0.0) -> float:
    """K c / R_theta = (1/M_w)(1 + q^2 R_g^2 / 3) + 2 A_2 c [mol/g] (q in 1/nm, R_g in nm, c in g/mL, A_2 in mol mL/g^2)."""
    return (1.0 + q**2 * Rg**2 / 3.0) / Mw + 2.0 * A2 * c


def debye(x: float) -> float:
    """Debye form factor of a Gaussian chain, P(x) = 2 (e^-x - 1 + x) / x^2 with x = q^2 R_g^2.

    >>> round(debye(1.0), 4)
    0.7358
    """
    from .scattering import debye as _scattering_debye

    return _scattering_debye(x)


def fit_zimm(
    concentrations: Sequence[float],
    angles_deg: Sequence[float],
    kc_over_r: Sequence[Sequence[float]],
    wavelength: float,
    refractive_index: float,
) -> tuple[float, float, float]:
    """Zimm analysis by double extrapolation. Returns (M_w [g/mol], R_g [nm], A_2 [mol mL/g^2]).

    ``kc_over_r[i][j]`` is K c_i / R_theta at concentration ``concentrations[i]`` (g/mL) and angle
    ``angles_deg[j]``. Each concentration is extrapolated linearly to q = 0 and each angle to c = 0.
    """
    q2 = [scattering_vector(a, wavelength, refractive_index) ** 2 for a in angles_deg]
    # extrapolate each concentration to zero angle
    zero_angle = [linear_fit(q2, list(row))[1] for row in kc_over_r]
    slope_c, intercept_c, _ = linear_fit(list(concentrations), zero_angle)
    # extrapolate each angle to zero concentration
    zero_conc = [linear_fit(list(concentrations), [row[j] for row in kc_over_r])[1] for j in range(len(angles_deg))]
    slope_q, intercept_q, _ = linear_fit(q2, zero_conc)
    if intercept_c + intercept_q <= 0.0 or slope_q < 0.0:
        raise ValueError("Zimm double extrapolation requires positive zero-(q,c) intercept and non-negative q^2 slope.")
    mw = 2.0 / (intercept_c + intercept_q)  # the two intercepts should agree; average them
    rg = math.sqrt(3.0 * slope_q * mw)
    a2 = slope_c / 2.0
    return mw, rg, a2


def stokes_einstein_radius(diffusion_coefficient: float, temperature: float, solvent_viscosity: float) -> float:
    """Hydrodynamic radius R_h = k T / (6 pi eta_s D) [nm]; D in m^2/s, eta_s in Pa s.

    >>> round(stokes_einstein_radius(2.0e-11, 298.15, 0.89e-3), 2)
    12.27
    """
    return K_B * temperature / (6.0 * math.pi * solvent_viscosity * diffusion_coefficient) * 1e9


def diffusion_coefficient_from_radius(
    hydrodynamic_radius: float, temperature: float, solvent_viscosity: float
) -> float:
    """D = k T / (6 pi eta_s R_h) [m^2/s] with R_h in nm."""
    return K_B * temperature / (6.0 * math.pi * solvent_viscosity * hydrodynamic_radius * 1e-9)


def rg_over_rh(architecture: str = "gaussian coil") -> float:
    """Typical R_g / R_h ratios: 1.5 (ideal coil), 1.78 (swollen coil), 0.775 (hard sphere), >2 (rod)."""
    table = {"gaussian coil": 1.505, "swollen coil": 1.78, "hard sphere": 0.775, "rod": 2.5}
    try:
        return table[architecture]
    except KeyError:
        raise ValueError(f"architecture must be one of {sorted(table)}") from None


# ---------------------------------------------------------------------------- osmometry and end groups
def osmotic_molar_mass(
    concentrations: Sequence[float], reduced_pressures: Sequence[float], temperature: float
) -> tuple[float, float]:
    """Membrane osmometry: fit Pi / c = R T (1/M_n + A_2 c). Returns (M_n [g/mol], A_2 [mol m^3/kg^2]).

    ``concentrations`` in kg/m^3 and ``reduced_pressures`` Pi / c in Pa m^3/kg.
    """
    from .constants import R_GAS

    slope, intercept, _ = linear_fit(list(concentrations), list(reduced_pressures))
    if intercept <= 0.0:
        raise ValueError("Osmometry zero-concentration intercept Pi/c -> R T / M_n must be positive.")
    return R_GAS * temperature / intercept * 1e3, slope / (R_GAS * temperature)


def end_group_molar_mass(sample_mass: float, moles_end_groups: float, ends_per_chain: int = 2) -> float:
    """M_n from end-group titration: M_n = m * ends_per_chain / n_end_groups [g/mol]."""
    return sample_mass * ends_per_chain / moles_end_groups


# ---------------------------------------------------------------------------- size-exclusion chromatography
def gpc_calibration(elution_volumes: Sequence[float], molar_masses: Sequence[float]) -> tuple[float, float]:
    """Fit log10 M = a - b V_e to narrow standards; returns (a, b)."""
    slope, intercept, _ = linear_fit(list(elution_volumes), [math.log10(m) for m in molar_masses])
    return intercept, -slope


def gpc_molar_mass(elution_volume: float, a: float, b: float) -> float:
    """M from the calibration log10 M = a - b V_e."""
    return 10 ** (a - b * elution_volume)


def universal_calibration(molar_mass_standard: float, K_std: float, a_std: float, K: float, a: float) -> float:
    """Convert a PS-equivalent molar mass to the true molar mass of another polymer via [eta] M.

    [eta]_std M_std = [eta] M  ->  M = (K_std M_std^(1 + a_std) / K)^(1/(1 + a)).

    >>> round(universal_calibration(1.0e5, 0.0141, 0.70, 0.0128, 0.69))
    113356
    """
    return (K_std * molar_mass_standard ** (1.0 + a_std) / K) ** (1.0 / (1.0 + a))
