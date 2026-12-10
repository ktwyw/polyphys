"""Rubber elasticity: affine and phantom networks, Mooney-Rivlin, finite extensibility and swelling.

A network of nu strands per unit volume (number density, 1/m^3) is an entropic solid:

    affine network      G = nu k_B T = rho R T / M_x
    phantom network     G = (1 - 2/f) nu k_B T          (f = crosslink functionality)
    uniaxial stress     sigma_true = G (lambda^2 - 1/lambda),  sigma_eng = G (lambda - 1/lambda^2)
    Mooney-Rivlin       sigma_eng = 2 (C_1 + C_2 / lambda)(lambda - 1/lambda^2)
    small strain        E = 3 G
    Flory-Rehner        ln(1 - phi) + phi + chi phi^2 + V_1 nu (phi^(1/3) - phi/2) = 0  (swelling equilibrium)

Units: moduli and stresses in Pa, temperature in K, densities in g/cm^3, molar masses in g/mol.
``nu`` is a number density in 1/m^3; ``nu_mol`` (mol/m^3) = nu / N_A.

Examples
--------
>>> round(affine_modulus(1.0e26, 300.0) / 1e6, 3)    # 1e26 strands/m^3 -> 0.414 MPa
0.414
>>> round(strand_density_from_mx(0.97, 5000.0) / 1e26, 3)
1.168
>>> round(uniaxial_stress(2.0, 4.0e5) / 1e6, 3)      # engineering stress at lambda = 2
0.7
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ._solvers import bisect, linear_fit, positive_root
from .constants import K_B, N_A, R_GAS
from .single_chain import inverse_langevin


# ---------------------------------------------------------------------------- moduli
def affine_modulus(strand_density: float, temperature: float) -> float:
    """G = nu k_B T [Pa] for the affine network (nu in 1/m^3)."""
    return strand_density * K_B * temperature


def phantom_modulus(strand_density: float, temperature: float, functionality: int = 4) -> float:
    """G = (1 - 2/f) nu k_B T [Pa] for the phantom network."""
    if functionality < 3:
        raise ValueError("Crosslink functionality must be >= 3.")
    return (1.0 - 2.0 / functionality) * strand_density * K_B * temperature


def _phantom_factor(phantom_f: int | None) -> float:
    if phantom_f is None:
        return 1.0
    if phantom_f < 3:
        raise ValueError("Crosslink functionality must be >= 3.")
    return 1.0 - 2.0 / phantom_f


def modulus_from_mx(density: float, Mx: float, temperature: float, phantom_f: int | None = None) -> float:
    """G = rho R T / M_x [Pa] (density in g/cm^3, M_x in g/mol); phantom correction if f is given.

    >>> round(modulus_from_mx(0.97, 5000.0, 300.0) / 1e6, 3)
    0.484
    """
    g = density * 1e3 * R_GAS * temperature / (Mx * 1e-3)
    return g * _phantom_factor(phantom_f)


def mx_from_modulus(density: float, modulus: float, temperature: float, phantom_f: int | None = None) -> float:
    """Molar mass between crosslinks from the shear modulus [g/mol]."""
    factor = _phantom_factor(phantom_f)
    return density * 1e3 * R_GAS * temperature * factor / modulus * 1e3


def strand_density_from_mx(density: float, Mx: float) -> float:
    """nu = rho N_A / M_x [1/m^3]."""
    return density * 1e3 * N_A / (Mx * 1e-3)


def strand_density_from_modulus(modulus: float, temperature: float, phantom_f: int | None = None) -> float:
    """nu from G [1/m^3] (affine unless f is given)."""
    factor = _phantom_factor(phantom_f)
    return modulus / (factor * K_B * temperature)


def youngs_modulus(shear_modulus: float) -> float:
    """E = 3 G for an incompressible rubber."""
    return 3.0 * shear_modulus


def entanglement_contribution(density: float, Me: float, temperature: float) -> float:
    """Plateau-modulus contribution of trapped entanglements, (4/5) rho R T / M_e [Pa].

    Uses the same 4/5 convention as :func:`polyphys.dynamics.plateau_modulus` and the database M_e values.
    """
    return 0.8 * modulus_from_mx(density, Me, temperature)


# ---------------------------------------------------------------------------- stress-strain
def uniaxial_stress(stretch: float, modulus: float, true_stress: bool = False) -> float:
    """Neo-Hookean uniaxial stress: engineering G (lambda - lambda^-2) or true G (lambda^2 - 1/lambda) [Pa]."""
    if stretch <= 0:
        raise ValueError("stretch ratio must be positive.")
    if true_stress:
        return modulus * (stretch**2 - 1.0 / stretch)
    return modulus * (stretch - 1.0 / stretch**2)


def stretch_for_stress(stress: float, modulus: float) -> float:
    """Invert the neo-Hookean engineering stress-stretch relation (lambda >= 1 for tension)."""
    if modulus <= 0.0:
        raise ValueError("modulus must be positive.")
    if stress == 0.0:
        return 1.0
    if stress > 0:
        return positive_root(lambda lam: uniaxial_stress(lam, modulus) - stress, 1.5)
    lo = min(0.5, math.sqrt(modulus / abs(stress)) * 0.5)
    while uniaxial_stress(lo, modulus) - stress > 0.0:
        lo *= 0.5
    return bisect(lambda lam: uniaxial_stress(lam, modulus) - stress, lo, 1.0)


def equibiaxial_stress(stretch: float, modulus: float) -> float:
    """Engineering stress for equibiaxial extension, G (lambda - lambda^-5) [Pa]."""
    return modulus * (stretch - stretch**-5)


def shear_stress(shear: float, modulus: float) -> float:
    """Simple shear: sigma = G gamma (exact for the neo-Hookean solid)."""
    return modulus * shear


def mooney_rivlin_stress(stretch: float, C1: float, C2: float) -> float:
    """Engineering stress 2 (C_1 + C_2 / lambda)(lambda - lambda^-2) [Pa]."""
    return 2.0 * (C1 + C2 / stretch) * (stretch - 1.0 / stretch**2)


def mooney_reduced_stress(stretch: float, stress: float) -> float:
    """Reduced stress sigma* = sigma / (lambda - lambda^-2) [Pa] for a Mooney plot against 1/lambda."""
    return stress / (stretch - 1.0 / stretch**2)


def fit_mooney_rivlin(stretches: Sequence[float], stresses: Sequence[float]) -> tuple[float, float]:
    """Fit sigma* = 2 C_1 + 2 C_2 / lambda; returns (C_1, C_2) in Pa."""
    x = [1.0 / lam for lam in stretches]
    y = [mooney_reduced_stress(lam, s) for lam, s in zip(stretches, stresses)]
    slope, intercept, _ = linear_fit(x, y)
    return intercept / 2.0, slope / 2.0


def network_free_energy(lambdas: Sequence[float], modulus: float) -> float:
    """Neo-Hookean strain energy density (G/2)(sum lambda_i^2 - 3) [J/m^3]."""
    return 0.5 * modulus * (sum(lam**2 for lam in lambdas) - 3.0)


def finite_extensibility_stress(stretch: float, modulus: float, N: float) -> float:
    """Uniaxial engineering stress with Langevin finite extensibility (three-chain model) [Pa].

    Strands of N Kuhn segments; sigma = (G / 3) sqrt(N) [L^-1(lambda/sqrt N) - L^-1(1/(sqrt N lambda^(1/2))) / lambda^(3/2)].
    Reduces to the neo-Hookean law for N -> infinity.
    """
    if stretch <= 0.0:
        raise ValueError("stretch ratio must be positive.")
    sqrt_n = math.sqrt(N)
    x1 = stretch / sqrt_n
    x2 = 1.0 / (sqrt_n * math.sqrt(stretch))
    if x1 >= 1.0 or x2 >= 1.0:
        raise ValueError("stretch exceeds the chain's finite extensibility.")
    return modulus / 3.0 * sqrt_n * (inverse_langevin(x1) - inverse_langevin(x2) / stretch**1.5)


def maximum_stretch(N: float) -> float:
    """Limiting stretch ratio lambda_max = sqrt(N) of a network strand of N Kuhn monomers."""
    return math.sqrt(N)


# ---------------------------------------------------------------------------- thermoelasticity
def force_temperature_coefficient(force: float, temperature: float) -> float:
    """For an ideal rubber at constant length f = T (df/dT)_L, so df/dT = f / T [N/K]."""
    return force / temperature


def adiabatic_temperature_rise(
    stretch: float, modulus: float, density: float, heat_capacity: float, temperature: float
) -> float:
    """Approximate temperature rise on fast stretching, dT = G (lambda^2 + 2/lambda - 3) / (2 rho c_p) [K].

    The work of an entropic deformation is released as heat; ``temperature`` is accepted for API symmetry.

    density in g/cm^3, c_p in J/(kg K). Energy stored = (G/2)(lambda^2 + 2/lambda - 3) per m^3 (uniaxial).
    """
    w = 0.5 * modulus * (stretch**2 + 2.0 / stretch - 3.0)
    return w / (density * 1e3 * heat_capacity)


# ---------------------------------------------------------------------------- swelling
@dataclass(frozen=True)
class SwellingResult:
    volume_fraction: float
    swelling_ratio: float
    strand_density: float
    Mx: float | None


def flory_rehner_residual(phi: float, chi: float, strand_density_mol: float, solvent_molar_volume: float) -> float:
    """ln(1 - phi) + phi + chi phi^2 + V_1 nu (phi^(1/3) - phi/2); zero at swelling equilibrium.

    ``strand_density_mol`` in mol/m^3, ``solvent_molar_volume`` in m^3/mol.
    """
    if phi < 1e-4:
        mixing = -(phi**2) * (0.5 - chi + phi / 3.0 + 0.25 * phi**2)
    else:
        mixing = math.log1p(-phi) + phi + chi * phi**2
    return mixing + solvent_molar_volume * strand_density_mol * (phi ** (1.0 / 3.0) - phi / 2.0)


def equilibrium_swelling(
    chi: float, strand_density_mol: float, solvent_molar_volume: float, density: float | None = None
) -> SwellingResult:
    """Solve Flory-Rehner for the polymer volume fraction at equilibrium swelling.

    ``strand_density_mol`` in mol/m^3, ``solvent_molar_volume`` in m^3/mol; density (g/cm^3) gives M_x.

    >>> r = equilibrium_swelling(0.4, 100.0, 1.0e-4)
    >>> round(r.volume_fraction, 4), round(r.swelling_ratio, 2)
    (0.1687, 5.93)
    """
    if strand_density_mol <= 0.0 or solvent_molar_volume <= 0.0:
        raise ValueError("strand_density_mol and solvent_molar_volume must be positive for a crosslinked network.")

    def res_log_u(u: float) -> float:
        # u = ln(phi) < 0
        phi = math.exp(u)
        return flory_rehner_residual(phi, chi, strand_density_mol, solvent_molar_volume)

    def res_log_v(v: float) -> float:
        # v = ln(1 - phi) < 0 so 1 - phi = exp(v) never hits float64 1.0 - gap == 1.0 at large chi
        phi = -math.expm1(v)
        return v + phi + chi * phi**2 + solvent_molar_volume * strand_density_mol * (phi ** (1.0 / 3.0) - phi / 2.0)

    mid_res = res_log_v(math.log(0.5))
    if mid_res <= 0.0:
        # Root lies in (0, 0.5]: solve in u = ln(phi)
        u_hi = math.log(0.5)
        u_lo = -20.0
        while res_log_u(u_lo) <= 0.0:
            u_lo *= 2.0
            if u_lo < -700.0:
                raise RuntimeError("Could not bracket dilute swelling equilibrium.")
        phi = math.exp(bisect(res_log_u, u_lo, u_hi))
    else:
        # Root lies in (0.5, 1): solve in v = ln(1 - phi)
        v_hi = math.log(0.5)
        v_lo = -20.0
        while res_log_v(v_lo) >= 0.0:
            v_lo *= 2.0
            if v_lo < -1e12:
                raise RuntimeError("Could not bracket concentrated deswollen equilibrium.")
        v_star = bisect(res_log_v, v_lo, v_hi, rtol=1e-15)
        phi = min(-math.expm1(v_star), math.nextafter(1.0, 0.0))

    mx = None if density is None else density * 1e3 / (strand_density_mol * 1e-3)
    return SwellingResult(phi, 1.0 / phi, strand_density_mol * N_A, mx)


def crosslink_density_from_swelling(phi: float, chi: float, solvent_molar_volume: float) -> float:
    """Invert Flory-Rehner for nu [mol/m^3] from the equilibrium polymer volume fraction phi.

    >>> round(crosslink_density_from_swelling(0.1687, 0.4, 1.0e-4), 1)
    100.0
    """
    if not 0.0 < phi < 1.0 or solvent_molar_volume <= 0.0:
        raise ValueError("phi must lie strictly in (0, 1) and solvent_molar_volume must be positive.")
    mixing = -(phi**2) * (0.5 - chi + phi / 3.0 + 0.25 * phi**2) if phi < 1e-4 else math.log1p(-phi) + phi + chi * phi**2
    nu = -mixing / (solvent_molar_volume * (phi ** (1.0 / 3.0) - phi / 2.0))
    if nu <= 0.0:
        raise ValueError("Inferred crosslink density is non-positive (phi exceeds uncrosslinked poor-solvent equilibrium).")
    return nu


def swelling_scaling(N_strand: float, b: float = 1.0, v: float = 1.0) -> float:
    """Scaling estimate of the equilibrium swelling ratio Q ~ (v/b^3)^(3/5) N^(4/5) in a good solvent."""
    return (v / b**3) ** 0.6 * N_strand**0.8


def modulus_of_swollen_gel(modulus_dry: float, phi: float) -> float:
    """G_swollen = G_dry phi^(1/3) (affine network swollen isotropically)."""
    return modulus_dry * phi ** (1.0 / 3.0)
