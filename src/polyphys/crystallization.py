"""Polymer crystallisation: crystallinity, Avrami kinetics, lamellar thickness and melting-point depression.

    Crystallinity (density)   X_c = (rho_c / rho) (rho - rho_a) / (rho_c - rho_a)
    Crystallinity (DSC)       X_c = dH_m / dH_m^0
    Avrami                    X(t) = 1 - exp(-k t^n);   t_1/2 = (ln 2 / k)^(1/n)
    Gibbs-Thomson             T_m = T_m^0 (1 - 2 sigma_e / (dH_f l))      (lamella of thickness l)
    Lauritzen-Hoffman         G = G_0 exp[-U* / R (T - T_inf)] exp[-K_g / (T dT f)],  f = 2T/(T + T_m^0)
    Flory (diluent)           1/T_m - 1/T_m^0 = (R V_u / dH_u V_1)(phi_1 - chi phi_1^2)
    Flory (copolymer)         1/T_m - 1/T_m^0 = -(R / dH_u) ln X_A

Units: temperatures in K, densities in g/cm^3, enthalpies in J/g (or J/mol where stated),
lengths in nm, surface energies in J/m^2.

Examples
--------
>>> round(crystallinity_from_density(0.950, 1.000, 0.853), 3)   # HDPE
0.695
>>> a = Avrami(k=1e-3, n=3.0)
>>> round(a.half_time, 2), round(a.fraction(10.0), 3)
(8.85, 0.632)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from ._solvers import linear_fit
from .constants import R_GAS

AVRAMI_MECHANISMS = {
    1: "rod-like growth, athermal (predetermined) nucleation",
    2: "disc-like growth (athermal) or rod-like growth with sporadic nucleation",
    3: "spherulitic growth with athermal nucleation (or discs, sporadic)",
    4: "spherulitic growth with sporadic (thermal) nucleation",
}
"""Textbook interpretation of integer Avrami exponents."""

PE_ENTHALPY_OF_FUSION = 293.0
"""Enthalpy of fusion of 100 % crystalline polyethylene [J/g]."""


def crystallinity_from_density(density: float, crystal_density: float, amorphous_density: float) -> float:
    """Mass-fraction crystallinity from the density of the sample [-]."""
    if not amorphous_density <= density <= crystal_density:
        raise ValueError("density must lie between the amorphous and crystal densities.")
    return crystal_density / density * (density - amorphous_density) / (crystal_density - amorphous_density)


def volume_crystallinity_from_density(density: float, crystal_density: float, amorphous_density: float) -> float:
    """Volume-fraction crystallinity (rho - rho_a) / (rho_c - rho_a)."""
    return (density - amorphous_density) / (crystal_density - amorphous_density)


def crystallinity_from_dsc(
    enthalpy_of_melting: float,
    enthalpy_100: float,
    enthalpy_cold_crystallization: float = 0.0,
    filler_fraction: float = 0.0,
) -> float:
    """X_c = (dH_m - dH_cc) / (dH_m^0 (1 - w_filler)).

    >>> round(crystallinity_from_dsc(180.0, 293.0), 3)
    0.614
    """
    return (enthalpy_of_melting - enthalpy_cold_crystallization) / (enthalpy_100 * (1.0 - filler_fraction))


# ---------------------------------------------------------------------------- Avrami kinetics
@dataclass(frozen=True)
class Avrami:
    """Avrami equation X(t) = 1 - exp(-k t^n); k in 1/s^n."""

    k: float
    n: float

    def fraction(self, t: float) -> float:
        if t < 0.0:
            raise ValueError("time t must be non-negative.")
        if t == 0.0:
            return 0.0
        return 1.0 - math.exp(-self.k * t**self.n)

    def time_for_fraction(self, x: float) -> float:
        if not 0.0 < x < 1.0:
            raise ValueError("x must be strictly between 0 and 1.")
        return (-math.log(1.0 - x) / self.k) ** (1.0 / self.n)

    @property
    def half_time(self) -> float:
        return self.time_for_fraction(0.5)

    def rate(self, t: float) -> float:
        """dX/dt = n k t^(n-1) exp(-k t^n)."""
        if t < 0.0:
            raise ValueError("time t must be non-negative.")
        if t == 0.0:
            if self.n == 1.0:
                return self.k
            return math.inf if self.n < 1.0 else 0.0
        return self.n * self.k * t ** (self.n - 1.0) * math.exp(-self.k * t**self.n)

    @property
    def mechanism(self) -> str:
        return AVRAMI_MECHANISMS.get(round(self.n), f"non-integer exponent n = {self.n:.2f}")


def fit_avrami(times: Sequence[float], fractions: Sequence[float]) -> Avrami:
    """Fit ln[-ln(1 - X)] = ln k + n ln t to the data (t > 0 and 0 < X < 1).

    >>> model = Avrami(2e-4, 2.5)
    >>> ts = [5, 10, 20, 40, 60]
    >>> fit = fit_avrami(ts, [model.fraction(t) for t in ts])
    >>> round(fit.n, 3), round(fit.k, 6)
    (2.5, 0.0002)
    """
    pairs = [(math.log(t), math.log(-math.log1p(-f))) for t, f in zip(times, fractions) if t > 0.0 and 0.0 < f < 1.0]
    if len(pairs) < 2:
        raise ValueError("Need at least two points with t > 0 and 0 < X < 1.")
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    n, ln_k, _ = linear_fit(x, y)
    return Avrami(math.exp(ln_k), n)


def avrami_from_half_time(half_time: float, n: float) -> Avrami:
    """Avrami model with a given half-time: k = ln 2 / t_1/2^n."""
    return Avrami(math.log(2.0) / half_time**n, n)


def spherulite_radius(growth_rate: float, t: float, t_nucleation: float = 0.0) -> float:
    """Linear growth r = G (t - t_n) [same length unit as G t]."""
    return max(0.0, growth_rate * (t - t_nucleation))


def avrami_rate_constant_spherulites(growth_rate: float, nucleation_density: float) -> float:
    """Athermal nucleation, spherical growth (n = 3): k = (4 pi / 3) N G^3 (N per m^3, G in m/s)."""
    return 4.0 * math.pi / 3.0 * nucleation_density * growth_rate**3


# ---------------------------------------------------------------------------- melting and lamellar thickness
def gibbs_thomson(thickness: float, Tm0: float, fold_surface_energy: float, enthalpy_per_volume: float) -> float:
    """Melting point of a lamella of thickness l [nm]: T_m = T_m^0 (1 - 2 sigma_e / (dH l)).

    sigma_e in J/m^2, dH (enthalpy of fusion per unit volume of crystal) in J/m^3.

    >>> round(gibbs_thomson(10.0, 418.7, 0.09, 2.8e8), 1)   # PE, 10 nm lamella
    391.8
    """
    if thickness <= 0.0:
        raise ValueError("lamellar thickness must be positive.")
    tm = Tm0 * (1.0 - 2.0 * fold_surface_energy / (enthalpy_per_volume * thickness * 1e-9))
    if tm <= 0.0:
        raise ValueError("Thickness is below the thermodynamic stability floor 2 sigma_e / dH (T_m <= 0 K).")
    return tm


def lamellar_thickness_from_tm(Tm: float, Tm0: float, fold_surface_energy: float, enthalpy_per_volume: float) -> float:
    """Invert Gibbs-Thomson for the thickness [nm]."""
    if Tm >= Tm0:
        raise ValueError("Tm must be below the equilibrium melting point.")
    return 2.0 * fold_surface_energy / (enthalpy_per_volume * (1.0 - Tm / Tm0)) * 1e9


def fit_gibbs_thomson(thicknesses: Sequence[float], melting_points: Sequence[float]) -> tuple[float, float]:
    """Fit T_m = T_m^0 - slope / l; returns (T_m^0 [K], slope [K nm]) = (T_m^0, 2 sigma_e T_m^0 / dH)."""
    slope, intercept, _ = linear_fit([1.0 / t for t in thicknesses], list(melting_points))
    return intercept, -slope


def initial_lamellar_thickness(
    undercooling: float, Tm0: float, fold_surface_energy: float, enthalpy_per_volume: float, delta: float = 1.0
) -> float:
    """Kinetic (Hoffman-Lauritzen) thickness l* = 2 sigma_e T_m^0 / (dH dT) + delta [nm] (delta ~ 1 nm)."""
    return 2.0 * fold_surface_energy * Tm0 / (enthalpy_per_volume * undercooling) * 1e9 + delta


def hoffman_weeks(Tc: float, Tm0: float, gamma: float = 2.0) -> float:
    """Observed T_m of crystals grown at T_c: T_m = T_m^0 (1 - 1/gamma) + T_c / gamma (Hoffman-Weeks)."""
    return Tm0 * (1.0 - 1.0 / gamma) + Tc / gamma


def fit_hoffman_weeks(tcs: Sequence[float], tms: Sequence[float]) -> tuple[float, float]:
    """Extrapolate T_m(T_c) to the line T_m = T_c; returns (T_m^0, gamma)."""
    slope, intercept, _ = linear_fit(list(tcs), list(tms))
    if not 0.0 < slope < 1.0:
        raise ValueError("Hoffman-Weeks fit requires 0 < slope < 1 (thickening factor gamma > 1).")
    tm0 = intercept / (1.0 - slope)
    return tm0, 1.0 / slope


def lauritzen_hoffman_growth(
    temperature: float, Tm0: float, Tg: float, G0: float, Kg: float, U: float = 6280.0
) -> float:
    """Lauritzen-Hoffman spherulite growth rate (same units as G_0).

    G = G_0 exp[-U* / (R (T - T_inf))] exp[-K_g / (T dT f)] with dT = T_m^0 - T, f = 2T/(T + T_m^0)
    and T_inf = T_g - 30 K. U* = 6280 J/mol and K_g (in K^2) are the usual fitting constants.
    Zero above T_m^0 and below T_inf: growth is fastest between T_g and T_m.

    >>> g = lauritzen_hoffman_growth(400.0, 418.7, 237.0, 1.0, 5.0e4)
    >>> round(g * 1e5, 2)
    2.14
    """
    t_inf = Tg - 30.0
    dt = Tm0 - temperature
    if dt <= 0 or temperature <= t_inf:
        return 0.0
    f = 2.0 * temperature / (temperature + Tm0)
    return G0 * math.exp(-U / (R_GAS * (temperature - t_inf))) * math.exp(-Kg / (temperature * dt * f))


def nucleation_constant(
    regime: str, sigma: float, sigma_e: float, b0: float, enthalpy_per_volume: float, Tm0: float
) -> float:
    """K_g = j b_0 sigma sigma_e T_m^0 / (dH k_B), j = 4 (regimes I, III) or 2 (regime II). b_0 in nm, sigma in J/m^2, dH in J/m^3."""
    from .constants import K_B

    reg = regime.strip().upper()
    if reg not in ("I", "II", "III"):
        raise ValueError("regime must be 'I', 'II', or 'III'.")
    j = 2.0 if reg == "II" else 4.0
    return j * b0 * 1e-9 * sigma * sigma_e * Tm0 / (enthalpy_per_volume * K_B)


def melting_point_depression_diluent(
    Tm0: float,
    phi_diluent: float,
    chi: float,
    enthalpy_per_mole_repeat: float,
    repeat_molar_volume: float,
    diluent_molar_volume: float,
) -> float:
    """Flory diluent equation: 1/T_m - 1/T_m^0 = (R V_u / (dH_u V_1)) (phi_1 - chi phi_1^2). Volumes in cm^3/mol, dH_u in J/mol.

    >>> round(melting_point_depression_diluent(418.7, 0.5, 0.2, 8200.0, 32.9, 100.0), 1)   # PE (per C2H4 unit)
    393.9
    """
    if not 0.0 <= phi_diluent < 1.0:
        raise ValueError("phi_diluent must lie in [0, 1).")
    activity_term = phi_diluent - chi * phi_diluent**2
    if activity_term < -1e-15:
        raise ValueError("phi_diluent - chi * phi_diluent^2 < 0 lies in the phase-separated poor-diluent regime.")
    inv = 1.0 / Tm0 + R_GAS * repeat_molar_volume / (enthalpy_per_mole_repeat * diluent_molar_volume) * activity_term
    return 1.0 / inv


def melting_point_depression_copolymer(
    Tm0: float, crystallizable_fraction: float, enthalpy_per_mole_repeat: float
) -> float:
    """Flory copolymer equation: 1/T_m - 1/T_m^0 = -(R / dH_u) ln X_A (X_A = mole fraction of crystallisable units)."""
    if not 0.0 < crystallizable_fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1].")
    inv = 1.0 / Tm0 - R_GAS / enthalpy_per_mole_repeat * math.log(crystallizable_fraction)
    return 1.0 / inv


def melting_point_molar_mass(Tm0: float, Mn: float, monomer_mass: float, enthalpy_per_mole_repeat: float) -> float:
    """End-group depression 1/T_m - 1/T_m^0 = (2 R / dH_u)(M_0 / M_n) (Flory)."""
    inv = 1.0 / Tm0 + 2.0 * R_GAS / enthalpy_per_mole_repeat * monomer_mass / Mn
    return 1.0 / inv


def entropy_of_fusion(enthalpy_per_mole_repeat: float, Tm0: float) -> float:
    """dS_u = dH_u / T_m^0 [J/(mol K)]."""
    return enthalpy_per_mole_repeat / Tm0


def long_period(lamellar_thickness: float, crystallinity: float) -> float:
    """Long period L = l_c / X_c (two-phase lamellar stack) [nm]."""
    return lamellar_thickness / crystallinity
