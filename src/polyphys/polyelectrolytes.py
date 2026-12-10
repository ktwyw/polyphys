"""Polyelectrolytes: Bjerrum and Debye lengths, Manning condensation and electrostatic stiffening.

    Bjerrum length      l_B = e^2 / (4 pi eps_0 eps_r k T)         (0.71 nm in water at 25 degC)
    Debye length        kappa^-1 = (8 pi l_B N_A I)^(-1/2)         (I = ionic strength, 1:1 salt: I = c_s)
    Manning parameter   xi = l_B / A   (A = distance between charges along the chain)
    Condensation        if xi > 1 counterions condense until the effective charge spacing equals l_B
    OSF persistence     l_OSF = l_B / (4 kappa^2 A^2)                (electrostatic stiffening)
    Polyelectrolyte     stretched chain of electrostatic blobs; R ~ N b (u f^2)^(1/3) in salt-free solution

Units: lengths in nm, temperature in K, concentrations in mol/L.

Examples
--------
>>> round(bjerrum_length(298.15), 3)
0.715
>>> round(debye_length(0.1), 3)        # 0.1 M NaCl
0.961
>>> round(manning_parameter(0.17), 2)  # DNA: 0.17 nm between phosphates
4.21
"""

from __future__ import annotations

import math

from .constants import E_CHARGE, EPS_0, K_B, N_A

WATER_RELATIVE_PERMITTIVITY = 78.4
"""Relative permittivity of water at 25 degC."""


def bjerrum_length(temperature: float = 298.15, relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY) -> float:
    """l_B = e^2 / (4 pi eps_0 eps_r k_B T) [nm]."""
    return E_CHARGE**2 / (4.0 * math.pi * EPS_0 * relative_permittivity * K_B * temperature) * 1e9


def ionic_strength(concentrations: list[float], valences: list[int]) -> float:
    """I = 1/2 sum c_i z_i^2 [mol/L]."""
    return 0.5 * sum(c * z**2 for c, z in zip(concentrations, valences))


def debye_length(
    ionic_strength_m: float, temperature: float = 298.15, relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY
) -> float:
    """kappa^-1 = 1 / sqrt(8 pi l_B N_A I) [nm] with I in mol/L (0.304 / sqrt(I) nm in water)."""
    if ionic_strength_m <= 0:
        raise ValueError("ionic strength must be positive.")
    lb = bjerrum_length(temperature, relative_permittivity) * 1e-9
    i_per_m3 = ionic_strength_m * 1e3 * N_A
    return 1.0 / math.sqrt(8.0 * math.pi * lb * i_per_m3) * 1e9


def manning_parameter(
    charge_spacing: float, temperature: float = 298.15, relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY
) -> float:
    """xi = l_B / A with the mean axial distance A between charges [nm]."""
    return bjerrum_length(temperature, relative_permittivity) / charge_spacing


def condensed_fraction(
    charge_spacing: float,
    valence: int = 1,
    temperature: float = 298.15,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY,
) -> float:
    """Fraction of counterions condensed by Manning's criterion: 1 - 1/(z xi) if z xi > 1, else 0.

    >>> round(condensed_fraction(0.17), 3)   # DNA: 76 % of monovalent counterions condensed
    0.762
    """
    xi = manning_parameter(charge_spacing, temperature, relative_permittivity)
    return max(0.0, 1.0 - 1.0 / (valence * xi))


def effective_charge_spacing(
    charge_spacing: float,
    temperature: float = 298.15,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY,
    *,
    valence: int = 1,
) -> float:
    """After Manning condensation of z-valent counterions, effective spacing cannot be shorter than z l_B [nm]."""
    if valence < 1:
        raise ValueError("counterion valence must be a positive integer >= 1.")
    return max(charge_spacing, valence * bjerrum_length(temperature, relative_permittivity))


def osf_persistence_length(
    charge_spacing: float,
    ionic_strength_m: float,
    temperature: float = 298.15,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY,
    *,
    valence: int = 1,
) -> float:
    """Odijk-Skolnick-Fixman electrostatic persistence length l_OSF = l_B / (4 kappa^2 A_eff^2) [nm].

    Uses the effective (Manning-renormalised) charge spacing ``A_eff = max(A, z l_B)``.
    """
    a = effective_charge_spacing(charge_spacing, temperature, relative_permittivity, valence=valence)
    kappa = 1.0 / debye_length(ionic_strength_m, temperature, relative_permittivity)
    return bjerrum_length(temperature, relative_permittivity) / (4.0 * kappa**2 * a**2)


def total_persistence_length(
    intrinsic: float,
    charge_spacing: float,
    ionic_strength_m: float,
    temperature: float = 298.15,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY,
    *,
    valence: int = 1,
) -> float:
    """l_p = l_0 + l_OSF [nm]."""
    return intrinsic + osf_persistence_length(
        charge_spacing, ionic_strength_m, temperature, relative_permittivity, valence=valence
    )


def electrostatic_blob(
    N: float,
    b: float,
    charge_fraction: float,
    temperature: float = 298.15,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY,
    *,
    manning_condensation: bool = False,
) -> tuple[float, float]:
    """(blob size xi_e, monomers per blob g_e) in salt-free solution: g_e = (u f^2)^(-2/3), xi_e = b g_e^(1/2).

    u = l_B / b is the reduced Bjerrum length and f the fraction of charged monomers. Pass
    ``manning_condensation=True`` to renormalise strongly charged backbones (u * f > 1) via
    ``f_eff = min(f, 1/u)`` so ``g_e >= 1``. When f = 0 (or g_e >= N), the entire chain lies inside
    a single Gaussian blob of size b sqrt(N).
    """
    if N <= 0.0 or b <= 0.0:
        raise ValueError("N and b must be positive.")
    if not 0.0 <= charge_fraction <= 1.0:
        raise ValueError("charge_fraction must lie between 0 and 1.")
    if charge_fraction == 0.0:
        return b * math.sqrt(N), float(N)
    u = bjerrum_length(temperature, relative_permittivity) / b
    f_eff = min(charge_fraction, 1.0 / u) if (manning_condensation and u > 0.0) else charge_fraction
    g = min((u * f_eff**2) ** (-2.0 / 3.0), float(N))
    if manning_condensation:
        g = max(min(1.0, float(N)), g)
    return b * math.sqrt(g), g


def salt_free_chain_size(
    N: float,
    b: float,
    charge_fraction: float,
    temperature: float = 298.15,
    relative_permittivity: float = WATER_RELATIVE_PERMITTIVITY,
    *,
    manning_condensation: bool = False,
) -> float:
    """Extended polyelectrolyte: R = (N / g_e) xi_e [nm] (chain of electrostatic blobs), floored at b sqrt(N) and capped at N b."""
    xi, g = electrostatic_blob(
        N, b, charge_fraction, temperature, relative_permittivity, manning_condensation=manning_condensation
    )
    return min((N / g) * xi, N * b)


def donnan_ratio(polyion_charge_concentration: float, salt_concentration: float) -> float:
    """Donnan partition: ratio of salt inside to outside a gel/solution with fixed-charge concentration c_p (1:1 salt)."""
    cp, cs = polyion_charge_concentration, salt_concentration
    if cp < 0.0 or cs < 0.0:
        raise ValueError("concentrations must be non-negative.")
    if cs == 0.0:
        return 0.0 if cp > 0.0 else 1.0
    return (2.0 * cs) / (math.hypot(cp, 2.0 * cs) + cp)


def donnan_osmotic_pressure(
    polyion_charge_concentration: float, salt_concentration: float, temperature: float = 298.15
) -> float:
    """Ideal Donnan osmotic pressure of counterions, R T [sqrt(c_p^2 + 4 c_s^2) - 2 c_s] [Pa] (c in mol/L)."""
    from .constants import R_GAS

    cp, cs = polyion_charge_concentration, salt_concentration
    if cp < 0.0 or cs < 0.0:
        raise ValueError("concentrations must be non-negative.")
    if cp == 0.0:
        return 0.0
    return R_GAS * temperature * (cp**2 / (math.hypot(cp, 2.0 * cs) + 2.0 * cs)) * 1e3
