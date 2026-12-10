"""Real chains: excluded volume, solvent quality, Flory theory and thermal blobs.

Monomers of a real chain interact. The net two-body interaction is described by the
excluded volume v, which in the lattice (Flory-Huggins) picture is v = b^3 (1 - 2 chi):

====================  ===============================================================
Athermal solvent      v = b^3                   chi = 0
Good solvent          0 < v < b^3                0 < chi < 1/2       R ~ b N^nu, nu = 0.588
Theta solvent         v = 0                     chi = 1/2           R = b N^(1/2)
Poor solvent          v < 0                     chi > 1/2           globule, R ~ N^(1/3)
====================  ===============================================================

Flory theory balances the elastic free energy 3 k T R^2 / (2 N b^2) against the repulsion
k T v N^2 / R^3 and gives R_F = b (v/b^3)^(1/5) N^(3/5), i.e. nu = 3/5 (the exact value is
0.588). Excluded volume only matters on scales larger than the thermal blob,
xi_T = b^4 / |v| containing g_T = b^6 / v^2 monomers: shorter chains (N < g_T) are ideal.

Examples
--------
>>> round(flory_radius(1000, 1.0, 1.0), 1)      # athermal, b = 1 nm
63.1
>>> solvent_quality(0.3)
'good'
>>> cs = chain_size(1000, 1.0, 0.4)              # chi = 0.4, v = 0.2 b^3
>>> cs.regime, round(cs.size, 1), round(cs.thermal_blob_monomers, 1)
('swollen coil', 45.7, 25.0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ._solvers import bisect
from .constants import FLORY_EXPONENT_GOOD, FLORY_EXPONENT_POOR, FLORY_EXPONENT_THETA, K_B
from .polymers import Polymer


def excluded_volume(chi: float, b: float) -> float:
    """Excluded volume v = (1 - 2 chi) b^3 [nm^3] (lattice model)."""
    return (1.0 - 2.0 * chi) * b**3


def excluded_volume_from_theta(b: float, temperature: float, theta: float) -> float:
    """v = b^3 (T - theta) / T [nm^3] near the theta temperature.

    >>> round(excluded_volume_from_theta(1.0, 320.0, 300.0), 4)
    0.0625
    """
    return b**3 * (temperature - theta) / temperature


def chi_from_theta(temperature: float, theta: float, entropic_part: float = 0.0) -> float:
    """chi = A + B/T with chi(theta) = 1/2: chi = A + (1/2 - A) theta / T."""
    return entropic_part + (0.5 - entropic_part) * theta / temperature


def solvent_quality(chi: float, tol: float = 0.01) -> str:
    """'athermal', 'good', 'theta' or 'poor' from the Flory interaction parameter."""
    if chi <= 0.0 + 1e-12:
        return "athermal"
    if abs(chi - 0.5) <= tol:
        return "theta"
    return "good" if chi < 0.5 else "poor"


def flory_exponent(quality: str) -> float:
    """Flory exponent nu for a solvent quality ('good', 'theta', 'poor', 'athermal' or 'melt')."""
    table = {
        "athermal": FLORY_EXPONENT_GOOD,
        "good": FLORY_EXPONENT_GOOD,
        "theta": FLORY_EXPONENT_THETA,
        "melt": FLORY_EXPONENT_THETA,
        "poor": FLORY_EXPONENT_POOR,
    }
    try:
        return table[quality]
    except KeyError:
        raise ValueError(f"quality must be one of {sorted(table)}") from None


def size_scaling(N: float, b: float, nu: float = FLORY_EXPONENT_GOOD, prefactor: float = 1.0) -> float:
    """R = prefactor * b N^nu [nm]."""
    return prefactor * b * N**nu


def flory_radius(N: float, b: float, v: float) -> float:
    """Flory-theory size R_F = b (v / b^3)^(1/5) N^(3/5) [nm] for v > 0."""
    if v <= 0:
        raise ValueError("Flory radius needs a positive excluded volume (good solvent).")
    return b * (v / b**3) ** 0.2 * N**0.6


def thermal_blob_size(b: float, v: float) -> float:
    """xi_T = b^4 / |v| [nm]; infinite at the theta point."""
    return math.inf if v == 0 else b**4 / abs(v)


def thermal_blob_monomers(b: float, v: float) -> float:
    """g_T = b^6 / v^2; infinite at the theta point."""
    return math.inf if v == 0 else b**6 / v**2


def globule_size(N: float, b: float, v: float) -> float:
    """Collapsed globule R ~ b (b^3 / |v|)^(1/3) N^(1/3) [nm] for v < 0."""
    if v >= 0:
        raise ValueError("A globule needs a negative excluded volume (poor solvent).")
    return b * (b**3 / abs(v)) ** (1.0 / 3.0) * N ** (1.0 / 3.0)


def swelling_ratio(N: float, b: float, v: float) -> float:
    """R_F / R_0 = (v / b^3)^(1/5) N^(1/10): how much a good solvent swells the coil."""
    return flory_radius(N, b, v) / (b * math.sqrt(N))


def interpenetration_z(N: float, b: float, v: float) -> float:
    """Excluded-volume parameter z = (3 / 2 pi)^(3/2) v sqrt(N) / b^3 (two-parameter theory)."""
    return (1.5 / math.pi) ** 1.5 * v * math.sqrt(N) / b**3


def expansion_factor(z: float, prefactor: float = 134.0 / 105.0) -> float:
    """Flory expansion factor alpha = R / R_0 from alpha^5 - alpha^3 = prefactor * z.

    The modified Flory equation (prefactor 134/105) is the two-parameter result; Flory's
    original uses 4/3 in the same place. Valid for z >= -0.2 or so (above the theta point).

    >>> round(expansion_factor(0.0), 6)
    1.0
    >>> round(expansion_factor(10.0), 3)
    1.793
    """
    rhs = prefactor * z
    a_min = math.sqrt(0.6)  # alpha^5 - alpha^3 has its minimum, -0.186, at alpha = sqrt(3/5)
    if rhs < a_min**5 - a_min**3:
        raise ValueError("Flory theory for alpha only applies above and slightly below the theta point.")
    return bisect(lambda a: a**5 - a**3 - rhs, a_min, 20.0 + rhs)


@dataclass(frozen=True)
class ChainSize:
    """Result of :func:`chain_size`."""

    N: float
    b: float
    chi: float
    excluded_volume: float
    regime: str
    size: float
    thermal_blob_size: float
    thermal_blob_monomers: float

    @property
    def radius_of_gyration(self) -> float:
        """Approximate R_g: R / sqrt(6) for ideal chains and thermal-blob-matched globules, smoothly approaching R / 2.5 for swollen coils."""
        if self.regime == "swollen coil":
            # Smoothly interpolate R_g / R from the Gaussian blob boundary 1/sqrt(6) at N = g_T
            # to the asymptotic 3D SAW ratio 1/2.5 = 0.4 as the number of thermal blobs N / g_T grows.
            n_blobs = max(1.0, self.N / self.thermal_blob_monomers) if math.isfinite(self.thermal_blob_monomers) and self.thermal_blob_monomers > 0.0 else math.inf
            ratio = 0.4 + (1.0 / math.sqrt(6.0) - 0.4) * math.exp(-0.6 * (n_blobs - 1.0))
            return self.size * ratio
        return self.size / math.sqrt(6.0)


def chain_size(N: float, b: float, chi: float) -> ChainSize:
    """Size of a real chain of N Kuhn monomers of length b [nm] in a solvent with parameter chi.

    Uses Flory/scaling theory with the thermal-blob crossover: chains shorter than g_T are ideal.
    """
    v = excluded_volume(chi, b)
    xi_t = thermal_blob_size(b, v)
    g_t = thermal_blob_monomers(b, v)
    if v == 0 or N <= g_t:
        regime = "ideal (theta)" if v == 0 else "ideal (short chain)"
        size = b * math.sqrt(N)
    elif v > 0:
        regime = "swollen coil"
        size = flory_radius(N, b, v)
    else:
        regime = "globule"
        size = globule_size(N, b, v)
    return ChainSize(N, b, chi, v, regime, size, xi_t, g_t)


def polymer_chain_size(polymer: Polymer, molar_mass: float, chi: float) -> ChainSize:
    """:func:`chain_size` for a database polymer of the given molar mass [g/mol]."""
    return chain_size(polymer.kuhn_segments(molar_mass), polymer.kuhn_length, chi)


# ---------------------------------------------------------------------------- stretched real chains
def tension_blob_size(force: float, temperature: float) -> float:
    """xi = k_B T / f [nm] for a force in N: below this scale the chain is unperturbed.

    >>> round(tension_blob_size(1e-12, 300.0), 2)   # 1 pN
    4.14
    """
    return K_B * temperature / force * 1e9


def pincus_extension(N: float, b: float, force: float, temperature: float, nu: float = FLORY_EXPONENT_GOOD) -> float:
    """Pincus regime: extension R ~ N b (f b / k_B T)^(1/nu - 1) [nm] (b in nm, f in N).

    Valid when k_B T / R_F < f < k_B T / b, i.e. one blob < chain and blob > monomer.
    """
    fb = force * b * 1e-9 / (K_B * temperature)
    return N * b * fb ** (1.0 / nu - 1.0)


def number_of_tension_blobs(
    N: float, b: float, force: float, temperature: float, nu: float = FLORY_EXPONENT_GOOD
) -> float:
    """N / g with g = (xi / b)^(1/nu) monomers per tension blob."""
    xi = tension_blob_size(force, temperature)
    return N / (xi / b) ** (1.0 / nu)
