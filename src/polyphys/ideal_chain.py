"""Ideal (Gaussian) chains: freely jointed, freely rotating, Kuhn and worm-like chain models.

An ideal chain has no interactions between monomers far apart along the chain. All ideal
models share the same large-scale statistics, <R^2> = N b^2 (N Kuhn monomers of length b):

====================  =====================================================================
Freely jointed        <R^2> = n l^2                           (C_inf = 1)
Freely rotating       C_inf = (1 + cos theta) / (1 - cos theta), theta = bond-angle supplement
Hindered rotation     C_inf = [(1+cos theta)/(1-cos theta)] [(1+<cos phi>)/(1-<cos phi>)]
Kuhn chain            <R^2> = C_inf n l^2 = N b^2,  R_max = N b
Worm-like (Kratky-    <R^2> = 2 l_p L - 2 l_p^2 [1 - exp(-L/l_p)],   b = 2 l_p
  Porod)
Radius of gyration    <R_g^2> = <R^2> / 6 (linear ideal chain)
====================  =====================================================================

The end-to-end vector of a long ideal chain is Gaussian,
P(R) = (3 / 2 pi N b^2)^(3/2) exp(-3 R^2 / 2 N b^2), which makes the chain an entropic
spring with k_spring = 3 k_B T / (N b^2).

Units: lengths in nm, temperatures in K, energies in J. Forces are returned in N (1 pN = 1e-12 N).

Examples
--------
>>> round(freely_rotating_characteristic_ratio(68.0), 2)
2.2
>>> ch = IdealChain(N=1000, b=1.0)
>>> round(ch.end_to_end, 2), round(ch.radius_of_gyration, 2), ch.contour_length
(31.62, 12.91, 1000.0)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import C_C_BOND, K_B, TETRAHEDRAL_ANGLE_DEG
from .polymers import Polymer

DNA_PERSISTENCE_LENGTH = 50.0
"""Persistence length of double-stranded DNA [nm] (physiological salt)."""

DNA_RISE_PER_BASE_PAIR = 0.34
"""Contour length per base pair of B-DNA [nm]."""

DNA_MASS_PER_BASE_PAIR = 650.0
"""Approximate molar mass per base pair of dsDNA [g/mol]."""


# ---------------------------------------------------------------------------- local models
def freely_jointed_mean_square(n_bonds: float, bond_length: float = C_C_BOND) -> float:
    """<R^2> = n l^2 of a freely jointed chain [nm^2]."""
    return n_bonds * bond_length**2


def freely_rotating_characteristic_ratio(bond_angle_supplement_deg: float = TETRAHEDRAL_ANGLE_DEG) -> float:
    """C_inf = (1 + cos theta) / (1 - cos theta) for the freely rotating chain."""
    c = math.cos(math.radians(bond_angle_supplement_deg))
    return (1.0 + c) / (1.0 - c)


def hindered_rotation_characteristic_ratio(
    mean_cos_torsion: float, bond_angle_supplement_deg: float = TETRAHEDRAL_ANGLE_DEG
) -> float:
    """C_inf of the hindered-rotation model with <cos phi> of the torsion angle.

    >>> round(hindered_rotation_characteristic_ratio(0.5), 2)
    6.59
    """
    if not -1.0 < mean_cos_torsion < 1.0:
        raise ValueError("<cos phi> must lie strictly between -1 and 1.")
    return (
        freely_rotating_characteristic_ratio(bond_angle_supplement_deg)
        * (1 + mean_cos_torsion)
        / (1 - mean_cos_torsion)
    )


def mean_cos_torsion(trans_fraction: float, gauche_angle_deg: float = 120.0) -> float:
    """<cos phi> for a three-state (trans, gauche+, gauche-) rotational-isomeric chain.

    trans: phi = 0 (cos = 1); gauche: phi = +-120 degrees.
    """
    if not 0.0 <= trans_fraction <= 1.0:
        raise ValueError("trans_fraction must be between 0 and 1.")
    return trans_fraction + (1.0 - trans_fraction) * math.cos(math.radians(gauche_angle_deg))


def trans_fraction(energy_difference: float, temperature: float) -> float:
    """Boltzmann fraction of trans states, 1 / (1 + 2 exp(-dE / kT)), dE = E_gauche - E_trans [J]."""
    return 1.0 / (1.0 + 2.0 * math.exp(-energy_difference / (K_B * temperature)))


def characteristic_ratio_finite(n_bonds: float, bond_angle_supplement_deg: float = TETRAHEDRAL_ANGLE_DEG) -> float:
    """C_n of the freely rotating chain with a finite number of bonds (approaches C_inf from below)."""
    c = math.cos(math.radians(bond_angle_supplement_deg))
    return (1 + c) / (1 - c) - (2 * c / n_bonds) * (1 - c**n_bonds) / (1 - c) ** 2


def kuhn_length(
    characteristic_ratio: float, bond_length: float = C_C_BOND, max_extension_factor: float | None = None
) -> float:
    """Kuhn length b = C_inf l / cos(theta/2) for a carbon backbone (default cos(34 deg) = 0.83).

    ``max_extension_factor`` overrides cos(theta/2) = R_max / (n l).
    """
    f = math.cos(math.radians(TETRAHEDRAL_ANGLE_DEG) / 2) if max_extension_factor is None else max_extension_factor
    return characteristic_ratio * bond_length / f


def number_of_kuhn_monomers(
    n_bonds: float, characteristic_ratio: float, bond_length: float = C_C_BOND, b: float | None = None
) -> float:
    """N_K = C_inf n l^2 / b^2."""
    if b is None:
        b = kuhn_length(characteristic_ratio, bond_length)
    return characteristic_ratio * n_bonds * bond_length**2 / b**2


# ---------------------------------------------------------------------------- Gaussian chain statistics
def end_to_end_pdf(r: float, N: float, b: float) -> float:
    """3D Gaussian probability density of the end-to-end vector [1/nm^3]."""
    nb2 = N * b**2
    return (3.0 / (2.0 * math.pi * nb2)) ** 1.5 * math.exp(-1.5 * r**2 / nb2)


def end_to_end_radial_pdf(r: float, N: float, b: float) -> float:
    """Radial distribution 4 pi r^2 P(r) of the end-to-end distance [1/nm]."""
    return 4.0 * math.pi * r**2 * end_to_end_pdf(r, N, b)


def most_probable_end_to_end(N: float, b: float) -> float:
    """Peak of the radial distribution, r* = b sqrt(2 N / 3) [nm]."""
    return b * math.sqrt(2.0 * N / 3.0)


def mean_end_to_end(N: float, b: float) -> float:
    """<|R|> = b sqrt(8 N / 3 pi) [nm] (slightly below the rms value)."""
    return b * math.sqrt(8.0 * N / (3.0 * math.pi))


def probability_end_to_end_below(r: float, N: float, b: float) -> float:
    """Probability that the end-to-end distance is below ``r`` (Maxwell distribution CDF)."""
    a = math.sqrt(1.5 / (N * b**2))  # P ~ exp(-a^2 r^2)
    x = a * r
    return math.erf(x) - 2.0 * x * math.exp(-(x**2)) / math.sqrt(math.pi)


def radius_of_gyration_ideal(N: float, b: float) -> float:
    """R_g = b sqrt(N / 6) [nm] for a linear ideal chain."""
    return b * math.sqrt(N / 6.0)


def radius_of_gyration_ring(N: float, b: float) -> float:
    """R_g = b sqrt(N / 12) [nm] for an ideal ring."""
    return b * math.sqrt(N / 12.0)


def radius_of_gyration_star(N_arm: float, b: float, arms: int) -> float:
    """R_g of an ideal f-arm star with N_arm monomers per arm: R_g^2 = (b^2 N_arm / 6)(3 - 2/f)."""
    return b * math.sqrt(N_arm / 6.0 * (3.0 - 2.0 / arms))


def entropic_spring_constant(N: float, b: float, temperature: float) -> float:
    """Spring constant k = 3 k_B T / (N b^2) of an ideal chain [N/m] (b in nm).

    >>> round(entropic_spring_constant(100, 1.0, 300.0) * 1e3, 4)   # in pN/nm
    0.1243
    """
    return 3.0 * K_B * temperature / (N * (b * 1e-9) ** 2)


def stretching_free_energy(r: float, N: float, b: float, temperature: float) -> float:
    """Free energy 3 k_B T r^2 / (2 N b^2) of an ideal chain held at end-to-end distance r [J]."""
    return 1.5 * K_B * temperature * r**2 / (N * b**2)


def gaussian_force(r: float, N: float, b: float, temperature: float) -> float:
    """Entropic restoring force f = 3 k_B T r / (N b^2) [N] (r, b in nm)."""
    return entropic_spring_constant(N, b, temperature) * r * 1e-9


# ---------------------------------------------------------------------------- worm-like chain
def wlc_mean_square_end_to_end(contour_length: float, persistence_length: float) -> float:
    """Kratky-Porod <R^2> = 2 l_p L - 2 l_p^2 [1 - exp(-L / l_p)] [nm^2].

    >>> round(wlc_mean_square_end_to_end(1000.0, 50.0), 1)   # long limit: 2 l_p L - 2 l_p^2
    95000.0
    """
    lp, big_l = persistence_length, contour_length
    if big_l == 0.0:
        return 0.0
    x = big_l / lp
    if x < 0.05:
        return big_l**2 * (1.0 - x / 3.0 + x**2 / 12.0 - x**3 / 60.0 + x**4 / 360.0 - x**5 / 2520.0)
    return 2.0 * lp * big_l + 2.0 * lp**2 * math.expm1(-x)


def wlc_radius_of_gyration_squared(contour_length: float, persistence_length: float) -> float:
    """Benoit-Doty <R_g^2> of a worm-like chain [nm^2]."""
    lp, big_l = persistence_length, contour_length
    if big_l == 0.0:
        return 0.0
    x = big_l / lp
    if x < 0.05:
        return (big_l**2 / 12.0) * (1.0 - x / 5.0 + x**2 / 30.0 - x**3 / 210.0 + x**4 / 1680.0 - x**5 / 15120.0)
    return lp**2 * (x / 3.0 - 1.0 + 2.0 / x + 2.0 * math.expm1(-x) / x**2)


def wlc_rigidity_regime(contour_length: float, persistence_length: float) -> str:
    """'rigid rod' (L << l_p), 'semiflexible' or 'flexible coil' (L >> l_p)."""
    ratio = contour_length / persistence_length
    if ratio < 0.1:
        return "rigid rod"
    if ratio < 10.0:
        return "semiflexible"
    return "flexible coil"


def persistence_length_from_kuhn(b: float) -> float:
    """l_p = b / 2 [nm]."""
    return 0.5 * b


def persistence_length_from_bending_rigidity(bending_rigidity: float, temperature: float) -> float:
    """l_p = kappa / (k_B T) [nm] with the bending rigidity kappa in J nm."""
    return bending_rigidity / (K_B * temperature)


def dna_contour_length(base_pairs: float) -> float:
    """Contour length of B-DNA [nm]."""
    return base_pairs * DNA_RISE_PER_BASE_PAIR


# ---------------------------------------------------------------------------- chain object
@dataclass(frozen=True)
class IdealChain:
    """An ideal chain of ``N`` Kuhn monomers of length ``b`` [nm]."""

    N: float
    b: float

    @property
    def mean_square_end_to_end(self) -> float:
        return self.N * self.b**2

    @property
    def end_to_end(self) -> float:
        """Root-mean-square end-to-end distance R_0 = b sqrt(N) [nm]."""
        return self.b * math.sqrt(self.N)

    @property
    def radius_of_gyration(self) -> float:
        return radius_of_gyration_ideal(self.N, self.b)

    @property
    def contour_length(self) -> float:
        """R_max = N b [nm]."""
        return self.N * self.b

    @property
    def pervaded_volume(self) -> float:
        """Volume spanned by the coil, V ~ R_0^3 [nm^3]."""
        return self.end_to_end**3

    @property
    def internal_volume_fraction(self) -> float:
        """Fraction of the pervaded volume occupied by the chain's own monomers, ~ N b^3 / R^3 = N^(-1/2)."""
        return self.N * self.b**3 / self.pervaded_volume

    def pdf(self, r: float) -> float:
        return end_to_end_pdf(r, self.N, self.b)

    def radial_pdf(self, r: float) -> float:
        return end_to_end_radial_pdf(r, self.N, self.b)

    def spring_constant(self, temperature: float) -> float:
        return entropic_spring_constant(self.N, self.b, temperature)

    def free_energy(self, r: float, temperature: float) -> float:
        return stretching_free_energy(r, self.N, self.b, temperature)

    def subchain(self, n_monomers: float) -> IdealChain:
        """A section of the chain is itself an ideal chain (self-similarity)."""
        return IdealChain(n_monomers, self.b)


def ideal_chain(polymer: Polymer, molar_mass: float) -> IdealChain:
    """Ideal chain for ``polymer`` of the given molar mass [g/mol] using its Kuhn data.

    >>> from polyphys.polymers import POLYMERS
    >>> round(ideal_chain(POLYMERS["PE"], 1.0e5).end_to_end, 1)
    36.1
    """
    return IdealChain(polymer.kuhn_segments(molar_mass), polymer.kuhn_length)
