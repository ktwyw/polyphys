"""Polymer blends and block copolymers: miscibility, phase diagrams, microphase separation and interfaces.

Blends (Flory-Huggins, N_A and N_B sites per chain, volume fraction phi of A)
    f / kT    = (phi/N_A) ln phi + ((1-phi)/N_B) ln(1-phi) + chi phi (1-phi)
    spinodal  chi_s = 1/2 [1/(N_A phi) + 1/(N_B (1-phi))]
    critical  phi_c = sqrt(N_B)/(sqrt(N_A)+sqrt(N_B)),   chi_c = 1/2 (1/sqrt(N_A) + 1/sqrt(N_B))^2
    Chains are long, so chi_c ~ 2/N is tiny: most polymer pairs are immiscible.

Interfaces between immiscible homopolymers (Helfand-Tagami, strong segregation)
    width     w = 2 b / sqrt(6 chi)        interfacial tension  gamma = (b k T / v) sqrt(chi / 6)

Diblock copolymers (f = fraction of A, N total)
    mean-field spinodal (Leibler 1980) from the RPA structure factor, (chi N)_s = 10.495 at f = 1/2
    strong segregation lamellar period  d ~ 1.1 b N^(2/3) chi^(1/6)  (Semenov / Helfand)
    morphology by composition: spheres, cylinders, gyroid, lamellae

Examples
--------
>>> round(critical_chi(1000, 1000), 4)
0.002
>>> round(leibler_spinodal(0.5), 3)
10.495
>>> morphology(0.5)
'lamellae'
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ._solvers import minimize_scalar
from .constants import K_B
from .solutions import binodal as _binodal
from .solutions import critical_point, free_energy_of_mixing, spinodal_chi, spinodal_compositions


# ---------------------------------------------------------------------------- blends
def blend_free_energy(phi: float, N_A: float, N_B: float, chi: float) -> float:
    """Flory-Huggins free energy of mixing per site in k_B T."""
    return free_energy_of_mixing(phi, N_A, chi, N_B)


def blend_spinodal_chi(phi: float, N_A: float, N_B: float) -> float:
    return spinodal_chi(phi, N_A, N_B)


def critical_chi(N_A: float, N_B: float) -> float:
    """chi_c of a blend."""
    return critical_point(N_A, N_B)[1]


def critical_composition(N_A: float, N_B: float) -> float:
    return critical_point(N_A, N_B)[0]


def blend_binodal(N_A: float, N_B: float, chi: float) -> tuple[float, float] | None:
    """Coexisting compositions of a blend, or None if miscible."""
    return _binodal(N_A, chi, N_B)


def blend_spinodal(N_A: float, N_B: float, chi: float) -> tuple[float, float] | None:
    return spinodal_compositions(N_A, chi, N_B)


def is_miscible(N_A: float, N_B: float, chi: float) -> bool:
    return chi <= critical_chi(N_A, N_B)


def phase_diagram(N_A: float, N_B: float, chi_values: list[float]) -> list[tuple[float, float, float, float, float]]:
    """Table of (chi, phi_bin_lo, phi_bin_hi, phi_sp_lo, phi_sp_hi) for chi above the critical value."""
    rows = []
    for chi in chi_values:
        b = blend_binodal(N_A, N_B, chi)
        s = blend_spinodal(N_A, N_B, chi)
        if b and s:
            rows.append((chi, b[0], b[1], s[0], s[1]))
    return rows


def temperature_phase_diagram(
    N_A: float, N_B: float, A: float, B: float, temperatures: list[float]
) -> list[tuple[float, float, float, float, float]]:
    """Binodal and spinodal vs temperature for chi(T) = A + B/T; rows (T, bin_lo, bin_hi, sp_lo, sp_hi)."""
    rows = []
    for t in temperatures:
        chi = A + B / t
        b = blend_binodal(N_A, N_B, chi)
        s = blend_spinodal(N_A, N_B, chi)
        if b and s:
            rows.append((t, b[0], b[1], s[0], s[1]))
    return rows


def critical_temperature(N_A: float, N_B: float, A: float, B: float) -> float | None:
    """Temperature where chi(T) = A + B/T equals chi_c (UCST if B > 0, LCST if B < 0); None if never.

    >>> round(critical_temperature(100, 100, 0.0, 3.0), 6)
    150.0
    >>> critical_temperature(1000, 1000, 0.028, 3.9) is None   # PS/PMMA never mixes at this length
    True
    """
    chi_c = critical_chi(N_A, N_B)
    if B == 0.0 or (chi_c - A) / B <= 0:
        return None
    return B / (chi_c - A)


def second_derivative(phi: float, N_A: float, N_B: float, chi: float) -> float:
    """d^2 f / d phi^2 = 1/(N_A phi) + 1/(N_B (1-phi)) - 2 chi (negative inside the spinodal)."""
    return 1.0 / (N_A * phi) + 1.0 / (N_B * (1.0 - phi)) - 2.0 * chi


def decomposition_mechanism(phi: float, N_A: float, N_B: float, chi: float) -> str:
    """'stable', 'metastable (nucleation and growth)' or 'unstable (spinodal decomposition)'."""
    b = blend_binodal(N_A, N_B, chi)
    if b is None or not b[0] < phi < b[1]:
        return "stable"
    return (
        "unstable (spinodal decomposition)"
        if second_derivative(phi, N_A, N_B, chi) < 0
        else "metastable (nucleation and growth)"
    )


def rpa_structure_factor(q: float, phi: float, N_A: float, N_B: float, chi: float, b: float) -> float:
    """RPA S(q)/v = [1/(phi N_A P_A) + 1/((1-phi) N_B P_B) - 2 chi]^-1 with Debye P(q^2 R_g^2) (q in 1/nm, b in nm)."""
    from .scattering import debye

    pa = debye(q**2 * N_A * b**2 / 6.0)
    pb = debye(q**2 * N_B * b**2 / 6.0)
    inv = 1.0 / (phi * N_A * pa) + 1.0 / ((1.0 - phi) * N_B * pb) - 2.0 * chi
    if inv <= 0:
        return math.inf
    return 1.0 / inv


# ---------------------------------------------------------------------------- interfaces
def interfacial_width(chi: float, b: float) -> float:
    """Helfand-Tagami interfacial width w = 2 b / sqrt(6 chi) [nm].

    >>> round(interfacial_width(0.04, 0.7), 2)   # PS/PMMA-like
    2.86
    """
    if chi <= 0:
        raise ValueError("An interface needs chi > 0.")
    return 2.0 * b / math.sqrt(6.0 * chi)


def interfacial_tension(chi: float, b: float, monomer_volume: float, temperature: float) -> float:
    """gamma = (b k T / v) sqrt(chi / 6) [N/m] with b in nm and v in nm^3.

    >>> round(interfacial_tension(0.04, 0.7, 0.17, 450.0) * 1e3, 2)   # mN/m
    2.09
    """
    return b * 1e-9 * K_B * temperature / (monomer_volume * 1e-27) * math.sqrt(chi / 6.0)


def finite_chain_interfacial_width(chi: float, b: float, N: float) -> float:
    """Broadened width w = (2 b / sqrt(6 chi)) [1 - 2 ln 2 / (chi N)]^(-1/2) (Broseta et al. 1990)."""
    two_ln2 = 2.0 * math.log(2.0)
    if chi * N <= two_ln2:
        raise ValueError(
            "Broseta finite-chain formula requires chi * N > 2 ln 2 (immiscible regime above chi_c N = 2)."
        )
    return interfacial_width(chi, b) / math.sqrt(1.0 - two_ln2 / (chi * N))


# ---------------------------------------------------------------------------- block copolymers
def _g1(f: float, x: float) -> float:
    """Debye-like function g_1(f, x) = 2 [f x + exp(-f x) - 1] / x^2 for x = q^2 R_g^2 >= 0."""
    if x < 0.0:
        raise ValueError("x = q^2 R_g^2 must be non-negative.")
    if abs(f * x) < 1e-3:  # series: the closed form loses all digits to cancellation as x -> 0
        y = f * x
        return f**2 * (1.0 - y / 3.0 + y**2 / 12.0 - y**3 / 60.0)
    return 2.0 * (f * x + math.exp(-f * x) - 1.0) / x**2


def leibler_F(x: float, f: float) -> float:
    """Leibler's F(x, f) with x = q^2 R_g^2; the RPA structure factor is S(q)/N = 1/[F(x,f) - 2 chi N].

    F diverges as x -> 0 (the correlation hole: S(0) = 0); ``math.inf`` is returned at x = 0.
    """
    if x <= 0.0:
        return math.inf
    g_full = _g1(1.0, x)
    g_a = _g1(f, x)
    g_b = _g1(1.0 - f, x)
    denom = g_a * g_b - 0.25 * (g_full - g_a - g_b) ** 2
    return g_full / denom if denom > 0.0 else math.inf


def _leibler_x_upper(f: float) -> float:
    return max(40.0, 10.0 / min(f, 1.0 - f))


def leibler_spinodal(f: float = 0.5) -> float:
    """Mean-field (chi N)_s at which S(q*) diverges: min_x F(x, f) / 2. Equals 10.495 at f = 1/2."""
    if not 0.0 < f < 1.0:
        raise ValueError("f must be strictly between 0 and 1.")
    x_star = minimize_scalar(lambda x: leibler_F(x, f), 0.1, _leibler_x_upper(f))
    return 0.5 * leibler_F(x_star, f)


def leibler_peak_position(f: float = 0.5) -> float:
    """x* = (q* R_g)^2 of the scattering peak; q* R_g = 1.946 at f = 1/2.

    >>> round(math.sqrt(leibler_peak_position(0.5)), 3)
    1.946
    """
    if not 0.0 < f < 1.0:
        raise ValueError("f must be strictly between 0 and 1.")
    return minimize_scalar(lambda x: leibler_F(x, f), 0.1, _leibler_x_upper(f))


def diblock_structure_factor(q: float, f: float, N: float, chi: float, b: float) -> float:
    """RPA S(q)/N for a diblock copolymer melt (q in 1/nm, b in nm); infinite at the spinodal."""
    x = q**2 * N * b**2 / 6.0
    inv = leibler_F(x, f) - 2.0 * chi * N
    return math.inf if inv <= 0 else 1.0 / inv


def order_disorder_chi_n(f: float = 0.5, *, spinodal_proxy: bool = False) -> float:
    """Mean-field order-disorder transition (chi N)_ODT.

    In Leibler's (1980) fourth-order Landau expansion, the second-order ODT coincides with the
    RPA spinodal ``(chi N)_s = 10.495`` strictly at ``f = 1/2``. For asymmetric ``f != 1/2``, a
    cubic vertex induces a weak first-order transition to BCC spheres slightly below ``(chi N)_s(f)``;
    pass ``spinodal_proxy=True`` (or call :func:`leibler_spinodal` directly) to evaluate the RPA
    spinodal proxy away from ``f = 1/2``.
    """
    if abs(f - 0.5) > 1e-12 and not spinodal_proxy:
        raise ValueError(
            "Exact mean-field ODT equals the RPA spinodal only at symmetric f = 0.5; "
            "call leibler_spinodal(f) (or pass spinodal_proxy=True) for asymmetric f != 0.5."
        )
    return leibler_spinodal(f)


def morphology(f: float, chi_n: float | None = None) -> str:
    """Rough strong-segregation morphology by minority-block fraction.

    spheres (< 0.17), cylinders (0.17-0.28), gyroid (0.28-0.34), lamellae (0.34-0.5), mirrored above 0.5.
    """
    if chi_n is not None and chi_n < leibler_spinodal(f):
        return "disordered"
    fm = min(f, 1.0 - f)
    if fm < 0.17:
        return "spheres (BCC)"
    if fm < 0.28:
        return "cylinders (hexagonal)"
    if fm < 0.34:
        return "gyroid"
    return "lamellae"


def lamellar_period(N: float, chi: float, b: float, prefactor: float = 1.1) -> float:
    """Strong-segregation lamellar period d ~ prefactor * b N^(2/3) chi^(1/6) [nm].

    >>> round(lamellar_period(1000, 0.1, 0.7), 1)
    52.5
    """
    return prefactor * b * N ** (2.0 / 3.0) * chi ** (1.0 / 6.0)


def weak_segregation_period(N: float, b: float, f: float = 0.5) -> float:
    """Period near the ODT, d = 2 pi / q* with q* R_g = sqrt(x*) [nm]."""
    rg = b * math.sqrt(N / 6.0)
    return 2.0 * math.pi * rg / math.sqrt(leibler_peak_position(f))


def segregation_regime(chi_n: float, f: float = 0.5) -> str:
    """'disordered', 'weak segregation' (near the ODT) or 'strong segregation' (chi N > ~50)."""
    if chi_n < leibler_spinodal(f):
        return "disordered"
    return "weak segregation" if chi_n < 50.0 else "strong segregation"


@dataclass(frozen=True)
class Diblock:
    """An A-B diblock copolymer melt: N total segments, fraction f of A, Kuhn length b [nm]."""

    N: float
    f: float
    chi: float
    b: float

    @property
    def chi_n(self) -> float:
        return self.chi * self.N

    @property
    def regime(self) -> str:
        return segregation_regime(self.chi_n, self.f)

    @property
    def morphology(self) -> str:
        return morphology(self.f, self.chi_n)

    @property
    def period(self) -> float:
        if self.regime != "strong segregation":
            return weak_segregation_period(self.N, self.b, self.f)
        f_ratio = math.sqrt(leibler_peak_position(0.5) / leibler_peak_position(self.f))
        return lamellar_period(self.N, self.chi, self.b) * f_ratio

    def structure_factor(self, q: float) -> float:
        return diblock_structure_factor(q, self.f, self.N, self.chi, self.b)
