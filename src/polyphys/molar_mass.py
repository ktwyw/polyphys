"""Molar-mass averages and distributions.

A polymer sample is a mixture of chains of different lengths. Its distribution is described
by the number fraction n_i (or the weight fraction w_i) of chains of molar mass M_i:

=====================  ==============================================
Number average         M_n = sum n_i M_i = 1 / sum (w_i / M_i)
Weight average         M_w = sum n_i M_i^2 / sum n_i M_i = sum w_i M_i
z average              M_z = sum n_i M_i^3 / sum n_i M_i^2
Viscosity average      M_v = (sum w_i M_i^a)^(1/a)   (a = Mark-Houwink exponent)
Dispersity             D = M_w / M_n  (>= 1; 1 for a uniform sample)
=====================  ==============================================

Standard model distributions are provided: the Flory (most probable) distribution of step-growth
and chain-transfer-dominated polymerisations, the Poisson distribution of living polymerisation,
the Schulz-Zimm distribution and the log-normal distribution.

Examples
--------
>>> d = Distribution([1e4, 2e4, 4e4], weight_fractions=[0.25, 0.5, 0.25])
>>> round(d.Mn), round(d.Mw), round(d.dispersity, 3)
(17778, 22500, 1.266)
>>> f = flory(0.99, monomer_mass=100.0)
>>> round(f.Mn), round(f.Mw), round(f.dispersity, 3)
(10000, 19900, 1.99)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Distribution:
    """A discrete molar-mass distribution.

    Build it from molar masses and either ``number_fractions`` (moles of chains) or
    ``weight_fractions`` (mass of chains); the fractions need not be normalised.
    """

    molar_masses: tuple[float, ...]
    number_fractions: tuple[float, ...]

    def __init__(
        self,
        molar_masses: Sequence[float],
        number_fractions: Sequence[float] | None = None,
        *,
        weight_fractions: Sequence[float] | None = None,
    ):
        masses = tuple(float(m) for m in molar_masses)
        if not masses or any(m <= 0 for m in masses):
            raise ValueError("molar_masses must be positive.")
        if (number_fractions is None) == (weight_fractions is None):
            raise ValueError("Give exactly one of number_fractions or weight_fractions.")
        if number_fractions is not None:
            n = [float(x) for x in number_fractions]
        else:
            n = [float(w) / m for w, m in zip(weight_fractions, masses)]  # w_i / M_i is proportional to moles
        if len(n) != len(masses) or any(x < 0 for x in n) or sum(n) <= 0:
            raise ValueError("fractions must be non-negative, non-zero in total and match molar_masses.")
        total = sum(n)
        object.__setattr__(self, "molar_masses", masses)
        object.__setattr__(self, "number_fractions", tuple(x / total for x in n))

    # ------------------------------------------------------------------ moments
    def moment(self, k: int) -> float:
        """k-th moment of the number distribution, sum n_i M_i^k."""
        return sum(n * m**k for n, m in zip(self.number_fractions, self.molar_masses))

    @property
    def weight_fractions(self) -> tuple[float, ...]:
        m1 = self.moment(1)
        return tuple(n * m / m1 for n, m in zip(self.number_fractions, self.molar_masses))

    @property
    def Mn(self) -> float:
        """Number-average molar mass [g/mol]."""
        return self.moment(1)

    @property
    def Mw(self) -> float:
        """Weight-average molar mass [g/mol]."""
        return self.moment(2) / self.moment(1)

    @property
    def Mz(self) -> float:
        """z-average molar mass [g/mol]."""
        return self.moment(3) / self.moment(2)

    def Mv(self, a: float = 0.7) -> float:
        """Viscosity-average molar mass for Mark-Houwink exponent ``a > 0`` [g/mol]."""
        if a <= 0.0:
            raise ValueError("Mark-Houwink exponent a must be positive.")
        return sum(w * m**a for w, m in zip(self.weight_fractions, self.molar_masses)) ** (1.0 / a)

    @property
    def dispersity(self) -> float:
        """Dispersity (polydispersity index) D = M_w / M_n."""
        return self.Mw / self.Mn

    def degree_of_polymerization(self, monomer_mass: float) -> tuple[float, float]:
        """(X_n, X_w): number- and weight-average degrees of polymerisation."""
        return self.Mn / monomer_mass, self.Mw / monomer_mass

    def cumulative_weight_fraction(self, molar_mass: float) -> float:
        """Weight fraction of chains with M <= ``molar_mass``."""
        return sum(w for w, m in zip(self.weight_fractions, self.molar_masses) if m <= molar_mass)

    def mixed_with(self, other: Distribution, weight_ratio: float = 1.0) -> Distribution:
        """Blend with ``other``; ``weight_ratio`` = mass of other / mass of self."""
        masses = list(self.molar_masses) + list(other.molar_masses)
        weights = [w for w in self.weight_fractions] + [w * weight_ratio for w in other.weight_fractions]
        return Distribution(masses, weight_fractions=weights)

    def summary(self) -> str:
        return (
            f"Mn = {self.Mn:,.0f} g/mol, Mw = {self.Mw:,.0f} g/mol, Mz = {self.Mz:,.0f} g/mol, "
            f"dispersity = {self.dispersity:.3f}"
        )


# ---------------------------------------------------------------------------- averages from lists
def number_average(molar_masses: Sequence[float], number_fractions: Sequence[float]) -> float:
    """M_n from molar masses and number fractions (or moles)."""
    return Distribution(molar_masses, number_fractions).Mn


def weight_average(molar_masses: Sequence[float], number_fractions: Sequence[float]) -> float:
    """M_w from molar masses and number fractions (or moles)."""
    return Distribution(molar_masses, number_fractions).Mw


def z_average(molar_masses: Sequence[float], number_fractions: Sequence[float]) -> float:
    """M_z from molar masses and number fractions (or moles)."""
    return Distribution(molar_masses, number_fractions).Mz


def dispersity(molar_masses: Sequence[float], number_fractions: Sequence[float]) -> float:
    """M_w / M_n from molar masses and number fractions (or moles)."""
    return Distribution(molar_masses, number_fractions).dispersity


# ---------------------------------------------------------------------------- model distributions
def flory(conversion: float, monomer_mass: float = 1.0, max_degree: int | None = None) -> Distribution:
    """Flory most-probable distribution for extent of reaction p: n_x = (1 - p) p^(x-1).

    Exactly, X_n = 1/(1-p), X_w = (1+p)/(1-p) and D = 1 + p. The discrete distribution is
    truncated at ``max_degree`` (default: enough terms to capture all but 1e-9 of the chains).
    """
    if not 0.0 <= conversion < 1.0:
        raise ValueError("conversion p must satisfy 0 <= p < 1.")
    if conversion == 0.0:
        return Distribution([monomer_mass], [1.0])
    if max_degree is None:
        max_degree = max(10, int(math.ceil(math.log(1e-9) / math.log(conversion))) + 1)
    masses = [x * monomer_mass for x in range(1, max_degree + 1)]
    numbers = [(1 - conversion) * conversion ** (x - 1) for x in range(1, max_degree + 1)]
    return Distribution(masses, numbers)


def flory_averages(conversion: float, monomer_mass: float = 1.0) -> tuple[float, float, float]:
    """Exact (M_n, M_w, D) of the Flory distribution.

    >>> tuple(round(x, 6) for x in flory_averages(0.98, 100.0))
    (5000.0, 9900.0, 1.98)
    """
    if not 0.0 <= conversion < 1.0:
        raise ValueError("conversion p must satisfy 0 <= p < 1.")
    xn = 1.0 / (1.0 - conversion)
    xw = (1.0 + conversion) / (1.0 - conversion)
    return xn * monomer_mass, xw * monomer_mass, 1.0 + conversion


def poisson(mean_degree: float, monomer_mass: float = 1.0, max_degree: int | None = None) -> Distribution:
    """Poisson distribution of a living polymerisation with ``mean_degree`` monomers per initiator.

    n_x = nu^(x-1) e^(-nu) / (x-1)!, X_n = nu + 1, D = 1 + nu/(nu+1)^2 (close to 1 for long chains).
    """
    if mean_degree <= 0:
        raise ValueError("mean_degree must be positive.")
    nu = mean_degree
    if max_degree is None:
        max_degree = int(nu + 1 + 10 * math.sqrt(nu)) + 10
    masses, numbers = [], []
    log_term = -nu  # log of nu^(x-1) e^-nu / (x-1)! for x = 1
    for x in range(1, max_degree + 1):
        masses.append(x * monomer_mass)
        numbers.append(math.exp(log_term))
        log_term += math.log(nu) - math.log(x)  # advance to x + 1
    return Distribution(masses, numbers)


def poisson_dispersity(mean_degree: float) -> float:
    """Exact dispersity 1 + nu / (nu + 1)^2 of the Poisson distribution.

    >>> round(poisson_dispersity(99.0), 4)
    1.0099
    """
    return 1.0 + mean_degree / (mean_degree + 1.0) ** 2


def schulz_zimm(Mn: float, k: float, n_points: int = 800, m_max_factor: float = 12.0) -> Distribution:
    """Schulz-Zimm (gamma) distribution with number average ``Mn`` and D = 1 + 1/k.

    w(M) = (k/Mn)^(k+1) M^k e^(-k M / Mn) / Gamma(k+1). Sampled on a geometric grid centered
    around Mn for narrow distributions (large k) and widened into both tails for small k.
    """
    if Mn <= 0 or k <= 0:
        raise ValueError("Mn and k must be positive.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    half_span = max(m_max_factor / math.sqrt(k), 35.0 / k)
    m_hi = Mn * (1.0 + half_span)
    if k > 4.0:
        m_lo = Mn * max(1e-5, 1.0 - m_max_factor / math.sqrt(k))
    else:
        m_lo = Mn * max(1e-180, 10.0 ** (-min(60.0, max(5.0, 10.0 / k))))
    ratio = (m_hi / m_lo) ** (1.0 / (n_points - 1))
    u_peak = (k + 1.0) / k
    masses, weights = [], []
    for i in range(n_points):
        m = m_lo * ratio**i
        u = m / Mn
        # w(M) dM = w(M) M d(ln M) proportional to u^(k + 1) exp(-k u), shifted by u_peak to prevent overflow
        log_w = (k + 1.0) * math.log(u / u_peak) - k * (u - u_peak)
        masses.append(m)
        weights.append(math.exp(log_w) if log_w > -745.0 else 0.0)
    return Distribution(masses, weight_fractions=weights)


def log_normal(Mw: float, dispersity: float, n_points: int = 400) -> Distribution:
    """Log-normal distribution with the given weight average and dispersity (sigma^2 = ln D)."""
    if dispersity < 1.0 or Mw <= 0:
        raise ValueError("Need Mw > 0 and dispersity >= 1.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")
    if dispersity == 1.0:
        return Distribution([Mw], [1.0])
    sigma2 = math.log(dispersity)
    mu = math.log(Mw) - 0.5 * sigma2  # weight distribution: ln M ~ N(mu, sigma^2), Mw = exp(mu + sigma^2/2)
    sigma = math.sqrt(sigma2)
    lo, hi = mu - sigma2 - 6.0 * sigma, mu + 2.0 * sigma2 + 6.0 * sigma
    step = (hi - lo) / (n_points - 1)
    masses = [math.exp(lo + i * step) for i in range(n_points)]
    weights = [math.exp(-((lo + i * step - mu) ** 2) / (2 * sigma2)) for i in range(n_points)]
    return Distribution(masses, weight_fractions=weights)


def from_gpc_trace(molar_masses: Sequence[float], signal: Sequence[float]) -> Distribution:
    """Distribution from a concentration-detector GPC trace already converted to M (signal ~ weight)."""
    return Distribution(molar_masses, weight_fractions=signal)
