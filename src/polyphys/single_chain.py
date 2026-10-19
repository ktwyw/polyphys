"""Force-extension of single chains: Gaussian, freely jointed (Langevin) and worm-like (Marko-Siggia).

=====================  ===================================================================
Gaussian spring        f = 3 k T x / (N b^2)                       valid for x << R_max
Freely jointed chain   x / R_max = L(f b / k T),  L(y) = coth y - 1/y   (Langevin function)
Worm-like chain        f l_p / k T = 1/(4 (1 - x/L)^2) - 1/4 + x/L   (Marko & Siggia 1995)
=====================  ===================================================================

Here x is the end-to-end extension along the force, R_max = N b the contour length, b the Kuhn
length and l_p the persistence length. Lengths in nm, forces in N (1 pN = 1e-12 N), T in K.

Examples
--------
>>> round(langevin(2.0), 4)
0.5373
>>> round(fjc_extension(force=5e-12, N=100, b=1.0, temperature=300.0), 2)   # 5 pN on a 100 nm chain
36.8
>>> round(wlc_force(extension=0.5, contour_length=1.0, persistence_length=50.0, temperature=300.0) * 1e12, 4)
0.1035
"""

from __future__ import annotations

import math

from ._solvers import bisect
from .constants import K_B


def langevin(y: float) -> float:
    """Langevin function L(y) = coth(y) - 1/y."""
    if abs(y) < 1e-4:
        return y / 3.0 - y**3 / 45.0  # series expansion avoids cancellation near zero
    return 1.0 / math.tanh(y) - 1.0 / y


def inverse_langevin(x: float) -> float:
    """Inverse Langevin function, solved numerically (|x| < 1).

    >>> round(inverse_langevin(langevin(2.0)), 6)
    2.0
    """
    if not -1.0 < x < 1.0:
        raise ValueError("The inverse Langevin function needs |x| < 1.")
    if x == 0.0:
        return 0.0
    sign = 1.0 if x > 0 else -1.0
    ax = abs(x)
    hi = 10.0
    while langevin(hi) < ax:
        hi *= 2.0
    return sign * bisect(lambda y: langevin(y) - ax, 1e-12, hi)


def inverse_langevin_cohen(x: float) -> float:
    """Cohen's Pade approximation of the inverse Langevin: x (3 - x^2) / (1 - x^2)."""
    if not -1.0 < x < 1.0:
        raise ValueError("Needs |x| < 1.")
    return x * (3.0 - x**2) / (1.0 - x**2)


# ---------------------------------------------------------------------------- Gaussian chain
def gaussian_extension(force: float, N: float, b: float, temperature: float) -> float:
    """x = N b^2 f / (3 k T) [nm]."""
    return N * (b * 1e-9) ** 2 * force / (3.0 * K_B * temperature) * 1e9


def gaussian_force(extension: float, N: float, b: float, temperature: float) -> float:
    """f = 3 k T x / (N b^2) [N]."""
    return 3.0 * K_B * temperature * extension * 1e-9 / (N * (b * 1e-9) ** 2)


# ---------------------------------------------------------------------------- freely jointed chain
def fjc_extension(force: float, N: float, b: float, temperature: float) -> float:
    """Mean extension of a freely jointed chain under force f: x = N b L(f b / k T) [nm]."""
    y = force * b * 1e-9 / (K_B * temperature)
    return N * b * langevin(y)


def fjc_force(extension: float, N: float, b: float, temperature: float) -> float:
    """Force to hold a freely jointed chain at extension x [N]; diverges as x -> N b."""
    frac = extension / (N * b)
    if not 0.0 <= frac < 1.0:
        raise ValueError("extension must be between 0 and the contour length N b.")
    return inverse_langevin(frac) * K_B * temperature / (b * 1e-9)


def fjc_free_energy(extension: float, N: float, b: float, temperature: float) -> float:
    """Free energy of stretching an FJC to x, integral of f dx [J] (numerical)."""
    frac = extension / (N * b)
    if frac <= 0.0:
        return 0.0
    n = 400
    h = extension / n
    s = 0.0
    for i in range(n):  # trapezoid on the force curve (f(0) = 0)
        x1, x2 = i * h, (i + 1) * h
        s += 0.5 * (fjc_force(x1, N, b, temperature) + fjc_force(x2, N, b, temperature)) * h * 1e-9
    return s


# ---------------------------------------------------------------------------- worm-like chain
def wlc_force(extension: float, contour_length: float, persistence_length: float, temperature: float) -> float:
    """Marko-Siggia interpolation formula for the force on a worm-like chain [N].

    f = (k T / l_p) [1/(4 (1 - x/L)^2) - 1/4 + x/L]. Accurate to ~10 % for dsDNA.
    """
    frac = extension / contour_length
    if not 0.0 <= frac < 1.0:
        raise ValueError("extension must be between 0 and the contour length.")
    kt_over_lp = K_B * temperature / (persistence_length * 1e-9)
    return kt_over_lp * (0.25 / (1.0 - frac) ** 2 - 0.25 + frac)


def wlc_extension(force: float, contour_length: float, persistence_length: float, temperature: float) -> float:
    """Extension of a worm-like chain under force f [nm] (inverts :func:`wlc_force`)."""
    if force <= 0.0:
        return 0.0
    big_l = contour_length
    return bisect(lambda x: wlc_force(x, big_l, persistence_length, temperature) - force, 0.0, big_l * (1 - 1e-12))


def wlc_low_force_extension(
    force: float, contour_length: float, persistence_length: float, temperature: float
) -> float:
    """Linear (entropic spring) limit of the WLC: x = 2 l_p L f / (3 k T) [nm]."""
    return 2.0 * persistence_length * 1e-9 * contour_length * force / (3.0 * K_B * temperature)


def wlc_high_force_extension(
    force: float, contour_length: float, persistence_length: float, temperature: float
) -> float:
    """Strong-stretching limit: x / L = 1 - sqrt(k T / (4 f l_p)) [nm]."""
    return contour_length * (1.0 - math.sqrt(K_B * temperature / (4.0 * force * persistence_length * 1e-9)))


def force_extension_curve(
    model: str, N_or_L: float, b_or_lp: float, temperature: float, n_points: int = 50
) -> list[tuple[float, float]]:
    """Table of (extension/contour length, force [pN]) for 'gaussian', 'fjc' or 'wlc'.

    For the FJC pass (N, b); for the WLC pass (L, l_p); for Gaussian (N, b).
    """
    rows = []
    for i in range(1, n_points):
        frac = i / n_points
        if model == "fjc":
            f = fjc_force(frac * N_or_L * b_or_lp, N_or_L, b_or_lp, temperature)
        elif model == "wlc":
            f = wlc_force(frac * N_or_L, N_or_L, b_or_lp, temperature)
        elif model == "gaussian":
            f = gaussian_force(frac * N_or_L * b_or_lp, N_or_L, b_or_lp, temperature)
        else:
            raise ValueError("model must be 'gaussian', 'fjc' or 'wlc'.")
        rows.append((frac, f * 1e12))
    return rows


def thermal_force_scale(length: float, temperature: float) -> float:
    """k T / length [N]: the force that perturbs a chain on the scale ``length`` [nm].

    >>> round(thermal_force_scale(1.0, 300.0) * 1e12, 2)   # k T / nm in pN
    4.14
    """
    return K_B * temperature / (length * 1e-9)
