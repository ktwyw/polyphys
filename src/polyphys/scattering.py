"""Scattering from polymers: form factors, Guinier and Kratky regimes, semidilute and blend structure factors.

    scattering vector   q = (4 pi n / lambda) sin(theta / 2)
    Guinier             P(q) ~ exp(-q^2 R_g^2 / 3)                     q R_g < 1
    Debye (ideal coil)  P(x) = 2 (e^-x - 1 + x) / x^2,   x = q^2 R_g^2
    fractal regime      P(q) ~ (q R_g)^(-1/nu)                        1/R_g < q < 1/b   (-2 ideal, -1.7 swollen)
    Kratky plot         q^2 P(q) plateaus for a Gaussian coil
    rod                 P(q) -> pi / (q L)                              q L >> 1
    sphere              P(q) = [3 (sin x - x cos x) / x^3]^2,  x = q R
    Ornstein-Zernike    S(q) = S(0) / (1 + q^2 xi^2)                   semidilute solutions
    RPA blend           S^-1(q) = 1/(phi_A N_A P_A) + 1/(phi_B N_B P_B) - 2 chi

Units: q in 1/nm, lengths in nm.

Examples
--------
>>> round(debye(0.5), 4)
0.8522
>>> round(guinier(0.05, 10.0), 4)
0.92
>>> round(sphere_form_factor(0.1, 10.0), 4)
0.8163
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ._solvers import integrate, linear_fit


def scattering_vector(angle_deg: float, wavelength: float, refractive_index: float = 1.0) -> float:
    """q = (4 pi n / lambda) sin(theta/2) [1/nm], wavelength in nm."""
    return 4.0 * math.pi * refractive_index / wavelength * math.sin(math.radians(angle_deg) / 2.0)


def bragg_spacing(q: float) -> float:
    """d = 2 pi / q [nm]."""
    return 2.0 * math.pi / q


def guinier(q: float, radius_of_gyration: float) -> float:
    """Guinier approximation exp(-q^2 R_g^2 / 3)."""
    return math.exp(-(q**2) * radius_of_gyration**2 / 3.0)


def fit_guinier(qs: Sequence[float], intensities: Sequence[float]) -> tuple[float, float]:
    """Fit ln I = ln I_0 - q^2 R_g^2 / 3; returns (I_0, R_g). Use only points with q R_g < ~1.3."""
    slope, intercept, _ = linear_fit([q**2 for q in qs], [math.log(i) for i in intensities])
    if slope >= 0:
        raise ValueError("Guinier slope must be negative.")
    return math.exp(intercept), math.sqrt(-3.0 * slope)


def debye(x: float) -> float:
    """Debye form factor of a Gaussian chain, x = q^2 R_g^2 >= 0."""
    if x < 0.0:
        raise ValueError("x = q^2 R_g^2 must be non-negative.")
    if x < 1e-3:  # series: the closed form loses its digits to cancellation as x -> 0
        return 1.0 - x / 3.0 + x**2 / 12.0 - x**3 / 60.0
    return 2.0 * (math.exp(-x) - 1.0 + x) / x**2


def debye_form_factor(q: float, radius_of_gyration: float) -> float:
    return debye(q**2 * radius_of_gyration**2)


def fractal_form_factor(q: float, radius_of_gyration: float, nu: float = 0.5) -> float:
    """Power-law form factor (|q| R_g)^(-1/nu) for |q| R_g > 1 (1 otherwise): slope -2 ideal, -1.70 swollen, -1 rod."""
    x = abs(q) * radius_of_gyration
    return 1.0 if x <= 1.0 else x ** (-1.0 / nu)


def kratky(q: float, radius_of_gyration: float) -> float:
    """Kratky function (q R_g)^2 P(q) for a Gaussian coil; plateaus at 2 for large |q|."""
    x = abs(q) * radius_of_gyration
    return x**2 * debye(x**2)


def sphere_form_factor(q: float, radius: float) -> float:
    """P(q) = [3 (sin x - x cos x) / x^3]^2 with x = |q| R (homogeneous sphere)."""
    if radius < 0.0:
        raise ValueError("radius must be non-negative.")
    x = abs(q) * radius
    if x < 0.02:
        return 1.0 - x**2 / 5.0 + 2.0 * x**4 / 175.0 - x**6 / 2625.0
    return (3.0 * (math.sin(x) - x * math.cos(x)) / x**3) ** 2


def _sine_integral(x: float) -> float:
    """Si(x) = integral_0^x (sin t / t) dt, exact to machine precision across all x >= 0."""
    if x <= 200.0:
        n = max(400, 2 * int(10.0 * x))
        return integrate(lambda t: math.sin(t) / t if t > 0.0 else 1.0, 0.0, x, n=n)
    inv2 = 1.0 / (x * x)
    f = (1.0 - 2.0 * inv2 * (1.0 - 12.0 * inv2 * (1.0 - 30.0 * inv2))) / x
    g = inv2 * (1.0 - 6.0 * inv2 * (1.0 - 20.0 * inv2 * (1.0 - 42.0 * inv2)))
    return 0.5 * math.pi - f * math.cos(x) - g * math.sin(x)


def rod_form_factor(q: float, length: float) -> float:
    """Form factor of a thin rod, P = 2 Si(x)/x - [2 sin(x/2)/x]^2, x = |q| L."""
    if length < 0.0:
        raise ValueError("length must be non-negative.")
    x = abs(q) * length
    if x < 0.05:
        return 1.0 - x**2 / 36.0 + x**4 / 1800.0 - x**6 / 141120.0
    si = _sine_integral(x)
    return 2.0 * si / x - (2.0 * math.sin(x / 2.0) / x) ** 2


def rod_radius_of_gyration(length: float) -> float:
    """R_g = L / sqrt(12) for a thin rod."""
    return length / math.sqrt(12.0)


def sphere_radius_of_gyration(radius: float) -> float:
    """R_g = R sqrt(3/5) for a homogeneous sphere."""
    return radius * math.sqrt(0.6)


def ornstein_zernike(q: float, correlation_length: float, s0: float = 1.0) -> float:
    """S(q) = S(0) / (1 + q^2 xi^2) for a semidilute solution."""
    return s0 / (1.0 + q**2 * correlation_length**2)


def fit_ornstein_zernike(qs: Sequence[float], intensities: Sequence[float]) -> tuple[float, float]:
    """Fit 1/I = 1/I_0 + (xi^2 / I_0) q^2; returns (I_0, xi)."""
    slope, intercept, _ = linear_fit([q**2 for q in qs], [1.0 / i for i in intensities])
    if intercept <= 0.0 or slope < 0.0:
        raise ValueError("Ornstein-Zernike fit requires positive intercept 1/I_0 > 0 and non-negative slope.")
    return 1.0 / intercept, math.sqrt(slope / intercept)


def rpa_blend_structure_factor(
    q: float, phi: float, N_A: float, N_B: float, chi: float, rg_A: float, rg_B: float
) -> float:
    """S(q) of a binary blend by the random-phase approximation (per site); infinite on the spinodal."""
    inv = (
        1.0 / (phi * N_A * debye_form_factor(q, rg_A))
        + 1.0 / ((1.0 - phi) * N_B * debye_form_factor(q, rg_B))
        - 2.0 * chi
    )
    return math.inf if inv <= 0 else 1.0 / inv


def zimm_inverse_form_factor(q: float, radius_of_gyration: float) -> float:
    """1 / P(q) ~ 1 + q^2 R_g^2 / 3, the Zimm approximation used in light scattering."""
    return 1.0 + q**2 * radius_of_gyration**2 / 3.0


def porod(q: float, surface_to_volume: float) -> float:
    """Porod law I(q) ~ 2 pi (S/V) / q^4 for sharp interfaces (scaled)."""
    return 2.0 * math.pi * surface_to_volume / q**4


def contrast_neutron(b_h: float, b_d: float) -> float:
    """Relative contrast between a hydrogenated and a deuterated repeat unit, (b_d - b_h)^2 (scattering lengths in fm)."""
    return (b_d - b_h) ** 2


def lamellar_peaks(period: float, n: int = 3) -> list[float]:
    """Positions q_k = 2 pi k / d of the first n Bragg peaks of a lamellar stack."""
    return [2.0 * math.pi * k / period for k in range(1, n + 1)]
