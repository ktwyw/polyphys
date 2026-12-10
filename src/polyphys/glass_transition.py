"""The glass transition: WLF and VFT equations, free volume, fragility and T_g of blends, copolymers and oligomers.

    WLF            log10 a_T = -C_1 (T - T_ref) / (C_2 + T - T_ref)      (universal C_1 = 17.44, C_2 = 51.6 at T_ref = T_g)
    VFT            eta = eta_inf exp[B / (T - T_0)]                     (Vogel temperature T_0 = T_g - C_2)
    Free volume    f = f_g + alpha_f (T - T_g);  Doolittle ln eta = ln A + B/f ;  f_g = 1/(2.303 C_1), alpha_f = f_g / C_2
    Fragility      m = d log10 eta / d(T_g/T) at T = T_g = C_1 T_g / C_2
    Fox            1 / T_g = w_1 / T_g1 + w_2 / T_g2                      (blends, random copolymers, plasticisers)
    Gordon-Taylor  T_g = (w_1 T_g1 + k w_2 T_g2) / (w_1 + k w_2)
    Flory-Fox      T_g = T_g,inf - K / M_n                               (chain-end free volume)

Units: temperatures in K, viscosities in Pa s.

Examples
--------
>>> round(fox_equation([0.5, 0.5], [373.0, 378.0]), 2)
375.48
>>> round(flory_fox_tg(1.0e4, 373.0, 1.0e5), 1)
363.0
>>> round(fragility(373.15), 1)   # PS with the universal WLF constants (fragile)
126.1
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from ._solvers import linear_fit

WLF_C1 = 17.44
WLF_C2 = 51.6
"""Universal WLF constants (T_ref = T_g)."""


def wlf_log_shift(temperature: float, reference: float, C1: float = WLF_C1, C2: float = WLF_C2) -> float:
    """log10 a_T from the WLF equation."""
    dt = temperature - reference
    if C2 + dt <= 0:
        raise ValueError("Temperature is at or below the WLF divergence T_ref - C2.")
    return -C1 * dt / (C2 + dt)


def wlf_viscosity(temperature: float, Tg: float, eta_g: float = 1e12, C1: float = WLF_C1, C2: float = WLF_C2) -> float:
    """Viscosity from the WLF equation with eta(T_g) = eta_g (1e12 Pa s by convention).

    >>> round(math.log10(wlf_viscosity(423.15, 373.15)), 2)   # PS 50 K above Tg
    3.42
    """
    return eta_g * 10 ** wlf_log_shift(temperature, Tg, C1, C2)


def wlf_reference_shift(C1_ref: float, C2_ref: float, T_ref: float, T_new: float) -> tuple[float, float]:
    """Convert WLF constants from one reference temperature to another: C_2' = C_2 + T_new - T_ref, C_1' = C_1 C_2 / C_2'."""
    c2 = C2_ref + T_new - T_ref
    if c2 <= 0.0:
        raise ValueError("New reference temperature T_new must exceed the Vogel temperature T_ref - C2_ref.")
    return C1_ref * C2_ref / c2, c2


def vft_viscosity(temperature: float, eta_inf: float, B: float, T0: float) -> float:
    """Vogel-Fulcher-Tammann eta = eta_inf exp[B / (T - T_0)] [Pa s]."""
    if temperature <= T0:
        raise ValueError("Temperature must exceed the Vogel temperature.")
    return eta_inf * math.exp(B / (temperature - T0))


def wlf_to_vft(Tg: float, C1: float = WLF_C1, C2: float = WLF_C2) -> tuple[float, float]:
    """(B, T_0) of the equivalent VFT equation: T_0 = T_g - C_2, B = 2.303 C_1 C_2.

    >>> B, T0 = wlf_to_vft(373.15)
    >>> round(B, 1), round(T0, 2)
    (2072.1, 321.55)
    """
    return math.log(10.0) * C1 * C2, Tg - C2


def vft_to_wlf(B: float, T0: float, T_ref: float) -> tuple[float, float]:
    """(C_1, C_2) at reference T_ref from VFT parameters."""
    c2 = T_ref - T0
    if c2 <= 0.0:
        raise ValueError("Reference temperature T_ref must exceed the Vogel temperature T0.")
    return B / (math.log(10.0) * c2), c2


def fit_vft(temperatures: Sequence[float], viscosities: Sequence[float], T0: float) -> tuple[float, float]:
    """Fit ln eta = ln eta_inf + B / (T - T_0) for a given Vogel temperature; returns (eta_inf, B)."""
    x = [1.0 / (t - T0) for t in temperatures]
    y = [math.log(v) for v in viscosities]
    slope, intercept, _ = linear_fit(x, y)
    return math.exp(intercept), slope


def fit_wlf(temperatures: Sequence[float], log_shifts: Sequence[float], T_ref: float) -> tuple[float, float]:
    """Fit the WLF constants from log10 a_T data using the linearised form -(T - T_ref)/log a_T = C_2/C_1 + (T - T_ref)/C_1."""
    x, y = [], []
    for t, la in zip(temperatures, log_shifts):
        if t == T_ref or la == 0.0:
            continue
        x.append(t - T_ref)
        y.append(-(t - T_ref) / la)
    slope, intercept, _ = linear_fit(x, y)
    c1 = 1.0 / slope
    return c1, intercept * c1


# ---------------------------------------------------------------------------- free volume and fragility
def free_volume_fraction_at_tg(C1: float = WLF_C1) -> float:
    """f_g = 1 / (2.303 C_1) ~ 0.025 (the 'universal' free volume at T_g).

    >>> round(free_volume_fraction_at_tg(), 4)
    0.0249
    """
    return 1.0 / (math.log(10.0) * C1)


def free_volume_expansion(C1: float = WLF_C1, C2: float = WLF_C2) -> float:
    """alpha_f = f_g / C_2 [1/K] ~ 4.8e-4."""
    return free_volume_fraction_at_tg(C1) / C2


def free_volume_fraction(temperature: float, Tg: float, C1: float = WLF_C1, C2: float = WLF_C2) -> float:
    """f(T) = f_g + alpha_f (T - T_g)."""
    return free_volume_fraction_at_tg(C1) + free_volume_expansion(C1, C2) * (temperature - Tg)


def doolittle_viscosity(free_volume: float, A: float = 1.0, B: float = 1.0) -> float:
    """Doolittle equation eta = A exp(B / f) for positive free-volume fraction f > 0."""
    if free_volume <= 0.0:
        raise ValueError("free_volume fraction must be positive (above the Kauzmann/Vogel zero-free-volume limit).")
    return A * math.exp(B / free_volume)


def fragility(Tg: float, C1: float = WLF_C1, C2: float = WLF_C2) -> float:
    """Steepness index m = d log10 eta / d(T_g/T) at T_g = C_1 T_g / C_2 (WLF constants referenced to T_g).

    Strong glasses have m ~ 20 (silica), fragile polymers m ~ 100-150.
    """
    return C1 * Tg / C2


def fragility_from_vft(Tg: float, B: float, T0: float) -> float:
    """m = B T_g / (2.303 (T_g - T_0)^2)."""
    return B * Tg / (math.log(10.0) * (Tg - T0) ** 2)


# ---------------------------------------------------------------------------- composition dependence
def fox_equation(weight_fractions: Sequence[float], tgs: Sequence[float]) -> float:
    """Fox equation 1/T_g = sum w_i / T_g,i for miscible blends, random copolymers or plasticised polymers."""
    if abs(sum(weight_fractions) - 1.0) > 1e-6:
        raise ValueError("weight fractions must sum to 1.")
    return 1.0 / sum(w / tg for w, tg in zip(weight_fractions, tgs))


def gordon_taylor(w1: float, Tg1: float, Tg2: float, k: float) -> float:
    """Gordon-Taylor T_g = (w_1 T_g1 + k w_2 T_g2) / (w_1 + k w_2)."""
    w2 = 1.0 - w1
    return (w1 * Tg1 + k * w2 * Tg2) / (w1 + k * w2)


def plasticizer_fraction_for_tg(target_tg: float, Tg_polymer: float, Tg_plasticizer: float) -> float:
    """Weight fraction of plasticiser needed to reach ``target_tg`` by the Fox equation.

    >>> round(plasticizer_fraction_for_tg(323.0, 353.0, 190.0), 3)
    0.108
    """
    if not Tg_plasticizer < target_tg < Tg_polymer:
        raise ValueError("target must lie between the plasticiser and polymer Tg.")
    return (1.0 / target_tg - 1.0 / Tg_polymer) / (1.0 / Tg_plasticizer - 1.0 / Tg_polymer)


def flory_fox_tg(Mn: float, Tg_inf: float, K: float) -> float:
    """T_g = T_g,inf - K / M_n (K ~ 1e5 K g/mol for polystyrene)."""
    return Tg_inf - K / Mn


def fit_flory_fox(Mns: Sequence[float], tgs: Sequence[float]) -> tuple[float, float]:
    """Fit T_g vs 1/M_n; returns (T_g,inf, K)."""
    slope, intercept, _ = linear_fit([1.0 / m for m in Mns], list(tgs))
    return intercept, -slope


def tg_cooling_rate(Tg_ref: float, rate: float, rate_ref: float, activation_energy: float) -> float:
    """Kinetic T_g shift with cooling rate: 1/T_g = 1/T_g,ref - (R / E_a) ln(rate / rate_ref).

    Per decade of rate, dT_g ~ 2.303 R T_g^2 / E_a: about 3 K for E_a ~ 900 kJ/mol (typical near T_g), 7 K for 400 kJ/mol.
    """
    from .constants import R_GAS

    return 1.0 / (1.0 / Tg_ref - R_GAS / activation_energy * math.log(rate / rate_ref))


def thermal_expansion_tg(volumes: Sequence[float], temperatures: Sequence[float], split_index: int) -> float:
    """T_g from the intersection of two straight lines fitted to dilatometric V(T) data below and above index ``split_index``."""
    s1, i1, _ = linear_fit(list(temperatures[:split_index]), list(volumes[:split_index]))
    s2, i2, _ = linear_fit(list(temperatures[split_index:]), list(volumes[split_index:]))
    if abs(s1 - s2) < 1e-30:
        raise ValueError("Glassy and rubbery thermal-expansion slopes are identical; T_g intersection is undefined.")
    return (i2 - i1) / (s1 - s2)
