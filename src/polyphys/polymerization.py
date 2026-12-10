"""Polymerisation statistics: step growth, chain growth, living and copolymerisation.

Step-growth (Carothers)
    X_n = 1 / (1 - p)                              stoichiometric A-B or A-A + B-B
    X_n = (1 + r) / (1 + r - 2 r p)                 stoichiometric imbalance r <= 1
    Flory-Stockmayer gel point  p_c = 1 / sqrt(r (f - 1))   for A-A + B_f (branching units)

Free-radical chain growth
    R_p = k_p [M] (f k_d [I] / k_t)^(1/2)
    kinetic chain length  nu = k_p [M] / (2 (f k_d k_t [I])^(1/2))
    Mayo equation         1/X_n = 1/X_n0 + C_M + C_S [S]/[M] + C_I [I]/[M]

Living polymerisation
    X_n = ([M]_0 / [I]_0) * conversion,  Poisson distribution, D ~ 1 + 1/X_n

Copolymerisation (Mayo-Lewis)
    F_1 = (r_1 f_1^2 + f_1 f_2) / (r_1 f_1^2 + 2 f_1 f_2 + r_2 f_2^2)

Examples
--------
>>> round(carothers(0.99), 1)
100.0
>>> round(carothers(0.99, r=0.98), 1)
50.0
>>> round(gel_point(f=3), 4)
0.7071
"""

from __future__ import annotations

import math

from ._solvers import bisect


# ---------------------------------------------------------------------------- step growth
def carothers(conversion: float, r: float = 1.0) -> float:
    """Number-average degree of polymerisation X_n for step growth with stoichiometric ratio r <= 1."""
    if not 0.0 <= conversion <= 1.0:
        raise ValueError("conversion must be between 0 and 1.")
    if not 0.0 < r <= 1.0:
        raise ValueError("stoichiometric ratio r must be in (0, 1].")
    denom = 1.0 + r - 2.0 * r * conversion
    if denom <= 0.0:
        return math.inf
    return (1.0 + r) / denom


def conversion_for_degree(target_xn: float, r: float = 1.0) -> float:
    """Extent of reaction p needed to reach X_n (inverse of :func:`carothers`)."""
    if target_xn < 1.0:
        raise ValueError("target_xn must be >= 1.")
    p = (1.0 + r - (1.0 + r) / target_xn) / (2.0 * r)
    if p > 1.0:
        raise ValueError(f"X_n = {target_xn} is unreachable with r = {r} (limit {carothers(1.0, r):.1f}).")
    return p


def step_growth_limit(r: float) -> float:
    """Maximum X_n at full conversion for stoichiometric imbalance r: (1 + r) / (1 - r)."""
    return carothers(1.0, r)


def monofunctional_ratio(moles_aa: float, moles_bb: float, moles_monofunctional: float = 0.0) -> float:
    """Effective stoichiometric ratio r = N_A / (N_B + 2 N_B') with a monofunctional B' chain stopper."""
    if moles_aa <= 0.0 or moles_bb < 0.0 or moles_monofunctional < 0.0:
        raise ValueError("moles_aa must be positive and moles_bb, moles_monofunctional non-negative.")
    n_a = 2.0 * moles_aa
    n_b = 2.0 * moles_bb
    if n_a > n_b + moles_monofunctional + 1e-15 * max(1.0, n_a):
        raise ValueError(
            "monofunctional_ratio requires A groups not to exceed total B + B' groups "
            "(2 * moles_aa <= 2 * moles_bb + moles_monofunctional) so B' caps the excess group."
        )
    return n_a / (n_b + 2.0 * moles_monofunctional)


def gel_point(f: float, r: float = 1.0, rho: float = 1.0) -> float:
    """Flory-Stockmayer critical conversion for gelation.

    ``f`` is the functionality of the branching units, ``r`` the stoichiometric ratio (minority /
    majority functional groups, ``0 < r <= 1``) and ``rho`` the fraction of functional groups of
    the branching type carried by branching units (``0 <= rho <= 1``):
    p_c = 1 / sqrt(r (1 + rho (f - 2))).
    Values ``p_c > 1`` mean that the system cannot gel even at complete conversion.
    For an A_f homopolymerisation, p_c = 1 / (f - 1) is obtained from :func:`gel_point_af`.
    """
    if f < 3:
        raise ValueError("Gelation needs branching units with f >= 3.")
    if not 0.0 < r <= 1.0:
        raise ValueError("stoichiometric ratio r must be in (0, 1].")
    if not 0.0 <= rho <= 1.0:
        raise ValueError("branch fraction rho must be in [0, 1].")
    return 1.0 / math.sqrt(r * (1.0 + rho * (f - 2.0)))


def gel_point_af(f: float) -> float:
    """Critical conversion for the self-condensation of A_f monomers: p_c = 1 / (f - 1).

    >>> gel_point_af(3)
    0.5
    """
    if f < 3:
        raise ValueError("Gelation needs f >= 3.")
    return 1.0 / (f - 1.0)


def flory_number_fraction(x: int, conversion: float) -> float:
    """Number fraction of x-mers in the most probable distribution, (1 - p) p^(x - 1)."""
    return (1.0 - conversion) * conversion ** (x - 1)


def flory_weight_fraction(x: int, conversion: float) -> float:
    """Weight fraction of x-mers, x (1 - p)^2 p^(x - 1)."""
    return x * (1.0 - conversion) ** 2 * conversion ** (x - 1)


def step_growth_time(k: float, initial_concentration: float, conversion: float, catalysed: bool = True) -> float:
    """Time to reach ``conversion`` in a step-growth polymerisation.

    External catalysis (second order): 1/(1-p) = 1 + k [M]_0 t.
    Self-catalysed (third order):      1/(1-p)^2 = 1 + 2 k [M]_0^2 t.
    """
    if catalysed:
        return (1.0 / (1.0 - conversion) - 1.0) / (k * initial_concentration)
    return (1.0 / (1.0 - conversion) ** 2 - 1.0) / (2.0 * k * initial_concentration**2)


# ---------------------------------------------------------------------------- free-radical chain growth
def radical_rate(kp: float, kt: float, kd: float, monomer: float, initiator: float, efficiency: float = 0.5) -> float:
    """Steady-state rate of polymerisation R_p = k_p [M] sqrt(f k_d [I] / k_t) [mol/(L s)]."""
    return kp * monomer * math.sqrt(efficiency * kd * initiator / kt)


def kinetic_chain_length(
    kp: float, kt: float, kd: float, monomer: float, initiator: float, efficiency: float = 0.5
) -> float:
    """Kinetic chain length nu = k_p [M] / (2 sqrt(f k_d k_t [I]))."""
    return kp * monomer / (2.0 * math.sqrt(efficiency * kd * kt * initiator))


def degree_from_kinetic_chain_length(nu: float, termination: str = "disproportionation") -> float:
    """X_n = nu (disproportionation) or 2 nu (combination)."""
    if termination == "combination":
        return 2.0 * nu
    if termination == "disproportionation":
        return nu
    raise ValueError("termination must be 'combination' or 'disproportionation'.")


def mayo(
    xn0: float,
    c_m: float = 0.0,
    c_s: float = 0.0,
    solvent_ratio: float = 0.0,
    c_i: float = 0.0,
    initiator_ratio: float = 0.0,
) -> float:
    """Mayo equation: X_n with chain transfer to monomer, solvent/agent and initiator.

    1/X_n = 1/X_n0 + C_M + C_S [S]/[M] + C_I [I]/[M].
    """
    return 1.0 / (1.0 / xn0 + c_m + c_s * solvent_ratio + c_i * initiator_ratio)


def half_life(kd: float) -> float:
    """Initiator half-life t_1/2 = ln 2 / k_d [s]."""
    return math.log(2.0) / kd


def arrhenius(k0: float, activation_energy: float, temperature: float) -> float:
    """k = k_0 exp(-E_a / R T) with E_a in J/mol and T in K."""
    from .constants import R_GAS

    return k0 * math.exp(-activation_energy / (R_GAS * temperature))


# ---------------------------------------------------------------------------- living polymerisation
def living_degree(monomer: float, initiator: float, conversion: float = 1.0) -> float:
    """X_n = ([M]_0 / [I]_0) p for a living polymerisation (propagated monomers per initiator)."""
    return monomer / initiator * conversion


def living_dispersity(xn: float) -> float:
    """Poisson dispersity 1 + (X_n - 1) / X_n^2 ~ 1 + 1/X_n for X_n >= 1."""
    if xn < 1.0:
        raise ValueError("living_dispersity requires degree of polymerisation xn >= 1.")
    return 1.0 + (xn - 1.0) / xn**2


# ---------------------------------------------------------------------------- copolymerisation
def mayo_lewis(f1: float, r1: float, r2: float) -> float:
    """Instantaneous copolymer composition F_1 from feed fraction f_1 and reactivity ratios."""
    if not 0.0 <= f1 <= 1.0:
        raise ValueError("f1 must be between 0 and 1.")
    if r1 < 0.0 or r2 < 0.0:
        raise ValueError("reactivity ratios must be non-negative.")
    if f1 == 0.0:
        return 0.0
    if f1 == 1.0:
        return 1.0
    f2 = 1.0 - f1
    return (r1 * f1**2 + f1 * f2) / (r1 * f1**2 + 2.0 * f1 * f2 + r2 * f2**2)


def azeotrope(r1: float, r2: float) -> float | None:
    """Azeotropic feed composition f_1 = (1 - r_2) / (2 - r_1 - r_2), if it exists in (0, 1)."""
    denom = 2.0 - r1 - r2
    if denom == 0.0:
        return None
    f1 = (1.0 - r2) / denom
    return f1 if 0.0 < f1 < 1.0 else None


def copolymer_type(r1: float, r2: float) -> str:
    """Classify by the product r_1 r_2: alternating (0), random/ideal (1), blocky (> 1)."""
    product = r1 * r2
    if product < 0.1:
        return "alternating"
    if product < 0.9:
        return "random with alternating tendency"
    if product <= 1.1:
        return "ideal (random)"
    return "blocky"


def mean_sequence_lengths(f1: float, r1: float, r2: float) -> tuple[float, float]:
    """Number-average lengths of M1 and M2 sequences: 1 + r_1 f_1/f_2 and 1 + r_2 f_2/f_1."""
    if not 0.0 <= f1 <= 1.0:
        raise ValueError("f1 must be between 0 and 1.")
    if f1 == 0.0:
        return 1.0, (math.inf if r2 > 0.0 else 1.0)
    if f1 == 1.0:
        return (math.inf if r1 > 0.0 else 1.0), 1.0
    f2 = 1.0 - f1
    return 1.0 + r1 * f1 / f2, 1.0 + r2 * f2 / f1


def composition_drift(
    f1_0: float, r1: float, r2: float, conversion: float, steps: int = 2000
) -> list[tuple[float, float, float]]:
    """Integrate the Skeist equation: feed f_1 and instantaneous F_1 vs. overall conversion.

    Returns a list of (conversion, f1, F1). Uses explicit Euler steps in the total monomer
    amount: d f_1 / d(ln M) = f_1 - F_1.
    """
    out = []
    f1, m = f1_0, 1.0
    d_ln_m = -math.log(1.0 - conversion) / steps if conversion < 1.0 else 20.0 / steps
    for _ in range(steps + 1):
        big_f1 = mayo_lewis(min(max(f1, 0.0), 1.0), r1, r2)
        out.append((1.0 - m, f1, big_f1))
        f1 += (f1 - big_f1) * d_ln_m  # d f1 = (f1 - F1) d ln M, M decreases so d ln M = -d_ln_m
        m *= math.exp(-d_ln_m)
        f1 = min(max(f1, 0.0), 1.0)
    return out


def reactivity_ratios_from_q_e(q1: float, e1: float, q2: float, e2: float) -> tuple[float, float]:
    """Alfrey-Price Q-e scheme: r_1 = (Q_1/Q_2) exp(-e_1 (e_1 - e_2)), r_2 = (Q_2/Q_1) exp(-e_2 (e_2 - e_1))."""
    r1 = q1 / q2 * math.exp(-e1 * (e1 - e2))
    r2 = q2 / q1 * math.exp(-e2 * (e2 - e1))
    return r1, r2


def feed_for_composition(target_f1: float, r1: float, r2: float) -> float:
    """Feed fraction f_1 that gives copolymer composition F_1 (inverse of Mayo-Lewis)."""
    if not 0.0 < target_f1 < 1.0:
        raise ValueError("target_f1 must be strictly between 0 and 1.")
    return bisect(lambda f: mayo_lewis(f, r1, r2) - target_f1, 1e-9, 1.0 - 1e-9)
