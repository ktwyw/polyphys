"""Elementary Polymer Physics - Week 10 - Example 10: the gel point and the sol fraction beyond it.

Networks are made either by step growth with branch units (Flory-Stockmayer, Week 1) or by randomly
crosslinking long chains (vulcanisation, radiation). Beyond the gel point part of the material is still
soluble (the sol) and can be extracted; the rest is the gel.
  A_f monomers, conversion p:  p_c = 1/(f-1);  u = 1 - p + p u^(f-1) (u = probability a bond leads to a finite
                               branch), sol fraction w_s = u^f.
  crosslinking primary chains: monodisperse (y units, gamma = crosslinked units per chain) s = exp(-gamma (1 - s));
                               most-probable primary chains (Charlesby-Pinner) s + sqrt(s) = 1 / gamma_n.
Reading: R&C Sections 6.1-6.4 (Eq. 6.29-6.38); Flory "Principles of Polymer Chemistry" Ch. IX; Charlesby & Pinner 1959.
"""

import math

from polyphys._solvers import bisect
from polyphys.polymerization import gel_point, gel_point_af


def sol_fraction_af(p: float, f: int) -> float:
    """Weight fraction of sol for A_f self-condensation at conversion p (1 below the gel point)."""
    if p <= gel_point_af(f):
        return 1.0
    u = bisect(lambda x: 1.0 - p + p * x ** (f - 1) - x, 0.0, 1.0 - 1e-9)
    return u**f


def sol_fraction_monodisperse(gamma: float) -> float:
    """Sol fraction of randomly crosslinked monodisperse chains, s = exp(-gamma (1 - s)); gel at gamma = 1."""
    if gamma <= 1.0:
        return 1.0
    return bisect(lambda s: math.exp(-gamma * (1.0 - s)) - s, 0.0, 1.0 - 1e-9)


def sol_fraction_charlesby(gamma_n: float) -> float:
    """Charlesby-Pinner sol fraction for most-probable primary chains, s + sqrt(s) = 1/gamma_n (gel at gamma_n = 1/2)."""
    if gamma_n <= 0.5:
        return 1.0
    root = (-1.0 + math.sqrt(1.0 + 4.0 / gamma_n)) / 2.0  # sqrt(s) from the quadratic
    return root**2


print("Self-condensation of A_f monomers: gel point and sol fraction")
print(f"{'p':>6}" + "".join(f"{f'w_sol (f={f})':>13}" for f in (3, 4, 6)))
for p in (0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
    print(f"{p:>6.2f}" + "".join(f"{sol_fraction_af(p, f):>13.4f}" for f in (3, 4, 6)))
print(
    "Gel points p_c = "
    + ", ".join(f"{gel_point_af(f):.3f} (f={f})" for f in (3, 4, 6))
    + f";  A2 + B3 stoichiometric: {gel_point(3):.3f}"
)
print("The gel fraction rises continuously from zero at p_c: gelation is a continuous (percolation-like) transition.\n")

print("Vulcanisation / irradiation of long chains: sol fraction versus crosslinks per primary chain")
print("(gamma_w = crosslinked units per weight-average primary chain; gamma_n = gamma_w / 2 for most-probable chains)")
print(f"{'gamma_w':>8} {'monodisperse s':>15} {'most-probable s':>16}")
for gamma in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0):
    print(f"{gamma:>8.1f} {sol_fraction_monodisperse(gamma):>15.4f} {sol_fraction_charlesby(gamma / 2.0):>16.4f}")
print("Both gel at one crosslinked unit per weight-average chain (gamma_w = 1): long chains need very few")
print("crosslinks. Polydisperse chains leave a longer sol tail (short chains escape the network).\n")

# --- Charlesby-Pinner plot: s + sqrt(s) is linear in 1 / dose
print("Charlesby-Pinner analysis of an illustrative irradiated polyethylene (crosslinks proportional to dose):")
gamma_per_kgy = 0.025  # gamma_n per kGy (illustrative)
print(f"{'dose [kGy]':>11} {'gamma_n':>8} {'sol s':>7} {'s + sqrt(s)':>12} {'1 / dose':>9}")
for dose in (25.0, 40.0, 60.0, 100.0, 200.0):
    g_n = gamma_per_kgy * dose
    s = sol_fraction_charlesby(g_n)
    print(f"{dose:>11.0f} {g_n:>8.2f} {s:>7.3f} {s + math.sqrt(s):>12.3f} {1 / dose:>9.4f}")
print(
    f"Gel dose (s + sqrt(s) = 2): {0.5 / gamma_per_kgy:.0f} kGy. Plotting s + sqrt(s) against 1/dose gives a straight"
)
print("line through the origin when there is no chain scission; a positive intercept measures scission.")
