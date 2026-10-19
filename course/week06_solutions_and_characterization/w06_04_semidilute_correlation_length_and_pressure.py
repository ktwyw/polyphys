"""Elementary Polymer Physics - Week 6 - Example 4: semidilute solutions - correlation length and des Cloizeaux's law.

Above c* the solution is a transient mesh of mesh size (correlation length) xi, which must equal the
coil size at c* and become independent of chain length above it:
    xi = R_g (c/c*)^(-nu/(3 nu - 1)) ~ c^-0.77 (good solvent),
and the osmotic pressure is ~k T per correlation volume,
    Pi ~ k T / xi^3 ~ c^(3 nu/(3 nu - 1)) = c^2.31 (c^9/4 with Flory's nu = 3/5),
independent of M - unlike the van 't Hoff (dilute) pressure, which is proportional to 1/M.
Numbers are scaling estimates (prefactors of order one), for PS in toluene.
Reading: R&C Chapter 5 (semidilute solutions); de Gennes, Scaling Concepts, Chapter III.
"""

import math

from polyphys._solvers import linear_fit
from polyphys.constants import K_B
from polyphys.solutions import (
    correlation_length,
    osmotic_pressure_exponent,
    overlap_concentration,
    virial_osmotic_pressure,
)

T, nu = 298.15, 0.588
print(
    f"Osmotic-pressure exponent 3nu/(3nu-1): nu = 0.588 -> {osmotic_pressure_exponent(nu):.3f};"
    f" nu = 3/5 -> {osmotic_pressure_exponent(0.6):.3f} (= 9/4);"
    f" theta (nu = 1/2) -> {osmotic_pressure_exponent(0.5):.0f}"
)
print(f"Correlation-length exponent -nu/(3nu-1) = {-nu / (3 * nu - 1):.3f}\n")


def rg_good(M: float) -> float:
    """Approximate R_g of PS in a good solvent [nm]."""
    return 0.01234 * M**0.594


masses = (1.0e6, 4.0e6)
cstars = {M: overlap_concentration(M, rg_good(M)) for M in masses}
for M in masses:
    print(f"PS {M / 1e3:.0f} kg/mol: R_g = {rg_good(M):.0f} nm, c* = {cstars[M]:.2f} g/L")

print(
    f"\n{'c [g/L]':>8}"
    + "".join(f"{'xi ' + format(M / 1e6, '.0f') + 'M [nm]':>13}{'Pi [Pa]':>9}" for M in masses)
    + f" {'van t Hoff 1M':>14}"
)
cs = (0.2, 1, 3, 10, 30, 100)
pis = {M: [] for M in masses}
for c in cs:
    row = f"{c:>8.1f}"
    for M in masses:
        # use volume-fraction ratios = mass-concentration ratios, so c/c* can be used directly
        xi = correlation_length(c, cstars[M], rg_good(M), nu)
        pi = K_B * T / (4 / 3 * math.pi * (xi * 1e-9) ** 3) if c > cstars[M] else virial_osmotic_pressure(c, M, T)
        pis[M].append(pi)
        row += f"{xi:>13.1f}{pi:>9.1f}"
    row += f" {virial_osmotic_pressure(c, masses[0], T):>14.2f}"
    print(row)
print("(Below c* xi is the coil size and Pi the van 't Hoff value; above c* Pi = k T per blob volume (4/3) pi xi^3,")
print(" a choice of prefactor that makes the two expressions meet at c*.)\n")

sel = [i for i, c in enumerate(cs) if c > 2 * cstars[masses[0]]]
slope, _, _ = linear_fit([math.log(cs[i]) for i in sel], [math.log(pis[masses[0]][i]) for i in sel])
print(f"Log-log slope of Pi(c) above c*: {slope:.2f}  (scaling prediction {osmotic_pressure_exponent(nu):.2f})")
ratio = pis[masses[1]][-1] / pis[masses[0]][-1]
print(f"Pi(4000 kg/mol) / Pi(1000 kg/mol) at 100 g/L = {ratio:.2f}  -> independent of M")
print("\nIn the semidilute regime a solution of long chains behaves like a 'melt of blobs': the chains")
print("lose their identity, so the osmotic pressure (and the light-scattering intensity) no longer report M.")
print("Osmometry for M_n must therefore be done well below c*.")
