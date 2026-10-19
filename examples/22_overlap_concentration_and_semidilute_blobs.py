"""Example 22 - Overlap concentration, correlation blobs and semidilute osmotic pressure.

Coils start to touch at the overlap concentration c* ~ M / (N_A R_g^3), which is only a few g/L
for high polymers. Above c* the solution is a 'melt of blobs' of size xi = R_g (c/c*)^(-nu/(3nu-1)):
inside a blob a chain behaves as if dilute, beyond it the excluded volume is screened. Each blob
(volume 4 pi xi^3 / 3, which matches van 't Hoff at c*) contributes ~kT to the osmotic pressure, so
Pi ~ kT/xi^3 ~ c^(3nu/(3nu-1)) (c^2.31 in a good solvent, c^3 in a theta solvent) - independent of
the chain length, unlike van 't Hoff's Pi = c R T / M.

Reading: R&C Sections 5.1-5.3; de Gennes, "Scaling Concepts in Polymer Physics", Chapter III.
"""

import math

from polyphys.constants import FLORY_EXPONENT_GOOD, FLORY_EXPONENT_THETA, K_B, celsius
from polyphys.polymers import POLYMERS
from polyphys.solutions import (
    concentration_regime,
    correlation_length,
    monomers_per_blob,
    osmotic_pressure_exponent,
    overlap_concentration,
    virial_osmotic_pressure,
)

ps = POLYMERS["PS"]
rho = 1.05  # g/cm^3, PS in solution (partial specific volume ~0.95 mL/g)
solvents = {
    # name: (nu, temperature, R_g(M) [nm])
    "toluene (good)": (FLORY_EXPONENT_GOOD, 298.15, lambda m: 0.0123 * m**0.594),  # typical SLS data for PS
    "cyclohexane (theta)": (FLORY_EXPONENT_THETA, celsius(34.5), ps.radius_of_gyration),
}

print("Overlap concentration c* = 3 M / (4 pi N_A R_g^3)")
print(f"{'solvent':<20} {'M [g/mol]':>10} {'R_g [nm]':>9} {'c* [g/L]':>9} {'phi*':>8} {'N_K':>6}")
for name, (_nu, _T, rg_of) in solvents.items():
    for M in (1e4, 1e5, 1e6, 1e7):
        rg = rg_of(M)
        cs = overlap_concentration(M, rg)
        print(f"{name:<20} {M:>10.0e} {rg:>9.1f} {cs:>9.3g} {cs / (rho * 1e3):>8.2e} {ps.kuhn_segments(M):>6.0f}")
print("c* falls as M^(1-3nu) = M^-0.76 (good) or M^-0.5 (theta): ~4 g/L for 1e6 g/mol in toluene.\n")

for name, (nu, T, rg_of) in solvents.items():
    print(f"Semidilute {name}: correlation length and osmotic pressure (exponent {osmotic_pressure_exponent(nu):.2f})")
    print(f"{'c [g/L]':>8}" + "".join(f"{'M=' + f'{M:.0e}':>38}" for M in (1e5, 1e6)))
    print(f"{'':>8}" + f"{'regime':>12} {'xi [nm]':>8} {'g':>6} {'Pi [Pa]':>9}" * 2 + f"{'van t Hoff 1e6':>16}")
    for c in (1, 3, 10, 30, 100, 200):
        row = f"{c:>8}"
        for M in (1e5, 1e6):
            rg = rg_of(M)
            c_star = overlap_concentration(M, rg)
            phi, phi_star = c / (rho * 1e3), c_star / (rho * 1e3)
            regime = concentration_regime(c, c_star)
            xi = correlation_length(phi, phi_star, rg, nu)
            g = monomers_per_blob(phi, phi_star, ps.kuhn_segments(M), nu)
            if regime == "dilute":
                pi = virial_osmotic_pressure(c, M, T)  # ideal dilute limit
            else:
                pi = K_B * T / (4.0 / 3.0 * math.pi * (xi * 1e-9) ** 3)  # kT per blob of radius xi
            row += f"{regime:>12} {xi:>8.1f} {g:>6.1f} {pi:>9.3g}"
        row += f"{virial_osmotic_pressure(c, 1e6, T):>16.3g}"
        print(row)
    print()

print("What this means: above c* the correlation length and the osmotic pressure depend on c only -")
print("the 1e5 and 1e6 g/mol columns merge - while van 't Hoff's law would give 10x less for the longer chain.")
print("In the theta solvent xi ~ 1/c and Pi ~ c^3; in the good solvent xi ~ c^-0.76 and Pi ~ c^2.31.")
print("At ~200 g/L a blob holds only ~10 Kuhn monomers: the solution approaches the concentrated regime.")
print("(g = Kuhn monomers per blob; the kT-per-blob pressure is a scaling estimate with an O(1) prefactor.)")
