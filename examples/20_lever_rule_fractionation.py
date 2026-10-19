"""Example 20 - Lever rule and fractionation: what happens after a quench into the two-phase region.

A solution of overall composition phi_0 quenched below its cloud point splits into a dilute phase
phi' and a concentrated phase phi'' given by the binodal; the lever rule fixes how much of each
forms: the concentrated phase occupies (phi_0 - phi')/(phi'' - phi') of the volume. In a
polydisperse sample the chains do not partition equally: Flory-Huggins theory gives
phi_i''/phi_i' = exp(sigma N_i), exponential in chain length, so the long chains go to the
concentrated phase. This is the basis of fractional precipitation.

Reading: R&C Section 4.5; Hiemenz & Lodge Section 7.6; Koningsveld, Stockmayer & Nies,
"Polymer Phase Diagrams" (2001), Chapter 4.
"""

import math

from polyphys.solutions import FloryHuggins, critical_point

THETA, PSI = 307.2, 1.056  # PS/cyclohexane, Shultz-Flory parameters (Example 18)
A, B = 0.5 - PSI, PSI * THETA
V1, V_BAR = 108.7, 0.952  # cm^3/mol, mL/g


def chi(T):
    return A + B / T


def n_sites(M):
    return M * V_BAR / V1


M, phi0 = 2.0e5, 0.01
N = n_sites(M)
phi_c, chi_c = critical_point(N)
Tc = B / (chi_c - A)
print(f"PS {M:,.0f} g/mol in cyclohexane: N = {N:.0f}, phi_c = {phi_c:.4f}, T_c = {Tc - 273.15:.2f} degC")
print(
    f"Overall composition phi_0 = {phi0} (c = {phi0 / V_BAR * 1e3:.1f} g/L, below phi_c as in practical fractionation), quenched to T:\n"
)
print(
    f"{'T [degC]':>9} {'T_c - T':>8} {'chi':>7} {'phi_dilute':>11} {'phi_conc':>9} {'vol. dilute':>12} {'vol. conc':>10} {'polymer in conc.':>17}"
)
for dT in (0.5, 1, 2, 3, 5, 8, 12):
    T = Tc - dT
    res = FloryHuggins(N, chi(T)).phase_fractions(phi0)
    if res is None:
        print(f"{T - 273.15:>9.2f} {dT:>8.1f} {chi(T):>7.4f}   one phase (phi_0 outside the binodal)")
        continue
    lo, hi, f_lo, f_hi = res
    in_conc = f_hi * hi / phi0
    print(
        f"{T - 273.15:>9.2f} {dT:>8.1f} {chi(T):>7.4f} {lo:>11.2e} {hi:>9.4f} {f_lo:>12.3f} {f_hi:>10.3f} {in_conc:>17.3f}"
    )
print("Off-critical solution: phase separation starts below T_c (cloud point). A few kelvin deeper the")
print("concentrated phase is a small droplet phase (6-10 % of the volume) holding most of the polymer.\n")

# Fractionation of a polydisperse sample, using sigma from the monodisperse binodal at the mean length
T = Tc - 3.0
lo, hi, f_lo, f_hi = FloryHuggins(N, chi(T)).phase_fractions(phi0)
sigma = math.log(hi / lo) / N
print(f"Fractionation at T = {T - 273.15:.2f} degC: sigma = ln(phi''/phi')/N = {sigma:.2e} per segment")
print("(sigma is taken from the monodisperse solution of the same mean length - a good approximation")
print(" for a moderately broad sample; the exact multicomponent calculation shifts it slightly)\n")
header = "K_i = phi_i''/phi_i'"
print(f"{'M_i [g/mol]':>12} {'N_i':>7} {header:>20} {'fraction in conc. phase':>24}")
for m in (2e4, 5e4, 1e5, 2e5, 4e5, 8e5, 1.6e6):
    n_i = n_sites(m)
    K = math.exp(sigma * n_i)
    frac = f_hi * K / (f_lo + f_hi * K)
    print(f"{m:>12,.0f} {n_i:>7.0f} {K:>20.3g} {frac:>24.3f}")

print("\nWhat this means: chains shorter than ~100 kg/mol stay mostly in the dilute (supernatant) phase while")
print("chains above ~400 kg/mol end up almost entirely in the precipitate. Removing the precipitate and")
print("cooling further splits off the next fraction - fractionation by successive precipitation. Because the")
print("precipitate is 10 % of the volume, it still catches 15-40 % of the short chains: the cut is not sharp.")
