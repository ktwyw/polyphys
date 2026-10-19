"""Elementary Polymer Physics - Week 5 - Example 10: the Shultz-Flory plot - theta and psi from critical temperatures.

Writing chi = 1/2 - psi (1 - theta/T) (psi = entropy parameter, kappa = psi theta / T the enthalpy
parameter) and setting chi = chi_c(x) for chains of x lattice sites gives
    1 / T_c = (1/theta) [1 + (1/psi) (1/sqrt(x) + 1/(2x))].
A plot of 1/T_c against 1/sqrt(x) + 1/(2x) is a straight line with intercept 1/theta and slope
1/(theta psi). Shultz and Flory (1952) used it to measure theta temperatures by extrapolating the
critical temperatures of fractions to infinite molar mass. The data below are *illustrative*, generated
close to their PS/cyclohexane results (theta ~ 307 K, psi ~ 1) with small scatter.
Reading: R&C Section 4.5; Hiemenz & Lodge Chapter 7; Shultz & Flory, JACS 74, 4760 (1952).
"""

from polyphys._solvers import linear_fit
from polyphys.constants import KELVIN_OFFSET
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import critical_point

v_bar, v1 = 0.93, 108.7  # PS partial specific volume [cm3/g], cyclohexane molar volume [cm3/mol]
DATA = [  # (M_w [g/mol], T_c [K])  - illustrative PS fractions in cyclohexane
    (43_600, 292.5),
    (89_000, 296.7),
    (250_000, 301.0),
    (1_270_000, 304.4),
]

print(
    f"{'M [kg/mol]':>10} {'x = M v/V1':>11} {'X = x^-1/2 + 1/2x':>18} {'T_c [K]':>8} {'T_c [degC]':>11} {'1000/T_c':>9}"
)
X, Y = [], []
for M, tc in DATA:
    x = M * v_bar / v1
    X.append(x**-0.5 + 0.5 / x)
    Y.append(1.0 / tc)
    print(f"{M / 1e3:>10.1f} {x:>11.0f} {X[-1]:>18.5f} {tc:>8.1f} {tc - KELVIN_OFFSET:>11.1f} {1000 / tc:>9.5f}")

slope, intercept, r2 = linear_fit(X, Y)
theta = 1.0 / intercept
psi = intercept / slope
kappa = psi  # at T = theta, kappa = psi theta / T = psi
print(f"\nLinear fit 1/T_c = {intercept:.6e} + {slope:.6e} X   (R^2 = {r2:.5f})")
print(f"theta = 1/intercept = {theta:.1f} K ({theta - KELVIN_OFFSET:.1f} degC)")
print(f"psi = intercept/slope = {psi:.2f}   (kappa = psi at theta = {kappa:.2f})")
print(f"Equivalent chi(T) = A + B/T:  A = 1/2 - psi = {0.5 - psi:+.3f},  B = psi theta = {psi * theta:.0f} K")

lib = CHI_PARAMETERS[("PS", "cyclohexane")]
print(
    f"\nLibrary chi(T) for PS/cyclohexane: A = {lib.A}, B = {lib.B} K -> theta = {lib.theta_temperature:.1f} K, "
    f"psi = {0.5 - lib.A:.3f}"
)
print(f"{'M [kg/mol]':>10} {'T_c data':>9} {'T_c from fit':>13} {'T_c library chi':>16}")
for M, tc in DATA + [(500_000, None)]:
    x = M * v_bar / v1
    chi_c = critical_point(x)[1]
    t_fit = 1.0 / (intercept + slope * (x**-0.5 + 0.5 / x))
    t_lib = lib.B / (chi_c - lib.A)
    data = f"{tc:9.1f}" if tc else f"{'?':>9}"
    print(f"{M / 1e3:>10.1f} {data} {t_fit:>13.1f} {t_lib:>16.1f}")

print("\nBoth parametrisations give the same theta, but psi from critical points (~1) is ~3x larger than")
print("the psi of the dilute-solution chi(T): with a concentration-independent chi Flory-Huggins cannot fit")
print("both. Real chi grows with phi (chi ~ chi_0 + chi_1 phi + ...), which raises T_c. The extrapolated theta,")
print("however, is robust - the Shultz-Flory plot remains a standard way to locate it.")
