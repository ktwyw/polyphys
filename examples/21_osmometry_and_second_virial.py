"""Example 21 - Membrane osmometry: number-average molar mass and second virial coefficient.

A semipermeable membrane passes solvent but not polymer; at equilibrium the solution side stands
higher by h = Pi / (rho_solvent g). Since Pi / c = R T (1/M_n + A_2 c + A_3 c^2 + ...), a plot of
Pi/c against c extrapolates to R T / M_n (a colligative property, so it counts chains: M_n), and
its slope gives A_2. In good solvents the A_3 term curves the plot; the square-root form
(Pi/c)^1/2 = (R T / M_n)^1/2 (1 + A_2 M_n c / 2) (Stockmayer-Casassa, g = 1/4) stays straight longer.

Reading: R&C Section 4.4; Hiemenz & Lodge Sections 7.4-7.5.
"""

import math

from polyphys._solvers import linear_fit
from polyphys.characterization import osmotic_molar_mass
from polyphys.constants import R_GAS
from polyphys.solutions import virial_osmotic_pressure

T = 298.15  # K
rho_tol, g = 862.0, 9.81  # toluene density [kg/m^3], gravity [m/s^2]
V1, v_bar = 106.3e-6, 1.0 / 1050.0  # toluene molar volume [m^3/mol], PS specific volume [m^3/kg]

# Illustrative data: PS in toluene, generated with M_n = 150 kg/mol, A_2 = 4.5e-4 mol mL/g^2 and
# A_3 = A_2^2 M_n / 4, with cathetometer reading errors of a few hundredths of a millimetre
Mn_true, A2_true = 1.5e5, 4.5e-4
A3_true = 0.25 * A2_true**2 * Mn_true * 1e-3
concentrations = [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]  # g/L = kg/m^3
offsets = [0.04, -0.03, 0.02, -0.04, 0.03, -0.02]  # mm, reading errors
heights = []  # mm of toluene
for c, dh in zip(concentrations, offsets):
    pi = virial_osmotic_pressure(c, Mn_true, T, A2_true, A3_true)
    heights.append(round(pi / (rho_tol * g) * 1e3 + dh, 2))

print("Illustrative membrane-osmometry data, PS in toluene at 25 degC")
print(f"{'c [g/L]':>8} {'h [mm]':>7} {'Pi [Pa]':>8} {'Pi/c [Pa L/g]':>14} {'(Pi/c)^1/2':>11}")
reduced = []
for c, h in zip(concentrations, heights):
    pi = rho_tol * g * h * 1e-3
    reduced.append(pi / c)
    print(f"{c:>8.1f} {h:>7.2f} {pi:>8.2f} {pi / c:>14.3f} {math.sqrt(pi / c):>11.4f}")

# 1. Linear Pi/c plot (all points and only the three most dilute)
Mn_all, A2_all = osmotic_molar_mass(concentrations, reduced, T)
Mn_dil, A2_dil = osmotic_molar_mass(concentrations[:3], reduced[:3], T)
# 2. Square-root plot
slope, intercept, r2 = linear_fit(concentrations, [math.sqrt(r) for r in reduced])
Mn_sqrt = R_GAS * T / intercept**2 * 1e3
A2_sqrt = 2.0 * slope / intercept / (Mn_sqrt * 1e-3)

print(f"\n{'analysis':<34} {'M_n [g/mol]':>12} {'A_2 [mol mL/g^2]':>17}")
print(f"{'Pi/c vs c, all six points':<34} {Mn_all:>12,.0f} {A2_all:>17.2e}")
print(f"{'Pi/c vs c, three lowest c':<34} {Mn_dil:>12,.0f} {A2_dil:>17.2e}")
print(f"{'(Pi/c)^1/2 vs c (g = 1/4)':<34} {Mn_sqrt:>12,.0f} {A2_sqrt:>17.2e}")
print(f"{'values used to make the data':<34} {Mn_true:>12,.0f} {A2_true:>17.2e}")

chi = 0.5 - A2_sqrt * V1 / v_bar**2
print(f"\nFlory-Huggins interpretation: chi = 1/2 - A_2 V_1 / v_bar^2 = {chi:.3f} (toluene is a good solvent)")
print(
    f"Dimensionless A_2 M_n c at 10 g/L = {A2_sqrt * Mn_sqrt * 1e-3 * 10:.2f}: non-ideality is already a 70 % correction."
)
print("\nWhat this means: the most dilute points, which matter most for the extrapolation, rise only a few mm")
print("(a 1e6 g/mol sample would give ~7x less), so osmometry is limited to M_n below ~1e6 g/mol.")
print("The linear Pi/c plot of all points is biased by the upward A_3 curvature (intercept too low:")
print("M_n too high, A_2 too high); restricting it to dilute points or using the square-root plot")
print("recovers M_n to within ~1 %.")
