"""Elementary Polymer Physics - Week 6 - Example 2: membrane osmometry - M_n and A_2 from a dilution series.

A semipermeable membrane passes solvent but not polymer; at equilibrium the solution side stands
higher by h = Pi / (rho g). Plotting Pi/c against c and extrapolating to c = 0 gives R T / M_n (the
number average, because Pi counts molecules), and the slope gives R T A_2. Including the third virial
term A_3 = g A_2^2 M (g ~ 1/4 in good solvents) the plot curves upward; the square-root plot
(Pi/c)^(1/2) vs c is then straighter. The data below are *illustrative* (PS in toluene, 25 degC).
Reading: R&C Section 1.7 and Chapter 5; Hiemenz & Lodge Chapter 7; Stockmayer & Casassa (1952).
"""

import math

from polyphys._solvers import linear_fit
from polyphys.characterization import osmotic_molar_mass
from polyphys.constants import R_GAS
from polyphys.solutions import virial_osmotic_pressure

T, rho_s, g = 298.15, 867.0, 9.81  # K, toluene density [kg/m3], gravity [m/s2]
Mn_true, A2_true = 1.5e5, 4.5e-4  # used to generate the illustrative data
A3_true = 0.25 * A2_true**2 * Mn_true * 1e-3  # g A_2^2 M [mol m^6/kg^3]
conc = [2.0, 4.0, 6.0, 8.0, 10.0]  # kg/m3 = g/L
heights = [round(virial_osmotic_pressure(c, Mn_true, T, A2_true, A3_true) / (rho_s * g) * 100, 2) for c in conc]

print(f"Illustrative osmometer readings, PS in toluene at {T:.2f} K")
print(f"{'c [g/L]':>8} {'h [cm]':>7} {'Pi [Pa]':>8} {'Pi/c [Pa L/g]':>14} {'sqrt(Pi/c)':>11}")
pi_over_c, sqrt_pc = [], []
for c, h in zip(conc, heights):
    pi = h / 100 * rho_s * g
    pi_over_c.append(pi / c)
    sqrt_pc.append(math.sqrt(pi / c))
    print(f"{c:>8.1f} {h:>7.2f} {pi:>8.1f} {pi / c:>14.3f} {sqrt_pc[-1]:>11.4f}")

Mn, A2 = osmotic_molar_mass(conc, pi_over_c, T)
print(f"\nLinear plot Pi/c = R T (1/M_n + A_2 c):  M_n = {Mn / 1e3:.0f} kg/mol,  A_2 = {A2:.2e} mol mL/g^2")
slope, icpt, _ = linear_fit(conc, sqrt_pc)
Mn_sqrt = R_GAS * T / icpt**2 * 1e3
A2_sqrt = 2 * slope / icpt / (Mn_sqrt * 1e-3)  # (Pi/c)^1/2 = (RT/M)^1/2 (1 + A_2 M c / 2)
print(f"Square-root plot:                         M_n = {Mn_sqrt / 1e3:.0f} kg/mol,  A_2 = {A2_sqrt:.2e} mol mL/g^2")
print(f"(values used to make the data: M_n = {Mn_true / 1e3:.0f} kg/mol, A_2 = {A2_true:.1e})")
print("The straight line through the (upward-curved) data has too low an intercept and too steep a slope:")
print("M_n comes out ~4 % and A_2 ~20 % too high. The square-root plot absorbs the A_3 term and recovers both.\n")

print("Why osmometry is limited to roughly 20-1000 kg/mol: head at c = 5 g/L (ideal, 25 degC)")
for M in (1e4, 3e4, 1e5, 3e5, 1e6, 3e6):
    h = virial_osmotic_pressure(5.0, M, T) / (rho_s * g) * 1000
    print(f"  M = {M / 1e3:>6.0f} kg/mol:  Pi = {virial_osmotic_pressure(5.0, M, T):7.1f} Pa,  h = {h:6.1f} mm")
print("Small chains leak through the membrane (and need vapour-pressure osmometry); for very long chains")
print("the head is a millimetre or less and impurities of low M dominate the signal.")
