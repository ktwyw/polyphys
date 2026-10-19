"""Elementary Polymer Physics - Week 14 - Example 5: lamellar thickness and the Gibbs-Thomson equation.

Polymer crystals are thin lamellae (l ~ 5-30 nm) with chain folds on their large faces. The fold
surface energy sigma_e lowers the melting point of a lamella of thickness l below the equilibrium
(infinitely thick) value: T_m = T_m^0 [1 - 2 sigma_e / (dH_v l)]. Plotting T_m against 1/l from SAXS and
DSC gives T_m^0 (intercept) and sigma_e (slope). The thickness itself is chosen kinetically: crystals
grown at undercooling dT are l* ~ 2 sigma_e T_m^0 / (dH_v dT) + delta thick.
Reading: Strobl Chapter 4; Hiemenz & Lodge Chapter 13; Hoffman & Weeks, J. Res. NBS 66A, 13 (1962).
"""

import random

from polyphys.crystallization import (
    fit_gibbs_thomson,
    gibbs_thomson,
    initial_lamellar_thickness,
    lamellar_thickness_from_tm,
    long_period,
)

TM0, SIGMA_E, DH_V = 418.7, 0.090, 2.93e8  # PE: K, J/m^2, J/m^3 (293 J/g x 1.00 g/cm^3 crystal)
print(f"Polyethylene: T_m^0 = {TM0} K ({TM0 - 273.15:.1f} degC), sigma_e = {SIGMA_E} J/m^2, dH_v = {DH_V:.2e} J/m^3")
print(f"{'l [nm]':>7} {'T_m [K]':>8} {'T_m [degC]':>11} {'depression [K]':>15}")
for lam in (3.0, 5.0, 8.0, 10.0, 15.0, 20.0, 30.0, 50.0, 100.0):
    tm = gibbs_thomson(lam, TM0, SIGMA_E, DH_V)
    print(f"{lam:>7.0f} {tm:>8.1f} {tm - 273.15:>11.1f} {TM0 - tm:>15.1f}")

# Illustrative SAXS thicknesses and DSC melting peaks for isothermally crystallised PE.
rng = random.Random(5)
ls = [8.0, 10.0, 13.0, 17.0, 23.0, 30.0]
tms = [gibbs_thomson(lam, TM0, SIGMA_E, DH_V) + rng.uniform(-0.6, 0.6) for lam in ls]
tm0_fit, slope = fit_gibbs_thomson(ls, tms)
sigma_fit = slope * DH_V / (2.0 * tm0_fit) * 1e-9  # slope [K nm] = 2 sigma_e T_m^0 / dH_v
print("\nIllustrative SAXS/DSC data")
print(f"{'l [nm]':>7} {'1/l [1/nm]':>11} {'T_m [K]':>8}")
for lam, tm in zip(ls, tms):
    print(f"{lam:>7.0f} {1.0 / lam:>11.4f} {tm:>8.1f}")
print(f"Fit: T_m^0 = {tm0_fit:.1f} K ({tm0_fit - 273.15:.1f} degC), sigma_e = {sigma_fit:.3f} J/m^2")

print("\nThickness chosen by the crystallisation temperature (Lauritzen-Hoffman l* = 2 sigma_e T_m^0/(dH_v dT) + 1 nm)")
print(f"{'T_c [degC]':>10} {'dT [K]':>7} {'l* [nm]':>8} {'T_m of l* [degC]':>17} {'long period at X_c=0.7 [nm]':>28}")
for tc_c in (100.0, 110.0, 115.0, 120.0, 125.0, 130.0):
    dt = TM0 - (tc_c + 273.15)
    l_star = initial_lamellar_thickness(dt, TM0, SIGMA_E, DH_V)
    tm = gibbs_thomson(l_star, TM0, SIGMA_E, DH_V)
    print(f"{tc_c:>10.0f} {dt:>7.1f} {l_star:>8.1f} {tm - 273.15:>17.1f} {long_period(l_star, 0.7):>28.1f}")
print(
    f"\nCheck: a commercial HDPE melting at 133 degC has l = "
    f"{lamellar_thickness_from_tm(406.15, TM0, SIGMA_E, DH_V):.0f} nm"
)
print("What this means: crystals are thin because thin ones form fastest, not because they are most stable.")
print("They melt 10-30 K below T_m^0, and annealing (or crystallising closer to T_m) thickens them.")
