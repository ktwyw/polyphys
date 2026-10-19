"""Example 44 - Lamellar thickness and melting: Gibbs-Thomson, Hoffman-Weeks and Lauritzen-Hoffman growth.

Polymer crystals are thin lamellae (5-30 nm) with chain folds on their large faces. The fold-surface
energy sigma_e lowers the melting point of a lamella of thickness l (Gibbs-Thomson):
T_m = T_m^0 [1 - 2 sigma_e / (dH l)]. Lamellae grown at a higher T_c are thicker and melt higher;
extrapolating T_m(T_c) to T_m = T_c (Hoffman-Weeks) estimates the equilibrium T_m^0. Spherulite
growth (Lauritzen-Hoffman) is a competition between the driving force (undercooling) and chain
mobility (vanishing near T_g), so G(T) has a bell shape. Data below are illustrative for polyethylene.

Reading: Strobl, "The Physics of Polymers", Chapter 8; Hoffman & Miller, Polymer 38, 3151 (1997).
"""

import random

from polyphys.constants import KELVIN_OFFSET as C
from polyphys.crystallization import (
    fit_gibbs_thomson,
    fit_hoffman_weeks,
    gibbs_thomson,
    hoffman_weeks,
    initial_lamellar_thickness,
    lamellar_thickness_from_tm,
    lauritzen_hoffman_growth,
    nucleation_constant,
)

TM0 = 418.7  # K, equilibrium melting point of PE (145.6 degC)
SIGMA_E = 0.090  # J/m^2, fold-surface free energy
SIGMA = 0.0118  # J/m^2, lateral surface free energy
DH_V = 2.8e8  # J/m^3, enthalpy of fusion per unit crystal volume (293 J/g * 1.0 g/cm^3 ~ 2.9e8)
B0 = 0.415  # nm, thickness of a molecular stem layer
rng = random.Random(44)

print("1) Gibbs-Thomson melting point of PE lamellae")
print(f"{'l [nm]':>7} {'T_m [degC]':>11} {'T_m^0 - T_m [K]':>16}")
for thick in (5, 8, 10, 15, 20, 30, 50, 100):
    tm = gibbs_thomson(thick, TM0, SIGMA_E, DH_V)
    print(f"{thick:>7.0f} {tm - C:>11.1f} {TM0 - tm:>16.1f}")

# illustrative SAXS thickness / DSC melting point pairs
ls = [7.5, 9.0, 11.0, 14.0, 19.0, 26.0]
tms = [gibbs_thomson(x, TM0, SIGMA_E, DH_V) + rng.gauss(0, 0.4) for x in ls]
tm0_fit, slope = fit_gibbs_thomson(ls, tms)
sigma_e_fit = slope * 1e-9 * DH_V / (2.0 * tm0_fit)
print("\n   Fit of illustrative (l from SAXS, T_m from DSC) pairs, T_m vs 1/l:")
print(
    f"   T_m^0 = {tm0_fit - C:.1f} degC (true {TM0 - C:.1f}), sigma_e = {sigma_e_fit * 1e3:.0f} mJ/m^2 (true {SIGMA_E * 1e3:.0f})"
)

print("\n2) Hoffman-Weeks extrapolation (illustrative DSC melting points after isothermal crystallisation)")
tcs = [C + t for t in (118.0, 120.0, 122.0, 124.0, 126.0, 128.0)]
tms_hw = [hoffman_weeks(tc, TM0, gamma=2.0) + rng.gauss(0, 0.25) for tc in tcs]
print(f"{'T_c [degC]':>10} {'T_m [degC]':>11} {'l* kinetic [nm]':>16} {'l from T_m [nm]':>16}")
for tc, tm in zip(tcs, tms_hw):
    l_star = initial_lamellar_thickness(TM0 - tc, TM0, SIGMA_E, DH_V)
    print(
        f"{tc - C:>10.0f} {tm - C:>11.1f} {l_star:>16.1f} {lamellar_thickness_from_tm(tm, TM0, SIGMA_E, DH_V):>16.1f}"
    )
tm0_hw, gamma = fit_hoffman_weeks(tcs, tms_hw)
print(f"   Extrapolation to T_m = T_c: T_m^0 = {tm0_hw - C:.1f} degC, thickening factor gamma = {gamma:.2f}")
print("   (the lamella that melts is ~gamma times thicker than the one first formed: it thickens on heating/annealing)")

print("\n3) Lauritzen-Hoffman spherulite growth rate")
kg1 = nucleation_constant("I", SIGMA, SIGMA_E, B0, DH_V, TM0)
kg2 = nucleation_constant("II", SIGMA, SIGMA_E, B0, DH_V, TM0)
print(
    f"   nucleation constant K_g = 4 b0 sigma sigma_e T_m^0 / (dH k_B) = {kg1:.3g} K^2 (regime I), {kg2:.3g} (regime II)"
)
TG = 231.0  # K, value used in Hoffman's analyses of PE (T_inf = T_g - 30 K)
temps = [C + t for t in (130, 128, 126, 124, 122, 120, 115, 110, 100, 80, 40, 0, -40)]
rates = [lauritzen_hoffman_growth(T, TM0, TG, 1.0, kg2) for T in temps]
g_max = max(lauritzen_hoffman_growth(T, TM0, TG, 1.0, kg2) for T in [TG - 29 + k for k in range(int(TM0 - TG))])
print(f"{'T [degC]':>9} {'undercooling [K]':>17} {'G / G_max':>11}  (regime II K_g, U* = 6280 J/mol)")
for T, g in zip(temps, rates):
    print(f"{T - C:>9.0f} {TM0 - T:>17.1f} {g / g_max:>11.2e}")

print("\nWhat this means:")
print("  - A 10 nm PE lamella melts ~27 K below T_m^0; the observed T_m of PE (~133 degC) implies l ~ 20 nm.")
print("  - Hoffman-Weeks recovers T_m^0 from routine DSC, but gamma != 1 makes the extrapolation sensitive.")
print("  - Near T_m the rate changes by an order of magnitude every few kelvin (nucleation control); it peaks far")
print("    below, between T_g and T_m, where PE crystallises too fast to quench it amorphous.")
