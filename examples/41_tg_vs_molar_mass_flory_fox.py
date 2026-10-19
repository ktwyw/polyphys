"""Example 41 - Glass transition versus molar mass: the Flory-Fox equation for polystyrene.

Each chain end carries excess free volume theta, so short chains need less cooling to reach the
iso-free-volume state: T_g = T_g,inf - K / M_n. With the free-volume expansion coefficient
alpha_f and density rho, K = 2 rho N_A theta / alpha_f. We fit illustrative DSC data for anionic
polystyrene standards, recover T_g,inf and K, and estimate theta.

Reading: Fox & Flory, J. Appl. Phys. 21, 581 (1950); Sperling, "Introduction to Physical Polymer
Science", Chapter 8 (glass transition).
"""

import random

from polyphys.constants import KELVIN_OFFSET, N_A
from polyphys.glass_transition import fit_flory_fox, flory_fox_tg, free_volume_expansion

TG_INF_TRUE, K_TRUE = 373.5, 1.1e5  # K, K g/mol (literature K for PS ~ 1.0-1.2e5)
rng = random.Random(41)
mns = [2.0e3, 3.5e3, 5.0e3, 9.0e3, 1.7e4, 3.5e4, 1.0e5, 3.0e5]
tgs = [flory_fox_tg(m, TG_INF_TRUE, K_TRUE) + rng.gauss(0.0, 0.8) for m in mns]  # +- 0.8 K DSC scatter

tg_inf, K = fit_flory_fox(mns, tgs)
print("Illustrative DSC data for narrow polystyrene standards (midpoint T_g, 10 K/min)")
print(f"{'M_n [g/mol]':>11} {'1/M_n [mol/g]':>14} {'T_g meas. [degC]':>17} {'T_g fit [degC]':>15} {'resid. [K]':>11}")
for m, tg in zip(mns, tgs):
    fit = flory_fox_tg(m, tg_inf, K)
    print(f"{m:>11.0f} {1 / m:>14.2e} {tg - KELVIN_OFFSET:>17.1f} {fit - KELVIN_OFFSET:>15.1f} {tg - fit:>11.2f}")

print(
    f"\nFit: T_g,inf = {tg_inf - KELVIN_OFFSET:.1f} degC, K = {K:.3g} K g/mol   (data generated with {TG_INF_TRUE - KELVIN_OFFSET:.1f} degC, {K_TRUE:.2g})"
)

alpha_f = free_volume_expansion()  # universal WLF value, 1/K
rho = 1.05  # g/cm^3, PS near T_g
theta_cm3 = K * alpha_f / (2.0 * rho * N_A)  # excess free volume per chain end
print(f"\nFree-volume interpretation (alpha_f = {alpha_f:.2e} 1/K, rho = {rho} g/cm^3):")
print(f"   excess free volume per chain end theta = K alpha_f / (2 rho N_A) = {theta_cm3 * 1e21:.3f} nm^3")
print(
    f"   = {theta_cm3 * 1e24:.0f} A^3, about a quarter of the volume of a styrene unit ({104.15 / (rho * N_A) * 1e24:.0f} A^3)"
)

print("\nMolar mass at which T_g is within a given margin of T_g,inf:")
for dt in (20.0, 10.0, 5.0, 2.0, 1.0):
    print(f"   T_g,inf - T_g < {dt:>4.0f} K  for  M_n > {K / dt:>9.0f} g/mol")

print("\nWhat this means:")
print("  - Above ~50 kg/mol T_g is within 2 K of its limit: commercial PS has T_g ~ 100 degC whatever its grade.")
print("  - Oligomers are liquids or soft solids at room temperature; the 1/M_n law fails below ~1-2 kg/mol.")
print("  - Chain ends act like an internal plasticiser - the same free-volume idea as Example 40.")
