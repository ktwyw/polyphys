"""Elementary Polymer Physics - Week 14 - Example 6: equilibrium melting point by Hoffman-Weeks extrapolation.

T_m^0 cannot be measured directly: real crystals are thin and melt lower. Hoffman and Weeks noted that
crystals grown at T_c have l* proportional to 1/(T_m^0 - T_c) and may thicken by a factor gamma before
melting. Combined with Gibbs-Thomson this gives a straight line T_m = T_m^0 (1 - 1/gamma) + T_c/gamma,
which crosses T_m = T_c at T_m^0. We extrapolate illustrative DSC data for isotactic PP.
Reading: Hoffman & Weeks, J. Res. NBS 66A, 13 (1962); Marand et al., Macromolecules 31, 8219 (1998);
Strobl Chapter 4.
"""

import random

from polyphys.crystallization import fit_hoffman_weeks, hoffman_weeks

# Illustrative iPP data generated with T_m^0 = 460 K and gamma = 2.0 (+-0.4 K DSC reproducibility).
rng = random.Random(6)
tcs = [388.15, 393.15, 398.15, 403.15, 408.15, 413.15]  # 115 ... 140 degC
tms = [hoffman_weeks(tc, 460.0, 2.0) + rng.uniform(-0.4, 0.4) for tc in tcs]

tm0, gamma = fit_hoffman_weeks(tcs, tms)
print("Illustrative DSC melting peaks of isothermally crystallised iPP (heating at 10 K/min)")
print(f"{'T_c [degC]':>10} {'T_m [degC]':>11} {'T_m - T_c [K]':>14} {'fit T_m [degC]':>15}")
for tc, tm in zip(tcs, tms):
    print(f"{tc - 273.15:>10.1f} {tm - 273.15:>11.1f} {tm - tc:>14.1f} {hoffman_weeks(tc, tm0, gamma) - 273.15:>15.1f}")
print(
    f"\nLinear fit: slope 1/gamma = {1.0 / gamma:.3f} (gamma = {gamma:.2f}), "
    f"intersection with T_m = T_c: T_m^0 = {tm0:.1f} K = {tm0 - 273.15:.1f} degC"
)

# How sensitive is the extrapolation? Vary the slope by +-0.05 around the fitted line through the data centroid.
tc_mean = sum(tcs) / len(tcs)
tm_mean = sum(tms) / len(tms)
print(f"\n{'slope':>6} {'T_m^0 [degC]':>13}")
for ds in (-0.05, 0.0, 0.05):
    s = 1.0 / gamma + ds
    tm0_s = (tm_mean - s * tc_mean) / (1.0 - s)
    print(f"{s:>6.3f} {tm0_s - 273.15:>13.1f}")
print("\nWhat this means: the extrapolation runs ~40 K beyond the data, so a 0.05 change in slope moves T_m^0 by")
print("~5 K. Lamellar thickening during the DSC scan and the non-linear refinement of Marand et al. typically")
print("RAISE T_m^0 (for iPP, published values range 186-212 degC). Quote T_m^0 with its method.")
