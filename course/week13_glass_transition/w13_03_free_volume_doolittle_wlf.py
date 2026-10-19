"""Elementary Polymer Physics - Week 13 - Example 3: free volume, the Doolittle equation and WLF.

Doolittle found that liquid viscosity follows ln eta = ln A + B / f, where f is the fractional free
volume. If f grows linearly above Tg, f = f_g + alpha_f (T - Tg), the ratio eta(T)/eta(Tg) is exactly
the WLF equation with C1 = B / (2.303 f_g) and C2 = f_g / alpha_f. With B = 1 the universal constants
C1 = 17.44, C2 = 51.6 K imply f_g ~ 2.5 % and alpha_f ~ 4.8e-4 1/K: the glass forms when only a
fortieth of the volume is "free". We verify the equivalence numerically.
Reading: Hiemenz & Lodge Chapter 12; R&C Chapter 8 (WLF); Ferry, Viscoelastic Properties of Polymers, Ch. 11.
"""

import math

from polyphys.glass_transition import (
    WLF_C1,
    WLF_C2,
    doolittle_viscosity,
    free_volume_expansion,
    free_volume_fraction,
    free_volume_fraction_at_tg,
    wlf_log_shift,
)

f_g = free_volume_fraction_at_tg()
alpha_f = free_volume_expansion()
print(f"Universal WLF constants: C1 = {WLF_C1}, C2 = {WLF_C2} K (reference Tg)")
print(f"  -> fractional free volume at Tg      f_g     = 1/(2.303 C1) = {f_g:.4f}")
print(f"  -> free-volume expansion coefficient alpha_f = f_g / C2     = {alpha_f:.2e} 1/K")
print(f"  -> free volume vanishes at T_inf = Tg - C2 = Tg - {WLF_C2} K (the Vogel temperature)")
print("  compare: alpha_l - alpha_g of PS from dilatometry (Example 1) ~ 3.5e-4 1/K, same order\n")

TG = 373.0  # PS
print(f"Polystyrene, Tg = {TG:.0f} K: Doolittle (B = 1) versus WLF")
print(f"{'T - Tg [K]':>10} {'f':>7} {'log10 eta/eta_g Doolittle':>26} {'log10 a_T WLF':>14}")
for dT in (-20, -10, 0, 10, 20, 40, 60, 100, 150):
    T = TG + dT
    f = free_volume_fraction(T, TG)
    dool = math.log10(doolittle_viscosity(f) / doolittle_viscosity(f_g))
    wlf = wlf_log_shift(T, TG)
    print(f"{dT:>10d} {f:>7.4f} {dool:>26.3f} {wlf:>14.3f}")

print("\nThe two columns are identical: WLF *is* the Doolittle equation with linear free volume.")
print("Below Tg the equilibrium extrapolation (negative dT) is not reached in practice: the glass falls out")
print("of equilibrium and f stays near f_g, which is why relaxation below Tg becomes Arrhenius-like (Example 9).")
print("Free volume is a useful picture, not a measurement: positron annihilation (PALS) gives holes ~0.1 nm^3.")
