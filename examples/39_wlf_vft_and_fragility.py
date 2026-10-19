"""Example 39 - WLF and VFT equations, free volume and the fragility of glass-forming polymers.

The WLF equation log a_T = -C1 (T - T_ref)/(C2 + T - T_ref) is the Vogel-Fulcher-Tammann law
eta = eta_inf exp[B/(T - T_0)] in disguise: T_0 = T_ref - C2 and B = 2.303 C1 C2. Its constants
change with the reference temperature but B and T_0 do not. The steepness ('fragility') index
m = d log eta / d(T_g/T) at T_g = C1_g T_g / C2_g measures how abruptly a liquid freezes: about 20
for silica (strong), 50-150 for polymers (fragile). Free-volume theory reads C1_g = 1/(2.303 f_g)
and C2_g = f_g / alpha_f.

Reading: Ferry Chapter 11 (Table 11-II); Angell, Science 267, 1924 (1995).
"""

from polyphys.glass_transition import (
    fragility,
    fragility_from_vft,
    free_volume_expansion,
    free_volume_fraction_at_tg,
    vft_to_wlf,
    wlf_log_shift,
    wlf_reference_shift,
    wlf_to_vft,
)

# WLF constants referred to T_g (approximate values after Ferry, Table 11-II)
polymers = {
    "polyisobutylene": (205.0, 16.6, 104.0),
    "natural rubber": (200.0, 16.7, 53.6),
    "poly(vinyl acetate)": (305.0, 15.6, 46.8),
    "polystyrene": (373.0, 13.7, 50.0),
    "'universal'": (373.0, 17.44, 51.6),
}

print("1) WLF constants at T_g, the equivalent VFT parameters and the fragility index")
print(
    f"{'polymer':<20} {'Tg [K]':>6} {'C1_g':>6} {'C2_g [K]':>8} {'B [K]':>7} {'T0 [K]':>7} "
    f"{'Tg/T0':>6} {'f_g':>6} {'alpha_f [1/K]':>13} {'m':>5}"
)
for name, (tg, c1, c2) in polymers.items():
    B, T0 = wlf_to_vft(tg, c1, c2)
    m = fragility(tg, c1, c2)
    assert abs(m - fragility_from_vft(tg, B, T0)) < 1e-9  # the two routes agree
    print(
        f"{name:<20} {tg:>6.0f} {c1:>6.2f} {c2:>8.1f} {B:>7.0f} {T0:>7.1f} {tg / T0:>6.2f} "
        f"{free_volume_fraction_at_tg(c1):>6.3f} {free_volume_expansion(c1, c2):>13.2e} {m:>5.0f}"
    )
print("   (strong network glass for comparison: SiO2 m ~ 20; Angell)")

print("\n2) Changing the reference temperature (polystyrene): C1, C2 change, B and T0 do not")
tg, c1g, c2g = polymers["polystyrene"]
print(f"{'T_ref [degC]':>12} {'C1':>7} {'C2 [K]':>7} {'B [K]':>7} {'T0 [K]':>7}")
for dt in (0.0, 30.0, 60.0, 100.0):
    c1, c2 = wlf_reference_shift(c1g, c2g, tg, tg + dt)
    B, T0 = wlf_to_vft(tg + dt, c1, c2)
    print(f"{tg + dt - 273.15:>12.0f} {c1:>7.2f} {c2:>7.1f} {B:>7.0f} {T0:>7.1f}")
B, T0 = wlf_to_vft(tg, c1g, c2g)
c1_back, c2_back = vft_to_wlf(B, T0, tg + 60.0)
print(f"   VFT -> WLF at T_g + 60 K: C1 = {c1_back:.2f}, C2 = {c2_back:.1f} K (round trip check)")

print("\n3) How much the dynamics slow down on cooling towards T_g: log10 a_T relative to T_g")
header = "".join(f"{f'Tg+{d:.0f}':>9}" for d in (5, 10, 20, 50, 100))
print(f"{'polymer':<20}{header}   decades per K just above Tg")
for name, (tg, c1, c2) in polymers.items():
    row = "".join(f"{wlf_log_shift(tg + d, tg, c1, c2):>9.2f}" for d in (5, 10, 20, 50, 100))
    print(f"{name:<20}{row}   {c1 / c2:.2f}")

print("\nWhat this means:")
print("  - T_0 lies 45-105 K below T_g: the extrapolated temperature where relaxation times diverge.")
print("  - Polystyrene and PVAc are fragile (m ~ 100): their dynamics change by ~0.3 decade per kelvin at T_g.")
print("  - Polyisobutylene is the least fragile common polymer; its large C2 spreads the slowdown over 100 K.")
print("  - Free-volume theory: f_g = 1/(2.303 C1_g) is 2.5-3.2 % of the volume for all of them - the iso-free-volume")
print("    view of T_g - while alpha_f = f_g / C2_g varies more.")
