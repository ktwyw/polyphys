"""Elementary Polymer Physics - Week 13 - Example 4: WLF versus VFT and the fragility of glass formers.

The WLF equation log a_T = -C1 (T - Tg) / (C2 + T - Tg) and the Vogel-Fulcher-Tammann law
eta = eta_inf exp[B / (T - T0)] are the same function: T0 = Tg - C2 and B = 2.303 C1 C2. The
steepness of log eta versus Tg/T at Tg, the fragility m = C1 Tg / C2, classifies glass formers in
Angell's plot: "strong" network glasses (silica, m ~ 20) are Arrhenius, most polymers are "fragile"
(m ~ 60-150). We convert approximate WLF constants of several polymers (Ferry's table) and tabulate
the Angell-plot data; Example 12 draws the plot.
Reading: R&C Chapter 8 (WLF); Ferry Ch. 11 (Table 11-II); Angell, Science 267, 1924 (1995).
"""

import math

from polyphys.glass_transition import fragility, fragility_from_vft, vft_viscosity, wlf_to_vft

# Approximate WLF constants referenced to Tg (Ferry, Table 11-II); Tg in K.
DATA = {
    "PIB": (205.0, 16.6, 104.0),
    "1,4-PI (NR)": (200.0, 16.7, 53.6),
    "PVAc": (305.0, 15.6, 46.8),
    "PS": (373.0, 13.7, 50.0),
    "PMMA": (388.0, 32.2, 80.0),
}
ETA_G = 1e12  # Pa s at Tg (conventional definition, Example 11)

print(f"{'polymer':>12} {'Tg [K]':>7} {'C1':>6} {'C2 [K]':>7} {'T0 [K]':>7} {'B [K]':>7} {'log eta_inf':>12} {'m':>5}")
for name, (tg, c1, c2) in DATA.items():
    B, T0 = wlf_to_vft(tg, c1, c2)
    log_eta_inf = math.log10(ETA_G) - c1  # eta(T -> infinity) = eta_g 10^(-C1)
    m = fragility(tg, c1, c2)
    assert abs(m - fragility_from_vft(tg, B, T0)) < 1e-9  # both routes agree
    print(f"{name:>12} {tg:>7.0f} {c1:>6.1f} {c2:>7.1f} {T0:>7.0f} {B:>7.0f} {log_eta_inf:>12.1f} {m:>5.0f}")
print(f"{'silica':>12} {1475:>7.0f} {'-':>6} {'-':>7} {'0':>7} {'-':>7} {'-':>12} {20:>5.0f}  (Arrhenius, strong)")

print("\nAngell-plot data: log10 eta [Pa s] at Tg/T (eta(Tg) = 1e12 Pa s)")
xs = (1.0, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6)
print(f"{'polymer':>12} " + " ".join(f"{x:>6.2f}" for x in xs))
for name, (tg, c1, c2) in DATA.items():
    B, T0 = wlf_to_vft(tg, c1, c2)
    eta_inf = ETA_G * 10 ** (-c1)
    row = []
    for x in xs:
        T = tg / x
        row.append(math.log10(vft_viscosity(T, eta_inf, B, T0)))
    print(f"{name:>12} " + " ".join(f"{v:>6.1f}" for v in row))
m_si = 20.0
print(f"{'silica':>12} " + " ".join(f"{12.0 - m_si * (1.0 - x):>6.1f}" for x in xs) + "  (straight line)")

print("\nWhat this means: polymers are fragile - viscosity drops by 6-10 decades within 0.2 Tg/T of Tg, so a few")
print("degrees above Tg matter enormously for processing and creep. PIB is the 'strongest' common polymer;")
print("its sluggish temperature dependence makes it a good damping material over a broad temperature range.")
print("Ferry's PMMA constants give an unphysically small eta_inf (10^-20 Pa s): WLF fits over a limited range")
print("are curve fits, and C1 ~ 17 (eta_inf ~ 1e-5 Pa s, a molecular vibration time) is the physical expectation.")
