"""Elementary Polymer Physics - Week 13 - Example 12: the glass transition in four panels.

A summary figure for the week: (a) specific volume of PS on cooling at three rates (the kink moves by
~3 K per decade, Example 2); (b) Angell plot of log eta against Tg/T for polymers and silica (Example 4);
(c) Flory-Fox molar-mass dependence of Tg (Example 5); (d) Fox and Gordon-Taylor curves for a miscible
blend and a plasticised polymer (Examples 6-7). Saves glass_transition_summary.png.
Reading: Hiemenz & Lodge Chapter 12; R&C Chapter 8 (WLF).

# requires: numpy, matplotlib
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polyphys import viz
from polyphys.glass_transition import (
    flory_fox_tg,
    fox_equation,
    fragility,
    gordon_taylor,
    tg_cooling_rate,
    vft_viscosity,
    wlf_to_vft,
)

C = viz.CYCLE
fig, axes = plt.subplots(2, 2, figsize=(9.0, 7.0))
(ax_a, ax_b), (ax_c, ax_d) = axes

# (a) dilatometry at three cooling rates: v(T) = two lines meeting at the rate-dependent Tg.
TG0, VG0, AG, AL = 373.0, 0.9663, 2.0e-4, 5.5e-4
ea = np.log(10.0) * fragility(TG0) * 8.314 * TG0
T = np.linspace(300.0, 450.0, 300)
print(f"{'cooling rate [K/min]':>21} {'Tg [K]':>7}")
for i, rate in enumerate((0.1, 10.0, 1000.0)):
    tg = tg_cooling_rate(TG0, rate, 10.0, ea)
    v_tg = VG0 * (1.0 + AL * (tg - TG0))  # all rates share the same equilibrium liquid line
    v = np.where(T > tg, VG0 * (1.0 + AL * (T - TG0)), v_tg + VG0 * AG * (T - tg))
    ax_a.plot(T - 273.15, v, color=C[i], label=f"{rate:g} K/min")
    print(f"{rate:>21g} {tg:>7.1f}")
ax_a.set_xlabel("T [degC]")
ax_a.set_ylabel("specific volume [cm$^3$/g]")
ax_a.set_xlim(60, 140)
ax_a.set_ylim(0.955, 0.99)
ax_a.legend(frameon=False, fontsize=8)

# (b) Angell plot
data = {
    "PIB": (205.0, 16.6, 104.0),
    "PS": (373.0, 13.7, 50.0),
    "PVAc": (305.0, 15.6, 46.8),
    "1,4-PI": (200.0, 16.7, 53.6),
}
x = np.linspace(0.45, 1.0, 120)
for i, (name, (tg, c1, c2)) in enumerate(data.items()):
    B, T0 = wlf_to_vft(tg, c1, c2)
    eta_inf = 1e12 * 10 ** (-c1)
    ok = tg / x > T0
    ax_b.plot(x[ok], [np.log10(vft_viscosity(tg / xi, eta_inf, B, T0)) for xi in x[ok]], color=C[i], label=name)
ax_b.plot(x, 12.0 - 20.0 * (1.0 - x), "k--", label="silica (strong)")
ax_b.set_xlabel("$T_g / T$")
ax_b.set_ylabel(r"$\log_{10}\,\eta$ [Pa s]")
ax_b.set_ylim(-4, 12.5)
ax_b.legend(frameon=False, fontsize=8)

# (c) Flory-Fox
M = np.logspace(2.8, 6, 200)
ax_c.semilogx(M, flory_fox_tg(M, 373.0, 1.0e5) - 273.15, color=C[0], label="PS, $K = 10^5$ K g/mol")
ax_c.axhline(373.0 - 273.15, color="0.5", lw=0.8, ls=":")
ax_c.set_xlabel("$M_n$ [g/mol]")
ax_c.set_ylabel("$T_g$ [degC]")
ax_c.set_ylim(-20, 110)
ax_c.legend(frameon=False, fontsize=8)

# (d) Fox and Gordon-Taylor
w = np.linspace(0.0, 1.0, 101)
ax_d.plot(w, [fox_equation([wi, 1.0 - wi], [373.0, 489.0]) - 273.15 for wi in w], color=C[0], label="PS/PPO Fox")
ax_d.plot(
    w, [gordon_taylor(wi, 373.0, 489.0, 0.55) - 273.15 for wi in w], color=C[0], ls="--", label="PS/PPO G-T, k = 0.55"
)
ax_d.plot(w, [fox_equation([wi, 1.0 - wi], [354.0, 188.0]) - 273.15 for wi in w], color=C[1], label="PVC/DOP Fox")
ax_d.set_xlabel("weight fraction PS (or PVC)")
ax_d.set_ylabel("$T_g$ [degC]")
ax_d.legend(frameon=False, fontsize=8)

viz.label_panels(axes.ravel())
fig.tight_layout()
fig.savefig("glass_transition_summary.png", dpi=150)
print("Saved glass_transition_summary.png")
print("Panels: (a) rate-dependent kink in v(T); (b) fragile polymers vs strong silica; (c) chain-end effect;")
print("(d) composition dependence - all four are ways of shifting the same kinetic freezing temperature.")
