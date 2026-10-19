"""Example 43 - Isothermal crystallisation kinetics from DSC: the Avrami analysis.

After a quench to the crystallisation temperature T_c, the DSC records an exothermic peak. Its
running integral, normalised by the total, is the relative crystallinity X(t). The Avrami equation
X = 1 - exp(-k t^n) linearises to ln[-ln(1 - X)] = ln k + n ln t; the slope n reflects the
nucleation mode and growth geometry (n ~ 3 for spherulites on athermal nuclei, 4 for sporadic
nucleation). We generate illustrative heat-flow curves of isotactic polypropylene at three T_c
(with an induction time and noise), integrate them, fit the 3-80 % range, and report n, k and t_1/2.
Saves avrami_fit.png.

Reading: Avrami, J. Chem. Phys. 7, 1103 (1939); 8, 212 (1940); Strobl, "The Physics of Polymers", Section 8.1.
# requires: numpy, matplotlib
"""

import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polyphys.crystallization import Avrami, avrami_from_half_time, fit_avrami

rng = random.Random(43)
# illustrative iPP runs: T_c [degC], true half-time [s], true n, induction time [s]
runs = [(125.0, 60.0, 2.7, 10.0), (130.0, 180.0, 2.8, 25.0), (135.0, 600.0, 2.9, 60.0)]
DH_TOTAL = 95.0  # J/g released on crystallisation (X_c ~ 46 %)

results = []
print(f"{'T_c [degC]':>10} {'n fit':>6} {'k fit [s^-n]':>13} {'t1/2 fit [s]':>13} {'t1/2 true [s]':>14} {'points':>7}")
for tc, t_half, n_true, t0 in runs:
    true = avrami_from_half_time(t_half, n_true)
    dt = t_half / 60.0
    t = np.arange(0.0, t0 + 4.0 * t_half, dt)
    # heat flow [W/g] = dH * dX/dt after the induction time, plus 1 % noise of the peak height and a small offset
    clean = np.array([DH_TOTAL * true.rate(s - t0) if s > t0 else 0.0 for s in t])
    peak = clean.max()
    heat = clean + np.array([0.01 * peak * rng.gauss(0.0, 1.0) for _ in t])
    # baseline-subtracted running integral (trapezoid), normalised
    cum = np.concatenate(([0.0], np.cumsum(0.5 * (heat[1:] + heat[:-1]) * dt)))
    X = cum / cum[-1]
    # fit in the conventional 3-80 % window, with time measured from the induction time
    sel = (X > 0.03) & (X < 0.80) & (t > t0)
    fit = fit_avrami(list(t[sel] - t0), list(X[sel]))
    results.append((tc, t, X, t0, fit, true))
    print(
        f"{tc:>10.0f} {fit.n:>6.2f} {fit.k:>13.3e} {fit.half_time:>13.1f} {true.half_time:>14.1f} {int(sel.sum()):>7}"
    )

print("\nInterpretation of the exponents:")
for tc, *_rest, fit, _true in results:
    print(f"   T_c = {tc:.0f} degC: n = {fit.n:.2f} -> {Avrami(fit.k, round(fit.n)).mechanism}")

print("\nTime to reach a given relative crystallinity (from the fits):")
print(f"{'T_c [degC]':>10}" + "".join(f"{f'X={x:.0%}':>10}" for x in (0.1, 0.5, 0.9, 0.99)))
for tc, *_rest, fit, _true in results:
    print(f"{tc:>10.0f}" + "".join(f"{fit.time_for_fraction(x):>9.0f}s" for x in (0.1, 0.5, 0.9, 0.99)))

print("\nWhat this means:")
print("  - n ~ 3 points to three-dimensional (spherulitic) growth from nuclei present from the start.")
print("  - 10 K less undercooling slows crystallisation ~10x: nucleation is the bottleneck near T_m (Example 44).")
print("  - Fit only up to ~80 %: secondary crystallisation inside spherulites makes late data deviate.")
print("  - The induction time must be subtracted, otherwise n comes out too large.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.0))
for tc, t, X, t0, fit, _true in results:
    (line,) = ax1.plot(t / 60.0, X, ".", ms=2.5, label=f"{tc:.0f} °C")
    tt = np.linspace(0, t[-1], 300)
    ax1.plot(tt / 60.0, [fit.fraction(s - t0) if s > t0 else 0.0 for s in tt], "-", color=line.get_color(), lw=1)
    sel = (X > 0.01) & (X < 0.99) & (t > t0)
    ax2.plot(np.log(t[sel] - t0), np.log(-np.log(1.0 - X[sel])), ".", ms=2.5, color=line.get_color())
    lt = np.linspace(math.log((t[sel] - t0).min()), math.log((t[sel] - t0).max()), 50)
    ax2.plot(lt, math.log(fit.k) + fit.n * lt, "-", color=line.get_color(), lw=1, label=f"n = {fit.n:.2f}")
ax2.axhspan(math.log(-math.log(0.97)), math.log(-math.log(0.20)), color="grey", alpha=0.12, lw=0)
ax1.set(xlabel="t [min]", ylabel="relative crystallinity X", title="iPP, isothermal (illustrative)")
ax2.set(xlabel=r"ln$(t - t_0)$  [t in s]", ylabel=r"ln[$-$ln$(1 - X)$]", title="Avrami plot (shaded: fit window)")
ax1.legend()
ax2.legend()
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("avrami_fit.png", dpi=150)
print("\nSaved avrami_fit.png")
