"""Example 38 - Time-temperature superposition: shifting isotherms into a master curve.

For thermorheologically simple polymers all relaxation times change with temperature by the same
factor a_T, so G'(omega) measured at temperature T equals the reference curve at omega a_T (after a
small vertical correction b_T = rho_ref T_ref / (rho T)). Frequency sweeps covering three decades
at several temperatures therefore combine into a master curve covering ten. We generate illustrative
isotherms of a polystyrene-like melt (WLF behaviour, T_g = 100 degC), recover the shift factors by
overlapping neighbouring isotherms, and fit the WLF constants. Saves master_curve.png.

Reading: R&C Section 7.2.3; Ferry Chapter 11; Dealy & Plazek, Rheol. Bull. 78, 16 (2009).
# requires: numpy, matplotlib
"""

import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polyphys.glass_transition import fit_wlf, wlf_reference_shift
from polyphys.viscoelasticity import GeneralizedMaxwell, vertical_shift, wlf_shift
from polyphys.viz import master_curve_chart

T_REF, TG = 433.15, 373.15  # reference 160 degC, Tg 100 degC
C1, C2 = wlf_reference_shift(17.44, 51.6, TG, T_REF)  # universal constants moved to T_ref
RHO_REF, ALPHA = 0.97, 6.0e-4  # g/cm^3 at T_ref, volumetric expansion [1/K]

# reference spectrum at 160 degC: glass-rubber transition modes plus a plateau and terminal zone
melt = GeneralizedMaxwell([3e8, 3e7, 3e6, 6e5, 1.2e5, 1.0e5, 6e4], [1e-6, 1e-5, 1e-4, 1e-3, 0.03, 0.3, 3.0])
omegas = [10 ** (k / 4) for k in range(-8, 9)]  # 0.01 ... 100 rad/s, a typical rheometer window
temps_c = [120, 130, 140, 150, 160, 170, 180, 190, 200]
rng = random.Random(7)

isotherms = []  # (T [K], omega, G', G'') as 'measured'
print(f"Reference T = {T_REF - 273.15:.0f} degC; true WLF constants at T_ref: C1 = {C1:.2f}, C2 = {C2:.1f} K")
print(f"Illustrative data: {len(temps_c)} isotherms, {len(omegas)} frequencies each, 1.5 % noise\n")
for tc in temps_c:
    T = tc + 273.15
    a_t = wlf_shift(T, T_REF, C1, C2)
    rho = RHO_REF * (1.0 - ALPHA * (T - T_REF))
    b_t = vertical_shift(T, T_REF, rho, RHO_REF)
    g1 = [melt.storage_modulus(w * a_t) / b_t * (1 + 0.015 * rng.gauss(0, 1)) for w in omegas]
    g2 = [melt.loss_modulus(w * a_t) / b_t * (1 + 0.015 * rng.gauss(0, 1)) for w in omegas]
    isotherms.append((T, omegas, g1, g2, b_t))


def overlap_cost(shift: float, ref, other) -> float:
    """Mean squared log-distance between isotherm `other` shifted by 10**shift and `ref` where they overlap."""
    lw_ref = np.log10(ref[1])
    lw = np.log10(other[1]) + shift
    mask = (lw >= lw_ref.min()) & (lw <= lw_ref.max())
    if mask.sum() < 3:
        return math.inf
    cost = 0.0
    for k in (2, 3):  # use both G' and G''
        y_ref = np.interp(lw[mask], lw_ref, np.log10(np.asarray(ref[k]) * ref[4]))
        y = np.log10(np.asarray(other[k])[mask] * other[4])
        cost += float(np.mean((y - y_ref) ** 2))
    return cost


# shift outward from the reference isotherm, each one against its already-shifted neighbour
i_ref = temps_c.index(160)
log_a = {i_ref: 0.0}
grid = np.arange(-4.0, 4.0, 0.002)
for direction in (+1, -1):
    i = i_ref
    while 0 <= i + direction < len(isotherms):
        j = i + direction
        costs = [overlap_cost(s, isotherms[i], isotherms[j]) for s in grid]
        log_a[j] = log_a[i] + float(grid[int(np.argmin(costs))])
        i = j

print(f"{'T [degC]':>8} {'b_T':>6} {'log a_T found':>14} {'log a_T true':>13} {'error':>7}")
for k, (T, *_rest, b_t) in enumerate(isotherms):
    true = math.log10(wlf_shift(T, T_REF, C1, C2))
    print(f"{T - 273.15:>8.0f} {b_t:>6.3f} {log_a[k]:>14.3f} {true:>13.3f} {log_a[k] - true:>7.3f}")

temps = [iso[0] for iso in isotherms]
c1_fit, c2_fit = fit_wlf(temps, [log_a[k] for k in range(len(temps))], T_REF)
c1_g, c2_g = wlf_reference_shift(c1_fit, c2_fit, T_REF, TG)
span = (min(log_a.values()), max(log_a.values()))
print(f"\nWLF fit of the shift factors: C1 = {c1_fit:.2f}, C2 = {c2_fit:.1f} K at T_ref = {T_REF - 273.15:.0f} degC")
print(f"   referred to T_g: C1_g = {c1_g:.2f}, C2_g = {c2_g:.1f} K   (universal: 17.44, 51.6 K)")
print(f"   Vogel temperature T_ref - C2 = {T_REF - c2_fit - 273.15:.0f} degC")
print(f"Master curve spans {4 + span[1] - span[0]:.1f} decades of reduced frequency from 4 measured decades.")

print("\nWhat this means:")
print("  - Cooling by 40 K slows every relaxation ~10^4-fold: the rubbery plateau and the glass transition")
print("    enter the rheometer window without changing the instrument.")
print("  - Shifts found by overlapping neighbours accumulate small errors; the WLF fit smooths them.")
print("  - TTS fails for blends, semicrystalline or thermorheologically complex materials (curves will not overlap).")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
for T, ws, g1, _g2, _b in isotherms:
    ax1.loglog(ws, g1, "o-", ms=3, color=plt.get_cmap("viridis")((T - temps[0]) / (temps[-1] - temps[0])))
ax1.set(xlabel=r"$\omega$ [rad/s]", ylabel="G' [Pa]", title="Measured isotherms (illustrative)")
shifted = [(T, ws, [g * b for g in g1]) for T, ws, g1, _g2, b in isotherms]
master_curve_chart(ax2, shifted, [10 ** log_a[k] for k in range(len(temps))], T_REF, ylabel=r"G' $b_T$ [Pa]")
wfine = np.logspace(-5, 8, 300)
ax2.loglog(wfine, [melt.storage_modulus(w) for w in wfine], "k-", lw=0.8, alpha=0.6)
ax2.set_title(f"Master curve at {T_REF - 273.15:.0f} °C")
for ax in (ax1, ax2):
    ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("master_curve.png", dpi=150)
print("\nSaved master_curve.png")
