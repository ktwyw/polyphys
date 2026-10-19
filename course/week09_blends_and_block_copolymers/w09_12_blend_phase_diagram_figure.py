"""Elementary Polymer Physics - Week 9 - Example 12: a complete blend phase diagram (figure).

Two views of the same Flory-Huggins physics for asymmetric blends:
  (a) chi versus phi for N_A = 200, N_B = 1000, with the stable, metastable (between binodal and
      spinodal) and unstable (inside the spinodal) regions shaded;
  (b) temperature versus composition for a PS/PVME-like LCST blend, chi(T) = 0.103 - 43/T: the blend
      is miscible at room temperature and phase separates on heating above ~424 K.
Saves blend_phase_diagram_full.png.
Reading: R&C Sections 4.4-4.6 (Figures 4.8-4.12); Hiemenz & Lodge Section 7.6.

# requires: numpy, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np

from polyphys.blends import (
    blend_binodal,
    blend_spinodal,
    critical_chi,
    critical_composition,
    critical_temperature,
    decomposition_mechanism,
)
from polyphys.polymers import CHI_PARAMETERS


def branches(n_a: float, n_b: float, chis: np.ndarray) -> tuple[np.ndarray, ...]:
    """Binodal and spinodal compositions (lo, hi) for each chi above the critical point."""
    rows = [(blend_binodal(n_a, n_b, c), blend_spinodal(n_a, n_b, c)) for c in chis]
    b_lo = np.array([r[0][0] for r in rows])
    b_hi = np.array([r[0][1] for r in rows])
    s_lo = np.array([r[1][0] for r in rows])
    s_hi = np.array([r[1][1] for r in rows])
    return b_lo, b_hi, s_lo, s_hi


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4))

# (a) chi - phi plane
n_a, n_b = 200, 1000
chi_c, phi_c = critical_chi(n_a, n_b), critical_composition(n_a, n_b)
chis = chi_c * (1.0 + np.linspace(0.0, 1.0, 60)[1:] ** 2 * 2.0)  # dense near the critical point
b_lo, b_hi, s_lo, s_hi = branches(n_a, n_b, chis)
y = np.concatenate([[chi_c], chis])
ax1.fill_betweenx(y, np.r_[phi_c, b_lo], np.r_[phi_c, b_hi], color="#56B4E9", alpha=0.35, label="metastable")
ax1.fill_betweenx(y, np.r_[phi_c, s_lo], np.r_[phi_c, s_hi], color="#D55E00", alpha=0.35, label="unstable")
ax1.plot(np.r_[b_lo[::-1], phi_c, b_hi], np.r_[chis[::-1], chi_c, chis], color="#0072B2", label="binodal")
ax1.plot(np.r_[s_lo[::-1], phi_c, s_hi], np.r_[chis[::-1], chi_c, chis], "--", color="#D55E00", label="spinodal")
ax1.plot(phi_c, chi_c, "ko", ms=4)
ax1.set(xlabel="volume fraction of A (N_A = 200)", ylabel=r"$\chi$", xlim=(0, 1), ylim=(0, chis[-1]))
ax1.set_title(f"(a) N_A = {n_a}, N_B = {n_b}: critical point ({phi_c:.2f}, {chi_c:.4f})", fontsize=9)
ax1.text(0.85, chi_c * 0.5, "stable (one phase)", ha="center", fontsize=8)
ax1.legend(loc="upper right", fontsize=7)
print(f"(a) N_A = {n_a}, N_B = {n_b}: phi_c = {phi_c:.3f}, chi_c = {chi_c:.5f}")

# (b) temperature - phi plane, LCST
model = CHI_PARAMETERS[("PS", "PVME")]
n_ps, n_pvme = 1000, 1500
t_c = critical_temperature(n_ps, n_pvme, model.A, model.B)
phi_c = critical_composition(n_ps, n_pvme)
temps = t_c + np.linspace(0.0, 1.0, 60)[1:] ** 2 * 16.0
b_lo, b_hi, s_lo, s_hi = branches(n_ps, n_pvme, model.A + model.B / temps)
ax2.fill_betweenx(np.r_[t_c, temps], np.r_[phi_c, b_lo], np.r_[phi_c, b_hi], color="#56B4E9", alpha=0.35)
ax2.fill_betweenx(np.r_[t_c, temps], np.r_[phi_c, s_lo], np.r_[phi_c, s_hi], color="#D55E00", alpha=0.35)
ax2.plot(np.r_[b_lo[::-1], phi_c, b_hi], np.r_[temps[::-1], t_c, temps], color="#0072B2", label="binodal (cloud point)")
ax2.plot(np.r_[s_lo[::-1], phi_c, s_hi], np.r_[temps[::-1], t_c, temps], "--", color="#D55E00", label="spinodal")
ax2.plot(phi_c, t_c, "ko", ms=4)
print(f"(b) PS/PVME-like LCST blend, N_PS = {n_ps}, N_PVME = {n_pvme}: LCST T_c = {t_c:.1f} K at phi_PS = {phi_c:.3f}")
print("    Quench (temperature jump) experiments marked on the figure:")
print(f"    {'phi_PS':>7} {'T [K]':>6} {'chi':>9}  mechanism")
for phi, t, marker in ((0.50, 430.0, "s"), (0.12, 430.0, "^"), (0.12, 415.0, "o")):
    chi = model.chi(t)
    mech = decomposition_mechanism(phi, n_ps, n_pvme, chi)
    print(f"    {phi:>7.2f} {t:>6.0f} {chi:>9.5f}  {mech}")
    ax2.plot(
        phi, t, marker, color="black", ms=6, mfc="white", label=f"jump to {t:.0f} K, phi = {phi}: {mech.split()[0]}"
    )
ax2.set(xlabel="volume fraction of PS", ylabel="T [K]", xlim=(0, 1), ylim=(t_c - 14, temps[-1]))
ax2.set_title("(b) PS/PVME-like LCST blend: demixes on heating", fontsize=9)
ax2.text(0.5, t_c - 6, "miscible", ha="center", fontsize=8)
ax2.legend(loc="upper right", fontsize=6.5)
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("blend_phase_diagram_full.png", dpi=150)
print("Saved blend_phase_diagram_full.png")
print("Panel (a) is drawn with chi increasing upwards (for a UCST blend cooling moves you up); in (b) the")
print("LCST blend phase separates when heated. The critical points lie at phi_A = 0.69 in (a) and phi_PS = 0.55")
print("in (b): the shorter component is the majority at the critical composition. At 430 K, only 6 K above")
print("T_c, the metastable window on the PS-poor side is already wide: a 12 % PS blend must nucleate.")
