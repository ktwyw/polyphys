"""Elementary Polymer Physics - Week 9 - Example 4: UCST phase diagram of PS/PMMA versus chain length.

With chi(T) = A + B/T and B > 0 the interaction weakens on heating: an upper critical solution
temperature (UCST). For PS/PMMA (Russell et al. 1990: chi = 0.028 + 3.9/T per monomer) the
athermal part A = 0.028 alone exceeds chi_c = 2/N for N > 71, so only oligomers ever mix; the
UCST rises steeply with N and disappears to infinity. Saves ucst_ps_pmma.png.
Reading: R&C Section 4.4 and Figure 4.8; Hiemenz & Lodge Section 7.6.

# requires: matplotlib
"""

import matplotlib.pyplot as plt

from polyphys.blends import critical_chi, critical_temperature, temperature_phase_diagram
from polyphys.polymers import CHI_PARAMETERS, POLYMERS

model = CHI_PARAMETERS[("PS", "PMMA")]
print(f"PS/PMMA: chi(T) = {model.A} + {model.B}/T  ({model.notes})\n")
print(f"{'N (monomers)':>12} {'M_PS [kg/mol]':>14} {'chi_c = 2/N':>12} {'T_c (UCST) [K]':>15}")
for n in [30, 40, 45, 50, 55, 60, 70, 100]:
    t_c = critical_temperature(n, n, model.A, model.B)
    t_text = f"{t_c:>15.0f}" if t_c else f"{'never miscible':>15}"
    print(f"{n:>12} {n * POLYMERS['PS'].monomer_mass / 1e3:>14.1f} {critical_chi(n, n):>12.4f} {t_text}")
print("\nchi_c must exceed A = 0.028 for a UCST to exist at all, i.e. N < 2/0.028 = 71: PS/PMMA mixes only")
print("as oligomers of a few kg/mol. Commercial grades (N ~ 1000-3000) are immiscible at every temperature.")

temps = [200 + 10 * i for i in range(51)]  # 200-700 K grid
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for n, color in zip((40, 50, 55), ("tab:blue", "tab:orange", "tab:green")):
    rows = temperature_phase_diagram(n, n, model.A, model.B, temps)
    if not rows:
        continue
    t_c = critical_temperature(n, n, model.A, model.B)
    lo = [(r[1], r[0]) for r in rows]
    hi = [(r[2], r[0]) for r in rows]
    xs = [p for p, _ in lo[::-1]] + [0.5] + [p for p, _ in hi]
    ys = [t for _, t in lo[::-1]] + [t_c] + [t for _, t in hi]
    ax.plot(xs, ys, color=color, label=f"binodal N = {n} (T_c = {t_c:.0f} K)")
    xs_s = [r[3] for r in rows[::-1]] + [0.5] + [r[4] for r in rows]
    ys_s = [r[0] for r in rows[::-1]] + [t_c] + [r[0] for r in rows]
    ax.plot(xs_s, ys_s, "--", color=color, lw=0.9)
    print(f"N = {n}: T_c = {t_c:.0f} K; at {rows[0][0]} K coexisting phi_PS = {rows[0][1]:.3f} and {rows[0][2]:.3f}")
ax.set(xlabel="volume fraction of PS", ylabel="T [K]", xlim=(0, 1), title="PS/PMMA oligomer blends (UCST)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("ucst_ps_pmma.png", dpi=130)
print("Saved ucst_ps_pmma.png  (solid: binodal, dashed: spinodal; two-phase region below each curve)")
