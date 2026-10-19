"""Elementary Polymer Physics - Week 1 - Example 6: shapes of molar-mass distributions.

Two model distributions are used to fit experimental (GPC) data: the Schulz-Zimm (gamma)
distribution, w(M) ~ M^k exp(-k M / M_n) with D = 1 + 1/k (k = 1 is the Flory distribution),
and the log-normal distribution with sigma^2 = ln D. Plotted on a logarithmic M axis the
weight distribution is nearly symmetric, which is why GPC traces look bell-shaped.
Saves distribution_shapes.png.
Reading: R&C Chapter 1 (molar mass distributions); Hiemenz & Lodge Section 1.7.

# requires: matplotlib
"""

import matplotlib.pyplot as plt

from polyphys.molar_mass import log_normal, poisson, schulz_zimm
from polyphys.viz import distribution_chart

mn = 50_000.0  # g/mol, the same number average for every curve
cases = [
    ("Schulz-Zimm k = 1 (Flory, D = 2)", schulz_zimm(mn, k=1.0)),
    ("Schulz-Zimm k = 4 (D = 1.25)", schulz_zimm(mn, k=4.0)),
    ("Schulz-Zimm k = 20 (D = 1.05)", schulz_zimm(mn, k=20.0)),
    ("log-normal D = 2", log_normal(2.0 * mn, 2.0)),
    ("Poisson X_n = 500", poisson(499.0, mn / 500.0)),
]

print(f"{'distribution':<34} {'M_n [g/mol]':>12} {'M_w [g/mol]':>12} {'M_z [g/mol]':>12} {'D':>6} {'M_z/M_w':>8}")
for label, d in cases:
    print(f"{label:<34} {d.Mn:>12,.0f} {d.Mw:>12,.0f} {d.Mz:>12,.0f} {d.dispersity:>6.3f} {d.Mz / d.Mw:>8.3f}")
print("\nFor Schulz-Zimm: M_n : M_w : M_z = 1 : (k+1)/k : (k+2)/k, so M_z/M_w = (k+2)/(k+1).")
print("The Flory (k = 1) and the log-normal with the same D = 2 have the same M_n and M_w but")
print("different M_z and different shapes: averages alone do not fix a distribution.")

fig, ax = plt.subplots(figsize=(7, 4.5))
for label, d in cases:
    distribution_chart(ax, d, label=label)  # weight fraction per ln M versus M (log axis)
ax.axvline(mn, color="grey", ls=":", lw=1)
ax.text(mn, ax.get_ylim()[1] * 0.95, " M_n", va="top", color="grey")
ax.set(title="Weight distributions with the same M_n", xlim=(3e3, 1e6))
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("distribution_shapes.png", dpi=130)
print("Saved distribution_shapes.png")
