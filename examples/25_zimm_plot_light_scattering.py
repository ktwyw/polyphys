"""Example 25 - Static light scattering: a Zimm plot gives M_w, R_g and A_2 from one data set.

The excess Rayleigh ratio of a dilute solution obeys K c / R_theta = 1/(M_w P(q)) + 2 A_2 c, with the
optical constant K = 4 pi^2 n^2 (dn/dc)^2 / (N_A lambda^4) and 1/P(q) ~ 1 + q^2 R_g^2 / 3 at small q.
Zimm's construction plots K c / R against sin^2(theta/2) + k c and extrapolates twice: to zero angle
(slope in c gives A_2) and to zero concentration (slope in q^2 gives R_g); both share the intercept 1/M_w.
Synthetic data for polystyrene in toluene (He-Ne laser) are generated with the exact Debye function
plus 0.5 % noise. Saves zimm_plot.png.

Reading: Hiemenz & Lodge Chapter 8; Zimm, J. Chem. Phys. 16, 1093 (1948).
# requires: matplotlib
"""

import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polyphys._solvers import linear_fit
from polyphys.characterization import debye, fit_zimm, optical_constant, scattering_vector
from polyphys.viz import CYCLE

wavelength, n0, dndc = 632.8, 1.496, 0.110  # nm, toluene refractive index, PS dn/dc [mL/g]
Mw_true, Rg_true, A2_true = 5.0e5, 30.0, 3.5e-4  # g/mol, nm, mol mL/g^2 (illustrative)
K = optical_constant(n0, dndc, wavelength * 1e-7)  # mol cm^2/g^2
angles = [30, 45, 60, 75, 90, 105, 120, 135, 150]  # degrees
concs = [0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3]  # g/mL

rng = random.Random(7)
data = []  # data[i][j] = K c_i / R(theta_j) [mol/g]
for c in concs:
    row = []
    for a in angles:
        q = scattering_vector(a, wavelength, n0)
        kcr = 1.0 / (Mw_true * debye((q * Rg_true) ** 2)) + 2.0 * A2_true * c
        row.append(kcr * (1.0 + 0.005 * rng.gauss(0.0, 1.0)))
    data.append(row)

print(
    f"Optical constant K = {K:.3e} mol cm^2/g^2;  q from {scattering_vector(30, wavelength, n0):.4f} to "
    f"{scattering_vector(150, wavelength, n0):.4f} 1/nm (q R_g up to {scattering_vector(150, wavelength, n0) * Rg_true:.2f})"
)
print("\nSynthetic data: K c / R_theta [1e-6 mol/g]  (and R_theta [1e-5 1/cm] at the highest c)")
print(f"{'c [mg/mL]':>10}" + "".join(f"{a:>7}" for a in angles))
for c, row in zip(concs, data):
    print(f"{c * 1e3:>10.1f}" + "".join(f"{v * 1e6:>7.3f}" for v in row))
print(f"{'R_theta':>10}" + "".join(f"{K * concs[-1] / v * 1e5:>7.2f}" for v in data[-1]))

Mw, Rg, A2 = fit_zimm(concs, angles, data, wavelength, n0)
print(f"\n{'':<22} {'M_w [g/mol]':>12} {'R_g [nm]':>9} {'A_2 [mol mL/g^2]':>17}")
print(f"{'Zimm analysis':<22} {Mw:>12,.0f} {Rg:>9.1f} {A2:>17.2e}")
print(f"{'values used':<22} {Mw_true:>12,.0f} {Rg_true:>9.1f} {A2_true:>17.2e}")
print("\nWhat this means: one experiment yields the weight-average molar mass, the z-average radius of")
print("gyration and the second virial coefficient. R_g comes out a few per cent high because 1/P(q) of a")
print("Gaussian coil curves upward (towards q^2 R_g^2 / 2) at q R_g ~ 0.9; restricting the fit to low angles")
print(
    "or using a Berry plot (sqrt(K c / R) vs q^2) reduces this bias. A_2 M_w c ~ 0.35 at 2 mg/mL: non-ideality is far from negligible."
)

# ---- the Zimm plot
k = 200.0  # mL/g, stretch factor for the concentration axis
s2 = [math.sin(math.radians(a) / 2) ** 2 for a in angles]
fig, ax = plt.subplots(figsize=(7, 4.8))
for i, (c, row) in enumerate(zip(concs, data)):
    xs = [s + k * c for s in s2]
    ax.plot(xs, [v * 1e6 for v in row], "o", color=CYCLE[i % len(CYCLE)], ms=4, label=f"c = {c * 1e3:.1f} mg/mL")
    slope, icpt, _ = linear_fit(s2, row)
    ax.plot([k * c, xs[-1]], [icpt * 1e6, (icpt + slope * s2[-1]) * 1e6], "-", color=CYCLE[i % len(CYCLE)], lw=0.8)
# extrapolations to c = 0 (one point per angle) and theta = 0 (one point per concentration)
zero_c = [linear_fit(concs, [row[j] for row in data])[1] for j in range(len(angles))]
zero_q = [linear_fit(s2, row)[1] for row in data]
ax.plot(s2, [v * 1e6 for v in zero_c], "s", mfc="white", color="k", ms=5, label="extrapolated c = 0")
ax.plot(
    [k * c for c in concs],
    [v * 1e6 for v in zero_q],
    "D",
    mfc="white",
    color="k",
    ms=5,
    label=r"extrapolated $\theta$ = 0",
)
for xs, ys in ((s2, zero_c), ([k * c for c in concs], zero_q)):
    sl, ic, _ = linear_fit(xs, ys)
    ax.plot([0, max(xs)], [ic * 1e6, (ic + sl * max(xs)) * 1e6], "k--", lw=1)
ax.plot(0, 1e6 / Mw, "k*", ms=10)
ax.set_xlim(left=-0.02)
ax.set_xlabel(r"$\sin^2(\theta/2) + k c$   ($k$ = 200 mL/g)")
ax.set_ylabel(r"$K c / R_\theta$  [$10^{-6}$ mol/g]")
ax.set_title(f"Zimm plot: M_w = {Mw / 1e3:.0f} kg/mol, R_g = {Rg:.1f} nm, A_2 = {A2:.2e} mol mL/g$^2$", fontsize=9)
ax.legend(fontsize=7, loc="upper left")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("zimm_plot.png", dpi=150)
print("\nSaved zimm_plot.png")
