"""Elementary Polymer Physics - Week 6 - Example 6: static light scattering and the Zimm plot.

The excess scattering of a dilute polymer solution obeys
    K c / R_theta = 1 / (M_w P(q)) + 2 A_2 c,     1/P(q) ~ 1 + q^2 R_g^2 / 3,
with K = 4 pi^2 n^2 (dn/dc)^2 / (N_A lambda^4) the optical constant and q = (4 pi n / lambda) sin(theta/2).
Measuring several concentrations at several angles and extrapolating both to zero (Zimm's double
extrapolation) gives three numbers from one experiment: M_w (common intercept), R_g (angular slope at
c = 0) and A_2 (concentration slope at q = 0). The data are *illustrative*: PS in toluene, He-Ne laser,
generated with the exact Debye P(q) plus 0.5 % noise. Saves zimm_plot.png.
Reading: R&C Section 1.7 and Chapter 5; Hiemenz & Lodge Chapter 8; Zimm, J. Chem. Phys. 16, 1093 (1948).

# requires: matplotlib
"""

import random

import matplotlib

matplotlib.use("Agg")

from polyphys import viz
from polyphys.characterization import debye, fit_zimm, optical_constant, scattering_vector

wavelength, n0, dndc = 632.8, 1.496, 0.108  # nm, toluene refractive index, PS dn/dc in toluene [mL/g]
Mw, Rg, A2 = 4.0e5, 26.0, 4.0e-4  # values used to generate the data [g/mol, nm, mol mL/g^2]
conc = [0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3]  # g/mL
angles = [30, 45, 60, 75, 90, 105, 120, 135, 150]
rng = random.Random(7)

K = optical_constant(n0, dndc, wavelength * 1e-7)  # mol cm^2 / g^2
data = []
for c in conc:
    row = []
    for a in angles:
        q = scattering_vector(a, wavelength, n0)
        kc_r = 1.0 / (Mw * debye(q**2 * Rg**2)) + 2.0 * A2 * c
        row.append(kc_r * (1.0 + rng.gauss(0.0, 0.005)))
    data.append(row)

print(
    f"Optical constant K = {K:.3e} mol cm^2/g^2;  q from {scattering_vector(30, wavelength, n0):.4f} to "
    f"{scattering_vector(150, wavelength, n0):.4f} 1/nm (q R_g up to {scattering_vector(150, wavelength, n0) * Rg:.2f})"
)
print(
    f"Rayleigh ratio at 90 deg, c = 2 mg/mL: R = {K * conc[-1] / data[-1][4]:.2e} 1/cm (toluene itself: ~1.4e-5 1/cm)\n"
)
print("K c / R_theta  [1e-6 mol/g]")
print(f"{'c [mg/mL]':>9}" + "".join(f"{a:>7d}" for a in angles))
for c, row in zip(conc, data):
    print(f"{c * 1e3:>9.1f}" + "".join(f"{v * 1e6:>7.3f}" for v in row))

mw_fit, rg_fit, a2_fit = fit_zimm(conc, angles, data, wavelength, n0)
print(f"\nZimm analysis:  M_w = {mw_fit / 1e3:.0f} kg/mol   R_g = {rg_fit:.1f} nm   A_2 = {a2_fit:.2e} mol mL/g^2")
print(f"(generated with M_w = {Mw / 1e3:.0f} kg/mol, R_g = {Rg} nm, A_2 = {A2:.1e})")
print("The linear 1 + q^2 R_g^2/3 slightly overestimates R_g when q R_g approaches 1 - restrict the angular")
print("range (or use the Guinier/Debye forms, Example 7) for large coils.")

# Zimm plot: K c / R vs sin^2(theta/2) + k c, with the two zero extrapolations
k = 200.0  # spreading constant [mL/g]
s2 = [scattering_vector(a, wavelength, n0) ** 2 / scattering_vector(180, wavelength, n0) ** 2 for a in angles]
with viz.style("paper"):
    fig, ax = viz.figure(width="onehalf", aspect=0.65)
    for c, row in zip(conc, data):
        ax.plot([x + k * c for x in s2], [v * 1e6 for v in row], "o-", ms=3, lw=0.6, color=viz.COLORS["blue"])
    for j in range(len(angles)):
        ax.plot([s2[j] + k * c for c in conc], [row[j] * 1e6 for row in data], "-", lw=0.4, color="grey")
    # extrapolated lines (from the fit parameters)
    q2max = scattering_vector(180, wavelength, n0) ** 2
    xs = [i / 50 for i in range(51)]
    ax.plot(
        xs,
        [(1 + x * q2max * rg_fit**2 / 3) / mw_fit * 1e6 for x in xs],
        "--",
        color=viz.COLORS["vermillion"],
        label=r"c = 0 (slope -> R$_g$)",
    )
    cc = [i * 2.5e-3 / 50 for i in range(51)]
    ax.plot(
        [k * c for c in cc],
        [(1 / mw_fit + 2 * a2_fit * c) * 1e6 for c in cc],
        "--",
        color=viz.COLORS["green"],
        label=r"$\theta$ = 0 (slope -> A$_2$)",
    )
    ax.plot(0, 1e6 / mw_fit, "ko", ms=4)
    ax.set(
        xlabel=rf"sin$^2(\theta/2)$ + {k:g} c",
        ylabel=r"K c / R$_\theta$  [10$^{-6}$ mol/g]",
        title="Zimm plot, PS in toluene (illustrative)",
    )
    ax.legend(loc="upper left")
    fig.savefig("zimm_plot.png", dpi=150)
print("Saved zimm_plot.png")
