"""Example 49 - Form factors of a Gaussian coil, a sphere and a rod; Guinier and Kratky plots.

The scattered intensity of dilute particles is I(q) ~ P(q), the form factor. At small q every
shape gives the Guinier law P ~ exp(-q^2 R_g^2/3), so R_g can be measured without knowing the
shape. At larger q the shape shows: a Gaussian coil decays as q^-2 (Debye function), a thin rod as
q^-1, a compact sphere as q^-4 with oscillations. The Kratky plot (q R_g)^2 P(q) makes this obvious:
a plateau for coils, a peak for compact (folded) objects, a rising line for rods. We compare the
three at the same R_g = 10 nm and fit a Guinier law to synthetic coil data. Saves form_factors.png.

Reading: R&C Section 2.8 (radius of gyration, scattering); Higgins & Benoit, "Polymers and Neutron Scattering".
# requires: numpy, matplotlib
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polyphys.scattering import (
    debye_form_factor,
    fit_guinier,
    guinier,
    rod_form_factor,
    rod_radius_of_gyration,
    sphere_form_factor,
    sphere_radius_of_gyration,
)
from polyphys.solvers import linear_fit

RG = 10.0  # nm, the same radius of gyration for all three objects
R_SPHERE = RG / math.sqrt(0.6)  # homogeneous sphere radius
L_ROD = RG * math.sqrt(12.0)  # thin rod length
print(f"Same R_g = {RG} nm for: Gaussian coil, sphere of radius {R_SPHERE:.2f} nm, rod of length {L_ROD:.2f} nm")
print(
    f"   check: R_g(sphere) = {sphere_radius_of_gyration(R_SPHERE):.2f} nm, R_g(rod) = {rod_radius_of_gyration(L_ROD):.2f} nm\n"
)

shapes = {
    "coil": lambda q: debye_form_factor(q, RG),
    "sphere": lambda q: sphere_form_factor(q, R_SPHERE),
    "rod": lambda q: rod_form_factor(q, L_ROD),
}

print(f"{'q R_g':>6} {'Guinier':>9} {'coil':>9} {'sphere':>9} {'rod':>9}")
for x in (0.1, 0.3, 0.5, 1.0, 1.3, 2.0, 3.0, 5.0, 10.0, 20.0):
    q = x / RG
    print(f"{x:>6.1f} {guinier(q, RG):>9.4f} " + " ".join(f"{f(q):>9.4f}" for f in shapes.values()))
print("   Below q R_g ~ 1 all shapes follow Guinier within a few per cent; above it they separate.")

print("\nHigh-q power laws, d ln P / d ln q between q R_g = 20 and 40:")
for name, f in shapes.items():
    q1, q2 = 20.0 / RG, 40.0 / RG
    if name == "sphere":  # average over the oscillations
        qs = np.linspace(q1, q2, 400)
        p1 = np.mean([f(q) for q in qs[:50]])
        p2 = np.mean([f(q) for q in qs[-50:]])
        q1, q2 = float(np.mean(qs[:50])), float(np.mean(qs[-50:]))
    else:
        p1, p2 = f(q1), f(q2)
    slope = math.log(p2 / p1) / math.log(q2 / q1)
    print(f"   {name:<7} slope = {slope:+.2f}")
print("   (theory: coil -2, rod -1, sphere -4 (Porod))")

# Guinier and Zimm fits to synthetic coil data with 0.3 % noise (a good SAXS/SANS measurement)
rng = np.random.default_rng(49)
print("\nR_g from synthetic coil data (true 10 nm, 0.3 % noise, 25 points), fitted up to a maximum q R_g:")
print(f"{'max q R_g':>10} {'Guinier ln I vs q^2':>20} {'Zimm 1/I vs q^2':>16}")
for top in (0.5, 1.0, 1.5, 2.0, 3.0):
    q_data = np.linspace(0.05, top, 25) / RG
    i_data = 1000.0 * np.array([debye_form_factor(q, RG) for q in q_data]) * (1 + 0.003 * rng.standard_normal(25))
    rg_guinier = fit_guinier(list(q_data), list(i_data))[1]
    slope, intercept, _ = linear_fit(list(q_data**2), list(1.0 / i_data))
    rg_zimm = math.sqrt(3.0 * slope / intercept)
    print(f"{top:>10.1f} {rg_guinier:>20.2f} {rg_zimm:>16.2f}")
print("   Both are truncated expansions of the Debye function: Guinier drifts low and Zimm high as the range grows.")
print("   For coils keep q R_g below ~1; at very small q R_g the noise dominates (the curve barely changes).")

print("\nWhat this means:")
print("  - Low-angle scattering measures R_g model-free; the shape is read from the slope at q R_g > 2.")
print("  - Kratky plot: coil -> plateau at 2, compact sphere -> peak then decay, rod -> linear rise.")
print("  - Denatured proteins plateau like coils; folded proteins peak like spheres.")

qr = np.logspace(-1, 1.7, 300)
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.2))
for name, f in shapes.items():
    p = np.array([f(x / RG) for x in qr])
    ax1.loglog(qr, p, label=name)
    ax2.plot(qr, qr**2 * p, label=name)
ax1.loglog(qr[qr < 2.5], [guinier(x / RG, RG) for x in qr[qr < 2.5]], "k:", lw=1, label="Guinier")
ax1.set(xlabel=r"$q R_g$", ylabel="P(q)", ylim=(1e-5, 1.5), title=f"Form factors, same $R_g$ = {RG:.0f} nm")
ax2.set(xlabel=r"$q R_g$", ylabel=r"$(q R_g)^2 P(q)$", xlim=(0, 15), ylim=(0, 5), title="Kratky representation")
ax2.axhline(2.0, color="grey", ls=":", lw=1)
for ax in (ax1, ax2):
    ax.legend()
    ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("form_factors.png", dpi=150)
print("\nSaved form_factors.png")
