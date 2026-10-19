"""Example 28 - Rubber elasticity in uniaxial tension: affine, phantom, Mooney-Rivlin, finite extensibility.

A crosslinked rubber with strands of molar mass M_x stores free energy entropically. The affine
network gives the neo-Hookean law sigma_eng = G (lambda - lambda^-2) with G = rho R T / M_x; letting
the junctions fluctuate (phantom network, functionality f) lowers G by (1 - 2/f). Real rubbers
fall between the two and soften with strain, captured empirically by Mooney-Rivlin,
sigma* = sigma / (lambda - lambda^-2) = 2 C_1 + 2 C_2 / lambda. At large strain the strands approach
full extension (lambda_max ~ sqrt N) and the stress turns sharply up (inverse-Langevin models).
Saves rubber_stress_strain.png.

Reading: R&C Sections 7.1-7.4; Treloar, "The Physics of Rubber Elasticity", 3rd ed. (1975).
# requires: matplotlib
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polyphys.polymers import POLYMERS
from polyphys.rubber import (
    finite_extensibility_stress,
    fit_mooney_rivlin,
    maximum_stretch,
    modulus_from_mx,
    mooney_reduced_stress,
    mooney_rivlin_stress,
    uniaxial_stress,
    youngs_modulus,
)
from polyphys.viz import COLORS

T, rho, Mx = 298.15, 0.91, 5000.0  # K, g/cm^3 (natural rubber at room temperature), g/mol
pi_ = POLYMERS["PI"]
N = Mx / pi_.kuhn_mass  # Kuhn monomers per strand
G_aff = modulus_from_mx(rho, Mx, T)
G_ph = modulus_from_mx(rho, Mx, T, phantom_f=4)
print(f"Natural-rubber-like network: M_x = {Mx:.0f} g/mol, N = {N:.1f} Kuhn monomers per strand")
print(f"  affine  G = {G_aff / 1e6:.3f} MPa (E = {youngs_modulus(G_aff) / 1e6:.2f} MPa)")
print(f"  phantom G = {G_ph / 1e6:.3f} MPa (f = 4)")
print(f"  finite extensibility: lambda_max = sqrt(N) = {maximum_stretch(N):.2f}\n")

# Illustrative tensile data, generated from Mooney-Rivlin with 2C1 = 0.24 MPa, 2C2 = 0.14 MPa (+-1 % noise)
lam_data = [1.2, 1.4, 1.6, 1.8, 2.0, 2.3, 2.6, 3.0]
noise = [0.01, -0.008, 0.005, -0.01, 0.007, -0.004, 0.009, -0.006]
sig_data = [mooney_rivlin_stress(lam, 0.12e6, 0.07e6) * (1 + e) for lam, e in zip(lam_data, noise)]
C1, C2 = fit_mooney_rivlin(lam_data, sig_data)
print(f"Mooney-Rivlin fit to the (illustrative) data: 2 C_1 = {2 * C1 / 1e6:.3f} MPa, 2 C_2 = {2 * C2 / 1e6:.3f} MPa")
print(
    f"  small-strain shear modulus G = 2(C_1 + C_2) = {2 * (C1 + C2) / 1e6:.3f} MPa;  2 C_1 sits close to the phantom G\n"
)

print(
    f"{'lambda':>7} {'affine':>8} {'phantom':>8} {'Mooney-R':>9} {'Langevin':>9} {'data':>8}   engineering stress [MPa]"
)
lam_table = [1.2, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 6.4]
for lam in lam_table:
    data = next((s for l_, s in zip(lam_data, sig_data) if abs(l_ - lam) < 1e-9), None)
    row = (
        f"{lam:>7.1f} {uniaxial_stress(lam, G_aff) / 1e6:>8.3f} {uniaxial_stress(lam, G_ph) / 1e6:>8.3f} "
        f"{mooney_rivlin_stress(lam, C1, C2) / 1e6:>9.3f} {finite_extensibility_stress(lam, G_aff, N) / 1e6:>9.3f}"
    )
    print(row + (f" {data / 1e6:>8.3f}" if data else f" {'':>8}"))

print("\nWhat this means: below lambda ~ 3 the data lie between the phantom and affine curves and soften")
print("(C_2 > 0) as junction fluctuations grow with strain; the network theory with f = 4 gives the")
print("right magnitude from M_x alone. Near lambda_max the Langevin stress diverges - the steep upturn")
print("seen before rupture (in natural rubber strain-induced crystallisation adds to it).")

# ---- figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
lams = [1.0 + 0.02 * i for i in range(1, 271)]  # up to 6.4
lams = [lam for lam in lams if lam < 0.985 * maximum_stretch(N)]
curves = [
    ("affine", [uniaxial_stress(lam, G_aff) for lam in lams], COLORS["blue"], "-"),
    ("phantom (f = 4)", [uniaxial_stress(lam, G_ph) for lam in lams], COLORS["green"], "-"),
    ("Mooney-Rivlin fit", [mooney_rivlin_stress(lam, C1, C2) for lam in lams], COLORS["orange"], "--"),
    ("finite extensibility", [finite_extensibility_stress(lam, G_aff, N) for lam in lams], COLORS["vermillion"], "-"),
]
for label, sig, color, ls in curves:
    ax1.plot(lams, [s / 1e6 for s in sig], ls, color=color, label=label)
    ax2.plot(
        [1 / lam for lam in lams], [mooney_reduced_stress(lam, s) / 1e6 for lam, s in zip(lams, sig)], ls, color=color
    )
ax1.plot(lam_data, [s / 1e6 for s in sig_data], "ko", ms=4, label="data (illustrative)")
ax2.plot(
    [1 / lam for lam in lam_data],
    [mooney_reduced_stress(lam, s) / 1e6 for lam, s in zip(lam_data, sig_data)],
    "ko",
    ms=4,
)
ax1.set(xlabel=r"stretch ratio $\lambda$", ylabel="engineering stress [MPa]", ylim=(0, 4), xlim=(1, 6.6))
ax1.legend(fontsize=8)
ax2.set(
    xlabel=r"$1/\lambda$", ylabel=r"reduced stress $\sigma/(\lambda-\lambda^{-2})$ [MPa]", xlim=(0, 1), ylim=(0, 1.0)
)
ax2.set_title("Mooney plot", fontsize=10)
ax1.set_title(f"M_x = {Mx:.0f} g/mol, N = {N:.0f}", fontsize=10)
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("rubber_stress_strain.png", dpi=150)
print("\nSaved rubber_stress_strain.png")
