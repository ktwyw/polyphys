"""Elementary Polymer Physics - Week 10 - Example 12: comparing rubber-elasticity models (figure).

One network (M_x = 5 kg/mol natural rubber, nu = 1.1e26 strands/m^3, N ~ 44 Kuhn monomers per strand) seen
through five models: affine and phantom neo-Hookean, Mooney-Rivlin, the inverse-Langevin three-chain model and
Gent. Panel (a) shows engineering stress versus stretch, panel (b) the Mooney plot sigma* = sigma/(lambda - lambda^-2)
against 1/lambda, where the neo-Hookean models are horizontal lines, Mooney-Rivlin is a sloped line and
finite extensibility appears as an upturn at small 1/lambda. Saves rubber_models.png.
Reading: R&C Sections 7.1-7.5 (Figures 7.5, 7.11); Treloar Ch. 6 and 10; Boyce & Arruda, Rubber Chem. Technol. 2000.

# requires: numpy, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np

from polyphys.polymers import get_polymer
from polyphys.rubber import (
    finite_extensibility_stress,
    maximum_stretch,
    modulus_from_mx,
    mooney_reduced_stress,
    mooney_rivlin_stress,
    uniaxial_stress,
)

rho, T, mx = 0.92, 298.15, 5000.0
n_kuhn = mx / get_polymer("PI").kuhn_mass
lam_max = maximum_stretch(n_kuhn)
g_aff = modulus_from_mx(rho, mx, T)
g_ph = modulus_from_mx(rho, mx, T, phantom_f=4)
c1, c2 = 0.35 * g_aff, 0.15 * g_aff  # Mooney-Rivlin constants with 2 (C_1 + C_2) = G_affine (illustrative split)
jm = lam_max**2 + 2.0 / lam_max - 3.0


def gent(lam: float) -> float:
    return g_aff * (lam - lam**-2) * jm / (jm - (lam**2 + 2.0 / lam) + 3.0)


models = {
    "affine neo-Hookean": lambda lam: uniaxial_stress(lam, g_aff),
    "phantom neo-Hookean (f = 4)": lambda lam: uniaxial_stress(lam, g_ph),
    "Mooney-Rivlin": lambda lam: mooney_rivlin_stress(lam, c1, c2),
    f"3-chain inverse Langevin (N = {n_kuhn:.0f})": lambda lam: finite_extensibility_stress(lam, g_aff, n_kuhn),
    "Gent (same lambda_max)": gent,
}
print(f"Network: M_x = {mx:.0f} g/mol, N = {n_kuhn:.1f} Kuhn monomers, lambda_max = {lam_max:.2f}")
print(
    f"G affine = {g_aff / 1e6:.3f} MPa, G phantom = {g_ph / 1e6:.3f} MPa, C_1 = {c1 / 1e6:.3f}, C_2 = {c2 / 1e6:.3f} MPa\n"
)
stretch_table = (1.5, 2.0, 3.0, 4.0, 5.0, 6.0)
print(f"{'model':<36}" + "".join(f"{f'lam={lam}':>9}" for lam in stretch_table) + "   [MPa]")
for name, fn in models.items():
    print(f"{name:<36}" + "".join(f"{fn(lam) / 1e6:>9.3f}" for lam in stretch_table))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.3))
lams = np.linspace(1.01, 0.97 * lam_max, 300)
styles = ["-", "--", "-.", "-", ":"]
for (name, fn), ls in zip(models.items(), styles):
    s = np.array([fn(lam) for lam in lams])
    ax1.plot(lams, s / 1e6, ls, label=name)
    ax2.plot(1.0 / lams, [mooney_reduced_stress(lam, si) / 1e6 for lam, si in zip(lams, s)], ls, label=name)
ax1.axvline(lam_max, color="grey", lw=0.8)
ax1.text(lam_max, 0.3, r" $\lambda_{max} = \sqrt{N}$", fontsize=8, color="grey")
ax1.set(xlabel=r"stretch ratio $\lambda$", ylabel="engineering stress [MPa]", ylim=(0, 5), xlim=(1, lam_max + 0.5))
ax1.set_title("(a) uniaxial tension", fontsize=10)
ax1.legend(fontsize=7, loc="upper left")
ax2.set(
    xlabel=r"$1/\lambda$", ylabel=r"$\sigma^* = \sigma / (\lambda - \lambda^{-2})$ [MPa]", xlim=(0, 1), ylim=(0, 1.2)
)
ax2.set_title("(b) Mooney plot", fontsize=10)
for ax in (ax1, ax2):
    ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("rubber_models.png", dpi=150)
print("\nSaved rubber_models.png")
print("Below lambda ~ 1.5 the models agree within ~10 %, apart from the factor 2 between affine and phantom. Real NR")
print("follows Mooney-Rivlin at moderate stretch (the sloped line in b) and the finite-extensibility upturn")
print("near lambda_max; no single classical model captures both - which motivated the tube and slip-link models.")
