"""Elementary Polymer Physics - Week 12 - Example 7: Maxwell and generalised Maxwell models - G', G'' and the crossover.

A Maxwell element (spring G in series with a dashpot eta = G tau) is the simplest viscoelastic liquid:
    G'(w) = G (w tau)^2 / (1 + (w tau)^2),     G''(w) = G w tau / (1 + (w tau)^2).
G' = G'' at w = 1/tau (the crossover), with G' ~ w^2 and G'' ~ w below it (terminal zone). A real melt has a
spectrum of relaxation times - a generalised Maxwell model (Prony series) G(t) = sum G_i exp(-t/tau_i) - whose
low-frequency crossover roughly marks the terminal relaxation time. Saves maxwell_moduli.png.
Reading: R&C Section 7.8 (Eq. 7.127-7.142); Ferry "Viscoelastic Properties of Polymers" Ch. 3; Macosko "Rheology" Ch. 3.

# requires: matplotlib
"""

import matplotlib.pyplot as plt

from polyphys import viz
from polyphys.viscoelasticity import GeneralizedMaxwell, Maxwell, cox_merz_viscosity

GP, GPP = "G' [Pa]", "G'' [Pa]"  # column headers

single = Maxwell(G=0.25e6, tau=10.0)  # PS-like plateau modulus and one relaxation time
print(f"Maxwell element: G = {single.G / 1e6:.2f} MPa, tau = {single.tau} s, eta = G tau = {single.viscosity:.2e} Pa s")
print(f"{'w [rad/s]':>10} {'w tau':>7} {GP:>10} {GPP:>10} {'tan d':>7}")
for w in [0.001, 0.01, 0.1, 1.0, 10.0]:
    print(
        f"{w:>10.3g} {w * single.tau:>7.2f} {single.storage_modulus(w):>10.4g} {single.loss_modulus(w):>10.4g} {single.tan_delta(w):>7.3f}"
    )
print("At w tau = 1: G' = G'' = G/2 (crossover). Terminal zone: G' ~ w^2, G'' ~ w; high w: G' -> G (solid-like).")

# Illustrative 7-mode spectrum of a polydisperse PS melt at 160 degC (about one mode per decade)
moduli = [6.0e5, 1.5e5, 7.0e4, 6.0e4, 5.5e4, 3.0e4, 6.0e3]  # [Pa]
times = [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]  # [s]
melt = GeneralizedMaxwell(moduli, times)
w_c = melt.crossover_frequency()
print(f"\nGeneralised Maxwell model ({len(moduli)} modes, illustrative PS melt):")
print(f"  zero-shear viscosity     eta_0 = sum G_i tau_i           = {melt.zero_shear_viscosity:.3e} Pa s")
print(f"  steady-state compliance  J_e^0 = sum G_i tau_i^2 / eta^2 = {melt.steady_state_compliance:.3e} 1/Pa")
print(f"  weight-average time      tau_w = eta_0 J_e^0             = {melt.terminal_time:.2f} s")
print(
    f"  terminal crossover       w_c = {w_c:.3f} rad/s  ->  1 / w_c = {1 / w_c:.2f} s, G_c = {melt.storage_modulus(w_c):.3g} Pa"
)
print("  (with a broad spectrum 1/w_c is shorter than tau_w and the longest mode, 10 s: the crossover is only a")
print("   quick, lower estimate of the terminal time - for a single Maxwell element all three coincide.)")

print(f"\n{'w [rad/s]':>10} {GP:>10} {GPP:>10} {'tan d':>7} {'|eta*| [Pa s]':>14}")
for w in [0.01, 0.1, 1.0, 10.0, 100.0, 1e3, 1e4]:
    print(
        f"{w:>10.3g} {melt.storage_modulus(w):>10.4g} {melt.loss_modulus(w):>10.4g} {melt.tan_delta(w):>7.3f}"
        f" {melt.complex_viscosity(w):>14.4g}"
    )
print(
    f"Cox-Merz: steady-shear viscosity at 10 1/s ~ |eta*(10 rad/s)| = {cox_merz_viscosity(melt, 10.0):.3g} Pa s (shear thinning)."
)
print("\nInterpretation: below w_c the melt flows (G'' > G', tan d > 1); above it the stored elastic energy dominates.")
print("The minimum of tan d in the plateau zone is where G_N^0 is read off (Example 1).")

with viz.style("paper"):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    w_grid = [10 ** (k / 10) for k in range(-40, 21)]
    viz.dynamic_moduli_chart(axes[0], single, w_grid)
    axes[0].set_title("single Maxwell element")
    w_grid = [10 ** (k / 10) for k in range(-30, 61)]
    viz.dynamic_moduli_chart(axes[1], melt, w_grid)
    axes[1].axvline(w_c, color="grey", lw=0.6, ls=":")
    axes[1].set_title("7-mode generalised Maxwell")
    viz.label_panels(axes, x=-0.2)
    fig.tight_layout()
    fig.savefig("maxwell_moduli.png", dpi=150)
print("Saved maxwell_moduli.png")
