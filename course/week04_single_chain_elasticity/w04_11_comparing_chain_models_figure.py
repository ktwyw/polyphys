"""Elementary Polymer Physics - Week 4 - Example 11: Gaussian, freely jointed and worm-like chains side by side.

The three single-chain models agree at small extension (all are linear entropic springs with the
same spring constant 3 k T / (N b^2) when the WLC has l_p = b / 2) but differ in how they approach
full extension: the Gaussian force never diverges, the FJC slack decays as k T / (f b) and the WLC
slack as (k T / (4 f l_p))^(1/2). The figure compares the curves; the table locates where they part.
Saves force_extension_models.png. Reading: R&C Sections 2.6-2.7; Hiemenz & Lodge Section 7.6.

# requires: matplotlib
"""

import matplotlib

matplotlib.use("Agg")

from polyphys import viz
from polyphys.constants import K_B
from polyphys.single_chain import fjc_force, gaussian_force, wlc_force

T = 300.0
N, b = 100, 1.0  # 100 Kuhn monomers of 1 nm -> contour length 100 nm
L, lp = N * b, b / 2.0  # equivalent worm-like chain: same contour length, l_p = b / 2
kT_over_b = K_B * T / (b * 1e-9) * 1e12  # pN
print(f"N = {N} Kuhn monomers, b = {b} nm (WLC: L = {L:.0f} nm, l_p = {lp} nm), T = {T:.0f} K")
print(f"Force scale k T / b = {kT_over_b:.2f} pN\n")

print(f"{'x/R_max':>8} {'Gaussian [pN]':>14} {'FJC [pN]':>9} {'WLC [pN]':>9} {'FJC/Gauss':>10} {'WLC/FJC':>8}")
for frac in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98):
    x = frac * N * b
    fg = gaussian_force(x, N, b, T) * 1e12
    ff = fjc_force(x, N, b, T) * 1e12
    fw = wlc_force(x, L, lp, T) * 1e12
    print(f"{frac:>8.2f} {fg:>14.3f} {ff:>9.3f} {fw:>9.3f} {ff / fg:>10.2f} {fw / ff:>8.2f}")

print("\nBelow ~10 % extension the three models agree within 5 %: any flexible chain is a Gaussian")
print("spring there (the FJC stays within 2 % up to 20 %). Beyond ~50 % the Gaussian spring badly")
print("underestimates the force, and near full extension the WLC (bending stiffness) and FJC (free joints)")
print("predict different power laws,")
print("which is how tweezers experiments tell a stiff chain such as DNA from a flexible one.")

with viz.style("paper"):
    fig, axes = viz.figure(width="double", aspect=0.4, ncols=2)
    viz.force_extension_chart(axes[0], N=N, b=b, temperature=T)
    axes[0].axhline(kT_over_b, color="grey", lw=0.6, ls=":")
    axes[0].text(0.02, kT_over_b * 1.15, "k T / b", color="grey")
    axes[0].set(ylim=(1e-1, 1e3), title="force-extension, log scale")

    # linear axes at small extension: the common entropic-spring regime
    fracs = [i / 100 for i in range(1, 61)]
    axes[1].plot(fracs, [gaussian_force(f * N * b, N, b, T) * 1e12 for f in fracs], label="Gaussian")
    axes[1].plot(fracs, [fjc_force(f * N * b, N, b, T) * 1e12 for f in fracs], label="FJC")
    axes[1].plot(fracs, [wlc_force(f * L, L, lp, T) * 1e12 for f in fracs], label="WLC")
    axes[1].set(xlabel=r"extension $x / R_{max}$", ylabel="force [pN]", title="small extension, linear scale")
    axes[1].legend(loc="upper left")
    viz.label_panels(axes)
    fig.savefig("force_extension_models.png", dpi=150)
print("Saved force_extension_models.png")
