"""Example 15 - Force-extension curves: Gaussian spring, freely jointed and worm-like chains.

Pulling the ends of a chain apart reduces its conformational entropy, so it pulls back. For
small extension all models give the linear entropic spring f = 3 k T x / (N b^2). Near full
extension the freely jointed chain follows the inverse Langevin function (f ~ 1/(1 - x/R_max))
and the worm-like chain the Marko-Siggia law (f ~ 1/(1 - x/L)^2): the WLC stiffens more sharply.
Forces are on the piconewton scale, k T / b ~ 4 pN for b = 1 nm.
Saves force_extension.png.

Reading: R&C Section 2.6 and Problem 2.17; Marko & Siggia, Macromolecules 28, 8759 (1995).
# requires: matplotlib
"""

import matplotlib.pyplot as plt

from polyphys.single_chain import fjc_force, gaussian_force, thermal_force_scale, wlc_force
from polyphys.viz import force_extension_chart

N, b, T = 100.0, 1.0, 300.0  # Kuhn segments, Kuhn length [nm], temperature [K]
L = N * b  # contour length [nm]
lp = b / 2  # WLC persistence length for the same Kuhn length [nm]
print(f"Chain: N = {N:.0f}, b = {b} nm (R_max = {L:.0f} nm, R_0 = {b * N**0.5:.0f} nm), T = {T} K")
print(f"Force scale k T / b = {thermal_force_scale(b, T) * 1e12:.2f} pN\n")

print(
    f"{'x/R_max':>8} {'x [nm]':>7} {'Gaussian [pN]':>14} {'FJC [pN]':>10} {'WLC [pN]':>10} {'FJC/Gauss':>10} {'WLC/Gauss':>10}"
)
for frac in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99):
    x = frac * L
    fg = gaussian_force(x, N, b, T) * 1e12
    ff = fjc_force(x, N, b, T) * 1e12
    fw = wlc_force(x, L, lp, T) * 1e12
    print(f"{frac:>8.2f} {x:>7.1f} {fg:>14.2f} {ff:>10.2f} {fw:>10.2f} {ff / fg:>10.2f} {fw / fg:>10.2f}")

print("\nAll three agree below x ~ 0.3 R_max (the chain is a linear spring of stiffness 3 kT / N b^2);")
print("the FJC diverges as 1/(1 - x/L), the WLC as 1/(1 - x/L)^2, so the WLC is stiffer when nearly straight.")
print("At x = R_0 (= 0.1 R_max here) the force is 3 kT / R_0 ~ 1 pN - the force a single optical trap resolves.")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
force_extension_chart(ax, N=N, b=b, temperature=T)
ax.set_ylim(0.1, 1e3)
ax.set_title(f"N = {N:.0f}, b = {b} nm, T = {T:.0f} K")
ax.grid(alpha=0.4, which="both")
fig.tight_layout()
fig.savefig("force_extension.png", dpi=130)
print("\nSaved force_extension.png")
