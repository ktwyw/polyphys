"""Elementary Polymer Physics - Week 4 - Example 3: the Langevin function and the freely jointed chain under force.

Each Kuhn segment of a freely jointed chain in a force f behaves like a magnetic dipole in a field:
its mean projection on the force is b L(f b / k T), with the Langevin function L(y) = coth y - 1/y.
The extension is x = N b L(y). For small forces L(y) ~ y/3 recovers the Gaussian spring; for large
forces L(y) ~ 1 - 1/y gives x/R_max = 1 - k T / (f b), the slow approach to full extension.
Reading: R&C Section 2.6.2; Hiemenz & Lodge Section 7.6.
"""

from polyphys.constants import K_B
from polyphys.single_chain import fjc_extension, gaussian_extension, langevin

print("The Langevin function L(y) = coth(y) - 1/y and its two limits")
print(f"{'y':>6} {'L(y)':>8} {'y/3 (weak)':>11} {'1 - 1/y (strong)':>17}")
for y in (0.1, 0.3, 1.0, 2.0, 3.0, 5.0, 10.0, 30.0):
    print(f"{y:>6.1f} {langevin(y):>8.4f} {y / 3:>11.4f} {1 - 1 / y:>17.4f}")

N, b, T = 100, 1.0, 300.0  # Kuhn monomers, Kuhn length [nm], temperature [K]
kT = K_B * T
f_scale = kT / (b * 1e-9)  # k T / b [N]: the force that aligns one Kuhn segment
print(f"\nFJC with N = {N}, b = {b} nm at {T:.0f} K: R_max = {N * b:.0f} nm, k T / b = {f_scale * 1e12:.2f} pN")
print(f"{'f [pN]':>7} {'f b / kT':>9} {'x [nm]':>8} {'x/R_max':>8} {'Gaussian x':>11} {'1 - kT/(fb)':>12}")
for f_pn in (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0):
    f = f_pn * 1e-12  # pN -> N
    x = fjc_extension(f, N, b, T)
    xg = gaussian_extension(f, N, b, T)
    high = 1 - kT / (f * b * 1e-9)
    print(f"{f_pn:>7.1f} {f * b * 1e-9 / kT:>9.3f} {x:>8.2f} {x / (N * b):>8.3f} {xg:>11.2f} {high:>12.3f}")

print("\nBelow ~1 pN (f b << k T) the chain is a linear spring and the Gaussian result is exact.")
print("Above ~10 pN the segments are almost aligned and the remaining slack 1 - x/R_max = k T / (f b)")
print("decays only as 1/f: it takes 100 k T / b (~400 pN here) to reach 99 % of the contour length.")
print("The crossover force k T / b is the single most useful number in single-chain mechanics.")
