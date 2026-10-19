"""Elementary Polymer Physics - Week 2 - Example 5: the Gaussian distribution of the end-to-end vector.

For N >> 1 Kuhn monomers the central-limit theorem makes the end-to-end vector Gaussian,
P(R) = (3 / 2 pi N b^2)^(3/2) exp(-3 R^2 / 2 N b^2). The distribution of the DISTANCE |R|,
4 pi R^2 P(R), is a Maxwell distribution peaked at R* = b sqrt(2N/3). We compare it with a
numpy ensemble of freely jointed chains and see where the Gaussian fails: it allows R > N b.
Saves gaussian_end_to_end.png.
Reading: R&C Sections 2.5-2.6; Hiemenz & Lodge Section 6.3.

# requires: numpy, matplotlib
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from polyphys.ideal_chain import (
    end_to_end_radial_pdf,
    mean_end_to_end,
    most_probable_end_to_end,
    probability_end_to_end_below,
)

b = 1.0  # nm (lengths in Kuhn units)
N = 100
r0 = b * math.sqrt(N)
print(f"Ideal chain with N = {N} Kuhn monomers, b = {b} nm: R_0 = sqrt(<R^2>) = {r0:.2f} nm, R_max = {N * b:.0f} nm\n")
print(f"{'measure':<36} {'value [nm]':>10} {'/ R_0':>7}")
for name, val in [
    ("most probable distance R*", most_probable_end_to_end(N, b)),
    ("mean distance <|R|>", mean_end_to_end(N, b)),
    ("root-mean-square R_0", r0),
]:
    print(f"{name:<36} {val:>10.2f} {val / r0:>7.3f}")

print(f"\n{'event':<36} {'probability':>12}")
for label, lo, hi in [
    ("R < R_0 / 2", 0.0, 0.5 * r0),
    ("R_0 / 2 < R < 3 R_0 / 2", 0.5 * r0, 1.5 * r0),
    ("R > 2 R_0", 2.0 * r0, None),
    ("R > 3 R_0", 3.0 * r0, None),
    ("R < b (ends touch)", 0.0, b),
]:
    p_hi = 1.0 if hi is None else probability_end_to_end_below(hi, N, b)
    print(f"{label:<36} {p_hi - probability_end_to_end_below(lo, N, b):>12.2e}")

# numpy ensemble of freely jointed chains (only the end-to-end vector is needed: sum of bond vectors)
rng = np.random.default_rng(2026)
samples = 20000
fig, ax = plt.subplots(figsize=(6.5, 4.2))
print(f"\n{'N':>5} {'<R^2> sim / N b^2':>18} {'max R sim / N b':>16} {'Gaussian P(R > N b)':>20}")
for n_bonds, color in ((5, "tab:red"), (100, "tab:blue")):
    v = rng.normal(size=(samples, n_bonds, 3))
    v /= np.linalg.norm(v, axis=2, keepdims=True)
    r = np.linalg.norm(v.sum(axis=1), axis=1) * b
    print(
        f"{n_bonds:>5} {np.mean(r**2) / (n_bonds * b**2):>18.3f} {r.max() / (n_bonds * b):>16.3f} {1 - probability_end_to_end_below(n_bonds * b, n_bonds, b):>20.1e}"
    )
    x = r / math.sqrt(n_bonds) / b
    ax.hist(x, bins=60, density=True, alpha=0.35, color=color, label=f"FJC simulation, N = {n_bonds}")
    xs = np.linspace(0, 3.2, 300)
    ys = [end_to_end_radial_pdf(xx * math.sqrt(n_bonds) * b, n_bonds, b) * math.sqrt(n_bonds) * b for xx in xs]
    ax.plot(xs, ys, color=color, lw=1.5, label="Gaussian 4 pi R^2 P(R)" if n_bonds == 100 else None)
ax.set(xlabel="R / (b sqrt(N))", ylabel="probability density", title="End-to-end distance of an ideal chain")
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("gaussian_end_to_end.png", dpi=150)
print("Saved gaussian_end_to_end.png")
print("\n<R^2> = N b^2 holds exactly for any N, but the Gaussian SHAPE needs N >> 1: for N = 5 it puts")
print("weight beyond full extension and misses the sharp cut-off. The most probable vector is R = 0")
print("(P(R) is largest at the origin), yet the most probable DISTANCE is R* = 0.82 R_0 because there are")
print("more directions at larger R.")
