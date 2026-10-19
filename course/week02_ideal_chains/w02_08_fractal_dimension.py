"""Elementary Polymer Physics - Week 2 - Example 8: the ideal coil is a fractal of dimension 2.

Every section of n monomers of an ideal chain is itself an ideal chain of size r ~ b n^(1/2),
so the mass inside a sphere of radius r around a monomer grows as m(r) ~ r^D with fractal
dimension D = 1/nu = 2 - not 3 as for a compact object. A coil is mostly empty, and its
average density falls as N^(-1/2) as it grows. Two numpy measurements of D: the internal
sub-chain sizes r(n) and the mass-radius relation. Saves fractal_dimension.png.
Reading: R&C Section 1.5 (fractal nature of polymers); de Gennes, Scaling Concepts, Chapter 1.

# requires: numpy, matplotlib
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from polyphys.simulation import fit_exponent, freely_jointed_chain

rng = np.random.default_rng(11)
N = 3000
chains = [freely_jointed_chain(N, rng=rng) for _ in range(20)]

# (1) internal distances: <r^2(n)> between monomers n apart along the same chain
ns = np.unique(np.logspace(0, math.log10(N / 4), 14).astype(int))
r_n = []
for n in ns:
    r2 = np.mean([((c[n:] - c[:-n]) ** 2).sum(axis=1).mean() for c in chains])
    r_n.append(math.sqrt(r2))
nu_internal, _ = fit_exponent(ns, r_n)

# (2) mass-radius: monomers within r of a monomer deep inside very long chains (r << R_g avoids end effects)
N_long = 100_000
distances = [
    np.linalg.norm(c - c[i], axis=1)
    for c in (freely_jointed_chain(N_long, rng=rng) for _ in range(10))
    for i in range(N_long // 4, 3 * N_long // 4, N_long // 20)
]
radii = np.logspace(0.5, 1.2, 8)
masses = [np.mean([np.sum(d < r) for d in distances]) for r in radii]
d_mass, _ = fit_exponent(radii, masses)

print(f"Freely jointed chains of N = {N} bonds (b = 1), 20 conformations\n")
print(f"{'n':>6} {'r(n) = <r^2>^1/2':>17} {'r(n) / n^1/2':>13}")
for n, r in zip(ns, r_n):
    print(f"{n:>6} {r:>17.2f} {r / math.sqrt(n):>13.3f}")
print(f"\nFit r(n) ~ n^nu: nu = {nu_internal:.3f} -> D = 1/nu = {1 / nu_internal:.2f}   (ideal: nu = 1/2, D = 2)")
print(f"\n{'r / b':>6} {'m(r)':>8} {'m / r^2':>8}   (monomers within r, chains of N = {N_long:,})")
for r, m in zip(radii, masses):
    print(f"{r:>6.1f} {m:>8.0f} {m / r**2:>8.2f}")
print(f"Fit m(r) ~ r^D: D = {d_mass:.2f}. (With N = 3000 the same fit gives ~1.7: the chain ends and the")
print("loops that never come back bias D low unless r << R_g, a classic finite-size effect.)")

print(f"\n{'object':<28} {'D':>4}")
for name, d in [
    ("rigid rod", 1.0),
    ("swollen coil (good solvent)", 1 / 0.588),
    ("ideal coil", 2.0),
    ("collapsed globule", 3.0),
]:
    print(f"{name:<28} {d:>4.2f}")
print("\nIn 3D space a D = 2 object is mostly empty: the coil's own monomers fill only ~N^(-1/2) of its volume.")
print("Scattering sees the same fractal: the form factor falls as P(q) ~ q^(-D) = q^-2 at q R_g >> 1.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 4))
c = chains[0]
ax1.plot(c[:, 0], c[:, 1], lw=0.4, color="tab:blue")
ax1.set(aspect="equal", title=f"one conformation, N = {N} (x-y projection)", xlabel="x / b", ylabel="y / b")
ax2.loglog(ns, r_n, "o", label="r(n), sub-chains")
ax2.loglog(ns, np.sqrt(ns), "k--", lw=1, label="n^(1/2)")
ax2.loglog(np.array(masses), radii, "s", label="r vs m(r) (mass-radius)")
ax2.set(xlabel="n or m(r)  [monomers]", ylabel="r / b", title="fractal scaling, slope 1/D = 1/2")
ax2.legend(fontsize=8)
fig.tight_layout()
fig.savefig("fractal_dimension.png", dpi=150)
print("Saved fractal_dimension.png")
