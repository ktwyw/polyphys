"""Elementary Polymer Physics - Week 2 - Example 6: radius of gyration of linear, ring and star chains.

R_g^2 = (1/N) sum_i <(R_i - R_cm)^2> is what scattering measures. For a linear ideal chain
R_g^2 = N b^2 / 6 = <R^2> / 6; a ring of the same N is smaller, R_g^2 = N b^2 / 12; an f-arm star
with N/f monomers per arm has R_g^2 = (N b^2 / 6) (3f - 2) / f^2. The ratio g = R_g^2(branched) / R_g^2(linear)
is used to detect branching. Numpy random walks check every formula.
Reading: R&C Sections 2.7-2.8; Hiemenz & Lodge Section 6.6.

# requires: numpy
"""

import numpy as np

from polyphys.ideal_chain import radius_of_gyration_ideal, radius_of_gyration_ring, radius_of_gyration_star

rng = np.random.default_rng(7)
N, b, samples = 240, 1.0, 1500  # Kuhn monomers per molecule, Kuhn length, molecules per ensemble


def steps(n_samples, n):
    v = rng.normal(size=(n_samples, n, 3))
    return v / np.linalg.norm(v, axis=2, keepdims=True) * b


def rg2(coords):  # coords (samples, beads, 3)
    c = coords - coords.mean(axis=1, keepdims=True)
    return (c**2).sum(axis=2).mean(axis=1)


# linear chains: beads are partial sums of the steps
lin = np.cumsum(steps(samples, N), axis=1)
r2 = ((lin[:, -1] - lin[:, 0]) ** 2).sum(axis=1)
rg2_lin = rg2(lin).mean()

# rings: a random walk forced to close (subtract the mean drift, a 'Brownian bridge')
s = steps(samples, N)
s -= s.mean(axis=1, keepdims=True)
rg2_ring = rg2(np.cumsum(s, axis=1)).mean()

print(f"Ideal chains of N = {N} Kuhn monomers (b = {b}), {samples} random walks each\n")
print(f"{'architecture':<22} {'R_g^2 theory':>13} {'R_g^2 simulation':>17} {'g = R_g^2/R_g^2(lin)':>21}")
th_lin = radius_of_gyration_ideal(N, b) ** 2
print(f"{'linear':<22} {th_lin:>13.2f} {rg2_lin:>17.2f} {1.0:>21.3f}")
print(f"{'ring':<22} {radius_of_gyration_ring(N, b) ** 2:>13.2f} {rg2_ring:>17.2f} {rg2_ring / rg2_lin:>21.3f}")

for f in (3, 4, 6, 12):
    n_arm = N // f
    arms = np.cumsum(steps(samples, n_arm * f).reshape(samples, f, n_arm, 3), axis=2).reshape(samples, f * n_arm, 3)
    core = np.zeros((samples, 1, 3))
    star = np.concatenate([core, arms], axis=1)
    th = radius_of_gyration_star(n_arm, b, f) ** 2
    sim = rg2(star).mean()
    print(
        f"{f'{f}-arm star':<22} {th:>13.2f} {sim:>17.2f} {sim / rg2_lin:>21.3f}   (theory g = {(3 * f - 2) / f**2:.3f})"
    )

print(f"\nLinear chains: <R^2> / <R_g^2> = {r2.mean() / rg2_lin:.2f} (theory 6).")
print("At equal molar mass, rings are half as large (in R_g^2) as linear chains and stars shrink as")
print("(3f - 2)/f^2: a 12-arm star has only a quarter of the linear R_g^2. Comparing R_g at equal M")
print("(SEC with light scattering) is the standard way to detect long-chain branching.")
