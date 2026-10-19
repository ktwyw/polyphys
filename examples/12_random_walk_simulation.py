"""Example 12 - Random walks versus self-avoiding walks by simulation.

An ideal chain is a random walk: <R^2> = N b^2, so R ~ N^(1/2). A real chain in a good solvent
cannot cross itself; it is a self-avoiding walk with R ~ N^nu, nu = 0.588 (Flory: 3/5). This
script generates ensembles of both kinds of walk, measures <R^2> and <R_g^2>, and fits the
exponent nu from the N dependence. Self-avoiding walks are grown with Rosenbluth weights.
Saves random_walks.png.

Reading: R&C Sections 2.1, 3.1 and 3.3; de Gennes, Scaling Concepts (1979), Chapter I.
# requires: numpy, matplotlib
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from polyphys.constants import FLORY_EXPONENT_GOOD
from polyphys.simulation import fit_exponent, freely_jointed_chain, sample_statistics, self_avoiding_walk
from polyphys.viz import chain_conformation

rng = np.random.default_rng(7)
quick = os.environ.get("POLYPHYS_QUICK") == "1"
Ns = [10, 20, 40, 80, 160] if quick else [10, 20, 40, 80, 160, 320]
n_fjc, n_saw = (400, 150) if quick else (1000, 400)

print(f"{'N':>5} {'<R^2> FJC':>10} {'N b^2':>7} {'<R^2> SAW':>10} {'+/-':>6} {'<R^2>/<Rg^2> SAW':>17}")
r_fjc, r_saw = [], []
for N in Ns:
    fjc = sample_statistics([freely_jointed_chain(N, rng=rng) for _ in range(n_fjc)])
    walks = [self_avoiding_walk(N, rng=rng) for _ in range(n_saw)]
    saw = sample_statistics([c for c, _ in walks], [w for _, w in walks])
    r_fjc.append(np.sqrt(fjc.mean_r2))
    r_saw.append(np.sqrt(saw.mean_r2))
    print(f"{N:>5} {fjc.mean_r2:>10.1f} {N:>7} {saw.mean_r2:>10.1f} {saw.sem_r2:>6.1f} {saw.ratio:>17.2f}")

nu_fjc, _ = fit_exponent(Ns, r_fjc)
nu_saw, a_saw = fit_exponent(Ns, r_saw)
print(
    f"\nFitted exponents: FJC nu = {nu_fjc:.3f} (exact 0.5), SAW nu = {nu_saw:.3f} (Flory 0.6, exact {FLORY_EXPONENT_GOOD})"
)
print(f"SAW prefactor: R = {a_saw:.2f} N^{nu_saw:.3f} lattice units")
print("Lattice SAWs of a few hundred steps already show the swollen exponent; <R^2>/<Rg^2> ~ 6.3 instead of 6.")

fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
n_show = Ns[-1]
chain_conformation(axes[0], freely_jointed_chain(n_show, rng=rng), lw=0.8)
axes[0].set_title(f"freely jointed chain, N = {n_show}")
chain_conformation(axes[1], self_avoiding_walk(n_show, rng=rng)[0], color="#D55E00", lw=0.8)
axes[1].set_title(f"self-avoiding walk, N = {n_show}")
axes[2].loglog(Ns, r_fjc, "o-", label=f"FJC, nu = {nu_fjc:.2f}")
axes[2].loglog(Ns, r_saw, "s-", label=f"SAW, nu = {nu_saw:.2f}")
axes[2].loglog(Ns, [np.sqrt(n) for n in Ns], "k:", label="N$^{1/2}$")
axes[2].loglog(Ns, [a_saw * n**FLORY_EXPONENT_GOOD for n in Ns], "k--", label="N$^{0.588}$")
axes[2].set(xlabel="N", ylabel="rms end-to-end distance [b]")
axes[2].legend()
axes[2].grid(alpha=0.4, which="both")
fig.tight_layout()
fig.savefig("random_walks.png", dpi=130)
print("Saved random_walks.png")
