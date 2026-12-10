"""Elementary Polymer Physics - Week 3 - Lab Assignment #1 (Python version): random walks vs. self-avoiding walks.

An ideal chain is a random walk; a real chain in a good solvent cannot visit the same site twice,
so it is a self-avoiding walk (SAW). On the simple cubic lattice we (A) generate plain random
walks with numpy, (B) show that naive sampling of SAWs fails because almost no random walk is
self-avoiding (attrition), and (C) grow SAWs with Rosenbluth's method from polyphys.simulation,
re-weighting each walk by its Rosenbluth weight. From <R^2>(N) we measure the Flory exponent nu.
Saves lab1_random_walks_vs_saw.png. Set POLYPHYS_QUICK=1 for a fast, coarse run.

Report: (1) your nu for RW and SAW with error bars and fit window; (2) <R^2>/<R_g^2> for both;
(3) the attrition constant mu/6 and how many random walks you would need to get one SAW of N = 100;
(4) why the effective sample size of the Rosenbluth ensemble shrinks with N.
Reading: R&C Sections 2.1, 3.1-3.2; Frenkel & Smit, Understanding Molecular Simulation, Section 13.2.

# requires: numpy, matplotlib
"""

import math
import os

import matplotlib.pyplot as plt
import numpy as np

from polyphys.simulation import fit_exponent, sample_statistics, self_avoiding_walk
from polyphys.viz import chain_conformation

QUICK = bool(os.environ.get("POLYPHYS_QUICK"))
rng = np.random.default_rng(2024)
Ns = [8, 16, 32, 64, 128] if QUICK else [8, 16, 32, 64, 128, 256]
n_rw, n_saw = (2000, 300) if QUICK else (10000, 2000)
MOVES = np.array([(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)])


def random_walks(n_steps, n_walks):
    """Simple random walks on the cubic lattice, shape (n_walks, n_steps + 1, 3)."""
    steps = MOVES[rng.integers(0, 6, size=(n_walks, n_steps))]
    return np.concatenate([np.zeros((n_walks, 1, 3)), np.cumsum(steps, axis=1)], axis=1)


def is_self_avoiding(walk):
    return len({tuple(p) for p in walk.astype(int)}) == len(walk)


# ---------------------------------------------------------------- A. random walks
print(f"A. Simple random walks on the cubic lattice ({n_rw} walks per N, lattice spacing = 1)\n")
print(f"{'N':>5} {'<R^2>':>9} {'<R^2>/N':>8} {'<R_g^2>':>9} {'ratio':>6}")
rw_r = []
for n in Ns:
    st = sample_statistics(list(random_walks(n, n_rw)))
    rw_r.append(math.sqrt(st.mean_r2))
    print(f"{n:>5} {st.mean_r2:>9.1f} {st.mean_r2 / n:>8.3f} {st.mean_rg2:>9.2f} {st.ratio:>6.2f}")
nu_rw, a_rw = fit_exponent(Ns, rw_r)
print(f"Fit R = A N^nu: nu_RW = {nu_rw:.3f} (theory 1/2)\n")

# ---------------------------------------------------------------- B. attrition
print("B. Attrition: the fraction of random walks that happen to be self-avoiding")
print(f"{'N':>5} {'fraction SAW':>13} {'(mu/6)^N':>10}   (mu = 4.684 is the cubic-lattice connective constant)")
for n in (4, 8, 12, 16, 24):
    walks = random_walks(n, 20000)
    frac = np.mean([is_self_avoiding(w) for w in walks])
    print(f"{n:>5} {frac:>13.4f} {(4.684 / 6) ** n:>10.4f}")
print("The number of SAWs grows as ~1.2 mu^N N^0.16 against 6^N random walks, so the fraction decays as (mu/6)^N")
print(
    f"up to a slowly varying prefactor. For N = 100 only ~{(4.684 / 6) ** 100:.0e} of random walks are self-avoiding:"
)
print("direct rejection sampling becomes intractable at large N.\n")

# ---------------------------------------------------------------- C. Rosenbluth SAWs
print(f"C. Self-avoiding walks grown by the Rosenbluth method ({n_saw} walks per N, weighted averages)\n")
print(f"{'N':>5} {'<R^2>':>9} {'+-':>7} {'<R^2>/N':>8} {'<R_g^2>':>9} {'ratio':>6} {'n_eff':>6}")
saw_r, examples = [], {}
for n in Ns:
    confs, weights = [], []
    for _ in range(n_saw):
        c, wgt = self_avoiding_walk(n, rng=rng)
        confs.append(c)
        weights.append(wgt)
    w = np.array(weights) / np.sum(weights)
    n_eff = 1.0 / np.sum(w**2)
    st = sample_statistics(confs, weights)
    saw_r.append(math.sqrt(st.mean_r2))
    examples[n] = confs[int(np.argmax(weights))]
    print(
        f"{n:>5} {st.mean_r2:>9.1f} {st.sem_r2:>7.1f} {st.mean_r2 / n:>8.3f} {st.mean_rg2:>9.2f} {st.ratio:>6.2f} {n_eff:>6.0f}"
    )
nu_saw, a_saw = fit_exponent(Ns, saw_r)
nu_saw_long, _ = fit_exponent(Ns[2:], saw_r[2:])
print(
    f"Fit all N: nu_SAW = {nu_saw:.3f};  fit N >= {Ns[2]}: nu_SAW = {nu_saw_long:.3f}  (best estimate 0.588, Flory 3/5)"
)
print("\nThe SAW swells: <R^2>/N grows with N instead of staying constant, and <R^2>/<R_g^2> rises above 6.")
print("Short walks give an effective exponent slightly above 0.588 (corrections to scaling); the Rosenbluth")
print("weights become very uneven for long walks (n_eff << samples), which limits N to a few hundred here.")

# ---------------------------------------------------------------- figure
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2))
ax1.loglog(Ns, rw_r, "o", color="tab:blue", label=f"random walk, nu = {nu_rw:.3f}")
ax1.loglog(Ns, [a_rw * n**nu_rw for n in Ns], "-", color="tab:blue", lw=1)
ax1.loglog(Ns, saw_r, "s", color="tab:red", label=f"self-avoiding walk, nu = {nu_saw:.3f}")
ax1.loglog(Ns, [a_saw * n**nu_saw for n in Ns], "-", color="tab:red", lw=1)
ax1.set(xlabel="N (steps)", ylabel="R_rms (lattice units)", title="size scaling on the cubic lattice")
ax1.legend(fontsize=8)
n_show = Ns[-2]
chain_conformation(ax2, random_walks(n_show, 1)[0], color="tab:blue", lw=0.8)
chain_conformation(ax2, examples[n_show], color="tab:red", lw=0.8)
ax2.set_title(f"RW (blue) and SAW (red), N = {n_show}, x-y projection", fontsize=10)
fig.tight_layout()
fig.savefig("lab1_random_walks_vs_saw.png", dpi=150)
print("Saved lab1_random_walks_vs_saw.png")
