"""Elementary Polymer Physics - Week 2 - Example 11: simulating ideal chains as random walks.

polyphys.simulation generates freely jointed chains (random unit vectors) and discrete
worm-like chains. We sample ensembles for N = 10 ... 1000 bonds, check <R^2> = N b^2 and
<R^2> / <R_g^2> = 6, fit the size exponent nu (R ~ N^nu, ideal nu = 1/2) and compare a
simulated worm-like chain with the Kratky-Porod formula. Saves random_walks.png.
Reading: R&C Sections 2.1-2.8; Frenkel & Smit, Understanding Molecular Simulation, Chapter 13.

# requires: numpy, matplotlib
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from polyphys.ideal_chain import wlc_mean_square_end_to_end
from polyphys.simulation import fit_exponent, freely_jointed_chain, sample_statistics, worm_like_chain
from polyphys.viz import chain_conformation

rng = np.random.default_rng(42)
Ns = [10, 20, 50, 100, 200, 500, 1000]
samples = 300

print(f"Freely jointed chains, b = 1, {samples} conformations per N\n")
print(f"{'N':>6} {'<R^2>':>10} {'+-':>7} {'<R^2>/N':>8} {'<R_g^2>':>9} {'<R^2>/<R_g^2>':>14}")
rms = []
for n in Ns:
    st = sample_statistics([freely_jointed_chain(n, rng=rng) for _ in range(samples)])
    rms.append(math.sqrt(st.mean_r2))
    print(f"{n:>6} {st.mean_r2:>10.1f} {st.sem_r2:>7.1f} {st.mean_r2 / n:>8.3f} {st.mean_rg2:>9.2f} {st.ratio:>14.2f}")
nu, a = fit_exponent(Ns, rms)
print(f"\nFit R = A N^nu: nu = {nu:.3f} (ideal 0.5), A = {a:.3f} (ideal b = 1)")

# discrete worm-like chain: persistence length 10 bonds
lp, n_wlc = 10.0, 200
st = sample_statistics([worm_like_chain(n_wlc, lp, rng=rng) for _ in range(300)])
c = 1.0 / math.tanh(lp) - 1.0 / lp  # <cos> between successive bonds of the discrete chain
lp_eff = -1.0 / math.log(c)  # bonds over which tangent correlations decay by 1/e
discrete = n_wlc * (1 + c) / (1 - c) - 2 * c * (1 - c**n_wlc) / (1 - c) ** 2
print(
    f"\nDiscrete worm-like chain, {n_wlc} bonds, input l_p = {lp:.0f} bonds (<cos> = {c:.3f}, effective l_p = {lp_eff:.2f}):"
)
print(f"  <R^2> simulation        = {st.mean_r2:>7.0f} +- {st.sem_r2:.0f}")
print(f"  exact discrete chain    = {discrete:>7.0f}")
print(f"  Kratky-Porod, l_p = {lp_eff:.2f} = {wlc_mean_square_end_to_end(n_wlc, lp_eff):>7.0f}")
print("\nEvery ideal model gives R ~ N^(1/2); local details (bond angles, stiffness) only change the prefactor,")
print("i.e. the Kuhn length. This universality is why a random walk is a good model of a real polymer.")

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
for ax, (title, conf) in zip(
    axes[:2],
    [
        ("freely jointed, N = 500", freely_jointed_chain(500, rng=rng)),
        (f"worm-like, N = 500, l_p = {lp:.0f}", worm_like_chain(500, lp, rng=rng)),
    ],
):
    chain_conformation(ax, conf, lw=0.7)
    ax.set_title(title, fontsize=10)
axes[2].loglog(Ns, rms, "o", label="simulation")
axes[2].loglog(Ns, [a * n**nu for n in Ns], "-", label=f"fit nu = {nu:.3f}")
axes[2].loglog(Ns, np.sqrt(Ns), "k:", label="b N^(1/2)")
axes[2].set(xlabel="N", ylabel="R_rms / b", title="size scaling")
axes[2].legend(fontsize=8)
fig.tight_layout()
fig.savefig("random_walks.png", dpi=150)
print("Saved random_walks.png")
