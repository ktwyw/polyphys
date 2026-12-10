"""Advanced 1: ideal random walks versus self-avoiding walks - measuring the Flory exponent.

An ideal chain is a random walk, R ~ b N^(1/2). A real chain in a good solvent cannot cross itself:
excluded volume swells it to R ~ b N^nu with nu = 0.5876 (renormalisation group / Monte Carlo, Clisby 2010),
close to Flory's estimate 3/5. We sample self-avoiding walks (SAWs) on the cubic lattice with the
pivot algorithm (Lal 1969; Madras & Sokal 1988), implemented here with numpy, and compare them with
simple lattice random walks. A short Rosenbluth run from polyphys.simulation cross-checks one length.
Validates nu = 0.588 (SAW) vs 0.5 (ideal) and the universal ratio <R^2>/<R_g^2> = 6 (ideal), ~6.25 (SAW).
Saves random_walk_vs_saw.pdf/.png.

# requires: numpy, matplotlib
"""

import itertools
import os
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from polyphys import simulation, viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(2024)
t_start = time.perf_counter()

# The 48 symmetry operations of the cube (signed permutation matrices); the identity is useless as a pivot.
OPS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        g = np.zeros((3, 3), dtype=np.int64)
        for row, (col, s) in enumerate(zip(perm, signs)):
            g[row, col] = s
        if not np.array_equal(g, np.eye(3, dtype=np.int64)):
            OPS.append(g)
OPS = np.array(OPS)  # (47, 3, 3)
STEPS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])


def encode(p, n):
    """Unique integer key of each lattice site (coordinates lie within +-n of the origin)."""
    k = 2 * n + 3
    q = p + n + 1
    return (q[:, 0] * k + q[:, 1]) * k + q[:, 2]


def rg2(p):
    c = p - p.mean(axis=0)
    return float((c * c).sum(axis=1).mean())


def pivot_saw(n, attempts, burn_in, rg_every=10):
    """Pivot-algorithm Markov chain for an n-step SAW. Returns arrays of R^2 and R_g^2 samples, acceptance."""
    pos = np.zeros((n + 1, 3), dtype=np.int64)
    pos[:, 0] = np.arange(n + 1)  # start from a straight rod (trivially self-avoiding)
    r2s, g2s, accepted = [], [], 0
    for it in range(burn_in + attempts):
        k = int(rng.integers(1, n))  # pivot site
        g = OPS[rng.integers(len(OPS))]
        if k < n // 2:  # rotate the shorter part about site k: cheaper and equivalent
            moving, fixed = pos[:k], pos[k:]
        else:
            moving, fixed = pos[k + 1 :], pos[: k + 1]
        new = (moving - pos[k]) @ g.T + pos[k]
        if not np.isin(encode(new, 2 * n), encode(fixed, 2 * n), assume_unique=True).any():
            if k < n // 2:
                pos = np.vstack([new, fixed])
            else:
                pos = np.vstack([fixed, new])
            pos -= pos[0]
            accepted += 1
        if it >= burn_in:
            d = pos[-1] - pos[0]
            r2s.append(float(d @ d))
            if it % rg_every == 0:
                g2s.append(rg2(pos))
    return np.array(r2s), np.array(g2s), accepted / (burn_in + attempts), pos


def blocked_sem(x, blocks=20):
    """Standard error from block averages (the Markov chain samples are correlated)."""
    means = np.array([b.mean() for b in np.array_split(x, blocks)])
    return float(means.std(ddof=1) / np.sqrt(blocks))


def random_walks(n, walkers):
    """Simple random walks on the cubic lattice (ideal chains). Returns R^2 and R_g^2 arrays and one walk."""
    steps = STEPS[rng.integers(6, size=(walkers, n))]
    pos = np.concatenate([np.zeros((walkers, 1, 3), dtype=np.int64), np.cumsum(steps, axis=1)], axis=1)
    r2 = (pos[:, -1] ** 2).sum(axis=1).astype(float)
    c = pos - pos.mean(axis=1, keepdims=True)
    g2 = (c * c).sum(axis=2).mean(axis=1)
    return r2, g2, pos[0]


Ns = [16, 32, 64, 128, 256] if QUICK else [16, 32, 64, 128, 256, 512, 1024, 2048]
attempts = 3000 if QUICK else 50000
walkers = 400 if QUICK else 2000

rows = []
print("Ideal random walks vs self-avoiding walks on the cubic lattice (bond length b = 1)")
print(f"{'N':>6} {'<R^2> RW':>10} {'<R^2> SAW':>16} {'<R^2>/<Rg^2> RW':>16} {'SAW':>6} {'pivot acc.':>11}")
for n in Ns:
    r2_rw, g2_rw, rw_conf = random_walks(n, walkers)
    r2_saw, g2_saw, acc, saw_conf = pivot_saw(n, attempts, burn_in=max(2000, 2 * n))
    rows.append((n, r2_rw.mean(), r2_saw.mean(), blocked_sem(r2_saw), g2_rw.mean(), g2_saw.mean()))
    print(
        f"{n:>6} {r2_rw.mean():>10.1f} {r2_saw.mean():>9.1f} +/- {blocked_sem(r2_saw):<5.1f}"
        f"{r2_rw.mean() / g2_rw.mean():>12.2f} {r2_saw.mean() / g2_saw.mean():>10.2f} {acc:>10.2f}"
    )
rows = np.array(rows)
N_arr = rows[:, 0]
n_min = 64 if QUICK else 128  # leave out short walks, dominated by corrections to scaling (~ N^-0.53)
fit_mask = N_arr >= n_min
nu_rw, _ = simulation.fit_exponent(N_arr, np.sqrt(rows[:, 1]))
nu_saw, amp_saw = simulation.fit_exponent(N_arr[fit_mask], np.sqrt(rows[fit_mask, 2]))
# statistical uncertainty of nu from a weighted fit of ln R = nu ln N + const (sigma_lnR = sem / (2 <R^2>))
coef, cov = np.polyfit(
    np.log(N_arr[fit_mask]),
    0.5 * np.log(rows[fit_mask, 2]),
    1,
    w=2 * rows[fit_mask, 2] / rows[fit_mask, 3],
    cov="unscaled",
)
dnu_saw = float(np.sqrt(cov[0, 0]))
ratio_rw = float(np.mean(rows[:, 1] / rows[:, 4]))
ratio_saw = float(np.mean(rows[fit_mask, 2] / rows[fit_mask, 5]))

# Cross-check one length with the Rosenbluth chain-growth method of the library (weighted ensemble).
n_ros, samples = 64, (300 if QUICK else 3000)
confs, weights = zip(*(simulation.self_avoiding_walk(n_ros, rng=rng) for _ in range(samples)))
ros = simulation.sample_statistics(confs, weights)
pivot_64 = rows[N_arr == 64][0]

print()
print(f"{'quantity':<36} {'simulation':>18} {'reference':>12}")
print(f"{'Flory exponent nu, random walk':<36} {nu_rw:>18.3f} {0.5:>12.3f}")
print(f"{f'Flory exponent nu, SAW (N >= {n_min})':<36} {nu_saw:>11.3f} +/- {dnu_saw:.3f} {0.5876:>12.4f}")
print(f"{'<R^2>/<R_g^2>, random walk':<36} {ratio_rw:>18.2f} {6.0:>12.2f}")
print(f"{'<R^2>/<R_g^2>, SAW':<36} {ratio_saw:>18.2f} {6.25:>12.2f}")
print(f"{'<R^2> at N = 64: pivot vs Rosenbluth':<36} {pivot_64[2]:>11.1f} +/- {pivot_64[3]:<3.1f}", end="")
print(f" {ros.mean_r2:>8.1f} +/- {ros.sem_r2:.1f}")
print("Excluded volume swells the chain: nu rises from 1/2 to ~0.59 (close to Flory's mean-field estimate 3/5).")
print("Small-N walks bias the fitted SAW exponent slightly upward (corrections to scaling ~ N^-0.53).")

with viz.style("paper"):
    fig, (ax1, ax2) = viz.figure("double", aspect=0.42, ncols=2)
    ax1.loglog(N_arr, np.sqrt(rows[:, 1]), "o", color=viz.COLORS["blue"], ms=4, label="random walk")
    ax1.loglog(N_arr, np.sqrt(rows[:, 2]), "s", color=viz.COLORS["vermillion"], ms=4, label="self-avoiding walk")
    nn = np.geomspace(N_arr[0], N_arr[-1], 50)
    ax1.loglog(nn, nn**0.5, "-", color=viz.COLORS["blue"], lw=0.8, label=rf"$N^{{1/2}}$ (fit $\nu$ = {nu_rw:.3f})")
    ax1.loglog(
        nn, amp_saw * nn**nu_saw, "-", color=viz.COLORS["vermillion"], lw=0.8, label=rf"fit $\nu$ = {nu_saw:.3f}"
    )
    ax1.set(xlabel="number of steps $N$", ylabel=r"$\langle R^2\rangle^{1/2} / b$")
    ax1.legend(loc="upper left")
    for conf, color, name in ((rw_conf, "blue", "random walk"), (saw_conf, "vermillion", "self-avoiding walk")):
        c = conf - conf.mean(axis=0)
        ax2.plot(c[:, 0], c[:, 1], "-", color=viz.COLORS[color], lw=0.5, alpha=0.85, label=name)
    ax2.set_aspect("equal")
    ax2.set(xlabel="$x / b$", ylabel="$y / b$")
    ax2.set_title(f"one conformation each, N = {Ns[-1]} (x-y projection)", fontsize="small")
    ax2.legend(loc="upper right", fontsize="x-small")
    viz.label_panels([ax1, ax2], y=1.04)
    files = viz.savefig(fig, "random_walk_vs_saw")
print("Saved", ", ".join(str(f) for f in files))
print(f"Run time {time.perf_counter() - t_start:.1f} s")
