"""Animation 1: a random walk and a self-avoiding walk grow side by side.

Both chains live on the cubic lattice (shown in x-y projection) and are revealed one step at a time. The ideal
walk stays compact, R ~ b N^(1/2); the self-avoiding walk (an equilibrium SAW from the pivot algorithm) is
swollen by excluded volume, R ~ b N^0.588 (Week 3; showcase/advanced/a01). The circles show the expected
root-mean-square end-to-end distance for each law. Saves random_walk_growth.gif.

# requires: numpy, matplotlib, pillow
"""

import itertools
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

from polyphys import viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(42)
N = 400 if QUICK else 1000
n_frames = 30 if QUICK else 80

STEPS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])
OPS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        g = np.zeros((3, 3), dtype=np.int64)
        for row, (col, s) in enumerate(zip(perm, signs)):
            g[row, col] = s
        OPS.append(g)


def pivot_saw(n, attempts, pos=None):
    """Equilibrium n-step self-avoiding walk: pivot moves starting from a straight rod (see advanced/a01)."""
    if pos is None:
        pos = np.zeros((n + 1, 3), dtype=np.int64)
        pos[:, 0] = np.arange(n + 1)
    k3 = 4 * n + 3
    for _ in range(attempts):
        k = int(rng.integers(1, n))
        new = (pos[k + 1 :] - pos[k]) @ OPS[rng.integers(1, len(OPS))].T + pos[k]
        key_new = ((new[:, 0] + 2 * n) * k3 + new[:, 1] + 2 * n) * k3 + new[:, 2] + 2 * n
        old = pos[: k + 1]
        key_old = ((old[:, 0] + 2 * n) * k3 + old[:, 1] + 2 * n) * k3 + old[:, 2] + 2 * n
        if not np.isin(key_new, key_old).any():
            pos = np.vstack([old, new]) - pos[0]
    return pos


# Project onto the plane normal to (1, 1, 1) so that steps along x, y and z all stay visible.
PROJ = np.array([[1, -1, 0], [1, 1, -2]]) / np.array([[np.sqrt(2)], [np.sqrt(6)]])
proj = np.sqrt(2 / 3)  # a 2D projection of an isotropic vector has rms length sqrt(2/3) of the 3D one


def typical(conf, rms):
    """True if both the 3D and the projected end-to-end distances are within 12 % of their rms values."""
    return (
        abs(np.linalg.norm(conf[-1]) / rms - 1) < 0.12
        and abs(np.linalg.norm(PROJ @ conf[-1]) / (proj * rms) - 1) < 0.12
    )


# Show *typical* conformations rather than whatever the random-number generator gives first.
while True:
    rw = np.vstack([np.zeros((1, 3), dtype=np.int64), np.cumsum(STEPS[rng.integers(6, size=N)], axis=0)])
    if typical(rw, np.sqrt(N)):
        break
saw = pivot_saw(N, 4000 if QUICK else 20000)
while not typical(saw, np.sqrt(1.22 * N**1.175)):
    saw = pivot_saw(N, 300, saw)
r_rw, r_saw = np.linalg.norm(rw[-1]), np.linalg.norm(saw[-1])
print(f"{'walk':<22} {'N':>6} {'R_end / b':>10} {'expected rms':>13}")
print(f"{'ideal random walk':<22} {N:>6} {r_rw:>10.1f} {np.sqrt(N):>13.1f}  (b N^1/2)")
print(f"{'self-avoiding walk':<22} {N:>6} {r_saw:>10.1f} {np.sqrt(1.22 * N**1.175):>13.1f}  (1.10 b N^0.588)")
print(
    "Typical conformations (|R| within 12% of the rms value) were picked; <R^2> = 1.22 N^1.175 for cubic-lattice SAWs."
)

rw2, saw2 = rw @ PROJ.T, saw @ PROJ.T

ns = np.unique(np.r_[1, np.rint(N * (np.arange(1, n_frames) / (n_frames - 1)) ** 2)].astype(int))
cmap = matplotlib.colormaps["viridis"]
with viz.style("slides"):
    fig, axes = plt.subplots(1, 2, figsize=(6, 4.5))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.08, top=0.84, wspace=0.05)
    lim = 1.05 * max(np.abs(rw2).max(), np.abs(saw2).max(), proj * np.sqrt(1.22 * N**1.175))
    artists = []
    for ax, conf, name, law, color in (
        (axes[0], (rw, rw2), "ideal random walk", lambda n: proj * np.sqrt(n), viz.COLORS["blue"]),
        (
            axes[1],
            (saw, saw2),
            "self-avoiding walk",
            lambda n: proj * np.sqrt(1.22 * n**1.175),
            viz.COLORS["vermillion"],
        ),
    ):
        lc = LineCollection([], cmap=cmap, linewidths=0.9)
        lc.set_clim(0, N)
        ax.add_collection(lc)
        (head,) = ax.plot([], [], "o", color="k", ms=4, zorder=5)
        ax.plot(0, 0, "s", color="k", ms=4, zorder=5)
        circle = plt.Circle((0, 0), 1, fill=False, ls="--", lw=1.2, color=color)
        ax.add_patch(circle)
        label = ax.text(0.03, 0.97, "", transform=ax.transAxes, va="top", fontsize=10)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect="equal", xticks=[], yticks=[])
        ax.set_title(name, fontsize=12, color=color)
        artists.append((conf, lc, head, circle, label, law))
    fig.suptitle(r"Excluded volume swells a chain: $R \sim N^{0.5}$ vs $N^{0.588}$", fontsize=13, y=0.96)
    fig.text(
        0.5,
        0.03,
        "cubic lattice, projected (representative walks within 12% of rms); dashed circle = expected rms size",
        ha="center",
        fontsize=8.5,
        color="0.4",
    )

    def draw(i):
        n = ns[i]
        out = []
        for conf, lc, head, circle, label, law in artists:
            pts = conf[1][: n + 1]
            lc.set_segments(np.stack([pts[:-1], pts[1:]], axis=1))
            lc.set_array(np.arange(n))
            head.set_data([pts[-1, 0]], [pts[-1, 1]])
            circle.set_radius(law(n))
            label.set_text(f"N = {n}\n|R| = {np.linalg.norm(conf[0][n]):.0f} b")
            out += [lc, head, circle, label]
        return out

    anim = FuncAnimation(fig, draw, frames=len(ns), blit=False)
    anim.save("random_walk_growth.gif", writer=PillowWriter(fps=10), dpi=80)
    fig.savefig("random_walk_growth_final.png", dpi=150)
size_mb = os.path.getsize("random_walk_growth.gif") / 1e6
print(f"Saved random_walk_growth.gif ({len(ns)} frames, {size_mb:.1f} MB) and random_walk_growth_final.png")
