"""Animation 4: stretching a DNA-like worm-like chain with optical tweezers, step by step.

A 500 nm worm-like chain (persistence length l_p = 50 nm, like dsDNA; 100 segments of 5 nm) is pulled with a
force ramped from 5 fN to 20 pN. Metropolis Monte Carlo (local tangent moves plus pivots, as in
showcase/advanced/a05) equilibrates an ensemble of chains at every force; the left panel shows one chain (the
force acts along x), the right panel the ensemble-average extension moving along the Marko-Siggia curve
(polyphys.single_chain.wlc_force; Week 6). Prints simulated extensions against Marko-Siggia and the exact
continuum WLC. Saves force_extension_stretching.gif.

# requires: numpy, matplotlib, pillow
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from polyphys import single_chain, viz  # noqa: E402
from polyphys.constants import K_B  # noqa: E402
from polyphys.solvers import bisect  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(8)
T, lp_nm, seg_nm, n_seg = 298.0, 50.0, 5.0, 100
L_nm = n_seg * seg_nm
kT_pN_nm = K_B * T * 1e21  # 4.11 pN nm
# Bending stiffness of the discrete chain such that <t_i . t_(i+1)> = exp(-l / l_p) exactly.
KAPPA = bisect(lambda k: 1 / np.tanh(k) - 1 / k - np.exp(-seg_nm / lp_nm), 1.0, 100.0)
M = 24 if QUICK else 64  # chains in the ensemble
n_frames = 24 if QUICK else 84
sweeps = 40 if QUICK else 120  # Monte Carlo sweeps per frame
forces = np.geomspace(0.005, 20.0, n_frames)  # pN


def rotations(m, max_angle):
    axis = rng.normal(size=(m, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    ang = rng.uniform(-max_angle, max_angle, size=m)
    kx = np.zeros((m, 3, 3))
    kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    kx -= kx.transpose(0, 2, 1)
    return np.eye(3) + np.sin(ang)[:, None, None] * kx + (1 - np.cos(ang))[:, None, None] * kx @ kx


def sweep(t, h):
    """One Metropolis sweep: checkerboard local moves of all tangents, then four pivot moves per chain
    (a quarter of them rotate the whole chain, which relaxes its overall orientation quickly).
    Energy E/kT = -kappa sum t_i . t_(i+1) - h sum t_i,x with h = f l / kT (force along x)."""
    m, n, _ = t.shape
    for parity in (0, 1):
        idx = np.arange(parity, n, 2)
        nb = np.zeros((m, len(idx), 3))
        ok_l, ok_r = idx - 1 >= 0, idx + 1 < n
        nb[:, ok_l] += t[:, idx[ok_l] - 1]
        nb[:, ok_r] += t[:, idx[ok_r] + 1]
        old = t[:, idx]
        new = old + 0.4 * rng.normal(size=old.shape)
        new /= np.linalg.norm(new, axis=2, keepdims=True)
        d_e = -KAPPA * ((new - old) * nb).sum(axis=2) - h * (new[..., 0] - old[..., 0])
        acc = rng.random(d_e.shape) < np.exp(-np.clip(d_e, -50, 50))
        t[:, idx] = np.where(acc[..., None], new, old)
    for _ in range(4):
        k = np.where(rng.random(m) < 0.25, 0, rng.integers(0, n, size=m))
        rotated = np.einsum("mij,mnj->mni", rotations(m, 0.6), t)
        tail = np.arange(n)[None, :] >= k[:, None]
        rows = np.arange(m)
        d_e = -h * ((rotated[..., 0] - t[..., 0]) * tail).sum(axis=1)
        d_e -= KAPPA * ((rotated[rows, k] - t[rows, k]) * t[rows, np.maximum(k - 1, 0)]).sum(axis=1) * (k > 0)
        move = tail & (rng.random(m) < np.exp(-np.clip(d_e, -50, 50)))[:, None]
        t[move] = rotated[move]


def exact_continuum(F):
    """Exact x/L of a long continuous WLC at F = f l_p / kT (ground state of the rotor Hamiltonian)."""
    ell = np.arange(121)
    off = (ell[:-1] + 1) / np.sqrt((2 * ell[:-1] + 1) * (2 * ell[:-1] + 3))
    cmat = np.diag(off, 1) + np.diag(off, -1)
    psi = np.linalg.eigh(np.diag(ell * (ell + 1) / 2.0) - F * cmat)[1][:, 0]
    return float(psi @ cmat @ psi)


# Start from an equilibrium (zero-force) ensemble: sample bending angles directly, then relax.
t = np.zeros((M, n_seg, 3))
t[:, 0] = rng.normal(size=(M, 3))
t[:, 0] /= np.linalg.norm(t[:, 0], axis=1, keepdims=True)
for i in range(1, n_seg):
    u = rng.random(M)
    c = 1 + np.log(u + (1 - u) * np.exp(-2 * KAPPA)) / KAPPA
    perp = rng.normal(size=(M, 3))
    perp -= (perp * t[:, i - 1]).sum(axis=1, keepdims=True) * t[:, i - 1]
    perp /= np.linalg.norm(perp, axis=1, keepdims=True)
    t[:, i] = c[:, None] * t[:, i - 1] + np.sqrt(1 - c**2)[:, None] * perp
for _ in range(100 if QUICK else 300):
    sweep(t, 0.0)

frames = []
for f in forces:
    h = f * seg_nm / kT_pN_nm
    xs = []
    for _ in range(sweeps):
        sweep(t, h)
        xs.append(t[:, :, 0].mean())
    frames.append((f, np.cumsum(t[0], axis=0) * seg_nm, float(np.mean(xs[sweeps // 3 :]))))

print(
    f"Worm-like chain L = {L_nm:g} nm, l_p = {lp_nm:g} nm (kappa = {KAPPA:.2f} kT per {seg_nm:g} nm segment), {M} chains"
)
print(f"{'f [pN]':>8} {'x/L MC':>8} {'Marko-Siggia':>13} {'exact WLC':>10}")
for f, _, x in frames[:: max(1, len(frames) // 8)] + [frames[-1]]:
    ms = single_chain.wlc_extension(f * 1e-12, L_nm, lp_nm, T) / L_nm
    print(f"{f:>8.3f} {x:>8.3f} {ms:>13.3f} {exact_continuum(f * lp_nm / kT_pN_nm):>10.3f}")
print("The quasi-static ramp follows the curve: an entropic spring at low force, then 1 - x/L ~ f^(-1/2).")
print("Scatter at low force comes from the small ensemble and short equilibration per frame; at the highest")
print("forces the 5 nm discretisation lets the chain extend slightly more than a continuous WLC.")

with viz.style("slides"):
    fig, (ax, axf) = plt.subplots(1, 2, figsize=(6, 4.5), gridspec_kw={"width_ratios": [1.15, 1]})
    fig.subplots_adjust(left=0.03, right=0.97, bottom=0.14, top=0.86, wspace=0.3)
    ax.set(xlim=(-0.08 * L_nm, 1.05 * L_nm), ylim=(-0.55 * L_nm, 0.55 * L_nm), xticks=[], yticks=[])
    ax.set_aspect("equal")
    (chain,) = ax.plot([], [], "-", color=viz.COLORS["blue"], lw=2)
    (ends,) = ax.plot([], [], "o", color="k", ms=5)
    ax.plot([0, 0], [-0.1 * L_nm, 0.1 * L_nm], color="0.3", lw=3)  # anchor
    arrow = ax.annotate(
        "", xy=(0, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=viz.COLORS["vermillion"], lw=2)
    )
    flabel = ax.text(0.04, 0.95, "", transform=ax.transAxes, va="top", fontsize=11)
    ax.plot([0, L_nm], [-0.5 * L_nm, -0.5 * L_nm], color="0.5", lw=1)
    ax.text(L_nm / 2, -0.47 * L_nm, f"contour length {L_nm:g} nm", ha="center", fontsize=8, color="0.4")
    ax.set_title("one chain (force along x)", fontsize=11)
    xx = np.linspace(0.0, 0.985, 300)
    axf.semilogy(
        xx,
        [single_chain.wlc_force(x * L_nm, L_nm, lp_nm, T) * 1e12 for x in xx],
        color="k",
        lw=1.5,
        label="Marko-Siggia",
    )
    (trail,) = axf.semilogy([], [], "o", color=viz.COLORS["sky"], ms=3)
    (dot,) = axf.semilogy([], [], "o", color=viz.COLORS["vermillion"], ms=10, mec="k")
    axf.set(xlim=(0, 1), ylim=(forces[0] * 0.7, forces[-1] * 1.5))
    axf.set_xlabel("extension x / L", fontsize=11)
    axf.set_ylabel("force [pN]", fontsize=11)
    axf.tick_params(labelsize=9)
    axf.legend(loc="upper left", fontsize=9)
    axf.set_title("ensemble average", fontsize=11)
    fig.suptitle(r"Stretching a worm-like chain ($l_p$ = 50 nm, like DNA)", fontsize=13)

    def draw(i):
        f, r, x = frames[i]
        r = np.vstack([np.zeros(3), r])
        chain.set_data(r[:, 0], r[:, 1])
        ends.set_data([0, r[-1, 0]], [0, r[-1, 1]])
        arrow.xy = (
            r[-1, 0] + 0.02 * L_nm + 0.25 * L_nm * (np.log10(f / forces[0]) / np.log10(forces[-1] / forces[0])) + 20,
            r[-1, 1],
        )
        arrow.set_position((r[-1, 0] + 0.02 * L_nm, r[-1, 1]))
        flabel.set_text(f"f = {f:.3g} pN\nx/L = {x:.2f}")
        trail.set_data([fr[2] for fr in frames[: i + 1]], [fr[0] for fr in frames[: i + 1]])
        dot.set_data([x], [f])
        return chain, ends, arrow, flabel, trail, dot

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save("force_extension_stretching.gif", writer=PillowWriter(fps=10), dpi=80)
    fig.savefig("force_extension_stretching_final.png", dpi=150)
size_mb = os.path.getsize("force_extension_stretching.gif") / 1e6
print(
    f"Saved force_extension_stretching.gif ({len(frames)} frames, {size_mb:.1f} MB) and force_extension_stretching_final.png"
)
