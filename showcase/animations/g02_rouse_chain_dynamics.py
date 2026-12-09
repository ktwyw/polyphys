"""Animation 2: a Rouse chain wriggling in a solvent, with its slow and fast normal modes.

A bead-spring chain with friction and random kicks (polyphys.simulation.rouse_dynamics) is shown in x-y
projection; the trail marks its centre of mass, which diffuses with D = kT/(N zeta). Below, the x components of
the Rouse modes X_1 and X_3 show that the whole-chain mode fluctuates slowly (tau_1 = tau_R) while the p = 3
mode is 9 times faster (tau_p = tau_R / p^2, Week 11; showcase/advanced/a02). A longer run of the same
simulator checks tau_1 from the end-to-end vector autocorrelation. Saves rouse_chain_dynamics.gif.

# requires: numpy, matplotlib, pillow
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from polyphys import simulation, viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
N, dt = 24, 0.01  # beads; reduced units kT = zeta = b = 1
tau_R = simulation.rouse_time_reduced(N)
n_frames = 40 if QUICK else 96
t_show = 3 * tau_R
every = int(t_show / dt / n_frames)
traj = simulation.rouse_dynamics(N, n_frames * every, dt=dt, seed=4, record_every=every)
times = np.arange(len(traj)) * every * dt
n_idx = np.arange(N)
modes = {p: np.cos(p * np.pi * (n_idx + 0.5) / N) / N for p in (1, 3)}
X = {p: traj[:, :, 0] @ c for p, c in modes.items()}
com = traj.mean(axis=1)

# Validation on a longer trajectory: <R(t).R(0)> = sum_(p odd) (8/p^2 pi^2) exp(-t p^2 / tau_R) ~ exp(-t/tau_1).
long_steps = int((60 if QUICK else 400) * tau_R / dt)
long = simulation.rouse_dynamics(N, long_steps, dt=dt, seed=5, record_every=10)
acf = simulation.end_to_end_autocorrelation(long, max_lag=int(3 * tau_R / (10 * dt)))
lag_t = np.arange(len(acf)) * 10 * dt
window = (lag_t > 0.3 * tau_R) & (acf > 0.1)
tau_1_sim = -1 / np.polyfit(lag_t[window], np.log(acf[window]), 1)[0]
r2 = float((((long[:, -1] - long[:, 0]) ** 2).sum(axis=1)).mean())
com_long = long.mean(axis=1)
lag = int(tau_R / (10 * dt))
D_sim = float(((com_long[lag:] - com_long[:-lag]) ** 2).sum(axis=1).mean()) / (6 * lag * 10 * dt)

print(f"Rouse chain: N = {N} beads, tau_R = {tau_R:.1f} zeta b^2/kT; check run of {long_steps * dt / tau_R:.0f} tau_R")
print(f"{'quantity':<36} {'simulation':>11} {'Rouse theory':>13}")
print(f"{'<R^2> / b^2 (N - 1 springs)':<36} {r2:>11.1f} {N - 1:>13.1f}")
print(f"{'tau_1 from <R(t).R(0)>':<36} {tau_1_sim:>11.1f} {tau_R:>13.1f}")
print(f"{'centre-of-mass D':<36} {D_sim:>11.4f} {1 / N:>13.4f}")
print(
    "A single long trajectory gives ~10-20 % statistical uncertainty on tau_1 and D (see advanced/a02 for ensembles)."
)

with viz.style("slides"):
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_axes((0.08, 0.36, 0.84, 0.56))
    axm = fig.add_axes((0.12, 0.09, 0.82, 0.2))
    c0 = com.mean(axis=0)
    span = 1.08 * max(np.abs(traj[:, :, :2] - c0[:2]).max(), 1.0)
    ax.set(xlim=(c0[0] - span * 1.4, c0[0] + span * 1.4), ylim=(c0[1] - span, c0[1] + span), xticks=[], yticks=[])
    ax.set_aspect("equal", adjustable="box")
    (trail,) = ax.plot([], [], "-", color="0.6", lw=1.0)
    (bonds,) = ax.plot([], [], "-", color="0.25", lw=1.4, zorder=2)
    beads = ax.scatter(
        traj[0, :, 0], traj[0, :, 1], c=n_idx, cmap="viridis", s=45, zorder=3, edgecolors="k", linewidths=0.4
    )
    (cm,) = ax.plot([], [], "+", color=viz.COLORS["vermillion"], ms=12, mew=2, zorder=4)
    label = ax.text(0.02, 0.96, "", transform=ax.transAxes, va="top", fontsize=11)
    ax.set_title(f"Rouse chain, N = {N} beads", fontsize=13)
    sc = {p: 2.5 * X[p].std() for p in X}  # each mode scaled by its own amplitude
    axm.plot(times / tau_R, X[1] / sc[1], color=viz.COLORS["blue"], lw=1.2, alpha=0.25)
    axm.plot(times / tau_R, X[3] / sc[3], color=viz.COLORS["orange"], lw=1.2, alpha=0.25)
    (m1,) = axm.plot([], [], color=viz.COLORS["blue"], lw=1.8, label=r"$X_1$ (slow, $\tau_R$)")
    (m4,) = axm.plot([], [], color=viz.COLORS["orange"], lw=1.8, label=r"$X_3$ ($\tau_R/9$)")
    axm.set(xlim=(0, times[-1] / tau_R), ylim=(-1.3, 1.6), yticks=[])
    axm.set_xlabel(r"$t / \tau_R$", fontsize=11, labelpad=1)
    axm.tick_params(labelsize=9)
    axm.legend(loc="upper right", fontsize=8, ncol=2)

    def draw(i):
        r = traj[i]
        bonds.set_data(r[:, 0], r[:, 1])
        beads.set_offsets(r[:, :2])
        trail.set_data(com[: i + 1, 0], com[: i + 1, 1])
        cm.set_data([com[i, 0]], [com[i, 1]])
        label.set_text(f"t = {times[i] / tau_R:4.2f} " + r"$\tau_R$")
        m1.set_data(times[: i + 1] / tau_R, X[1][: i + 1] / sc[1])
        m4.set_data(times[: i + 1] / tau_R, X[3][: i + 1] / sc[3])
        return bonds, beads, trail, cm, label, m1, m4

    anim = FuncAnimation(fig, draw, frames=len(traj), blit=False)
    anim.save("rouse_chain_dynamics.gif", writer=PillowWriter(fps=12), dpi=80)
    fig.savefig("rouse_chain_dynamics_final.png", dpi=150)
size_mb = os.path.getsize("rouse_chain_dynamics.gif") / 1e6
print(f"Saved rouse_chain_dynamics.gif ({len(traj)} frames, {size_mb:.1f} MB) and rouse_chain_dynamics_final.png")
