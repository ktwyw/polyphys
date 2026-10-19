"""Elementary Polymer Physics - Week 11 - Example 10: Brownian dynamics of a Rouse chain.

We integrate the Langevin equation of N beads joined by harmonic springs (spring constant k = 3 kT / b^2),
    zeta dr_i/dt = -k (2 r_i - r_{i-1} - r_{i+1}) + f_i(t),    <f f> = 2 zeta kT delta(t),
in reduced units b = kT = zeta = 1, and measure the end-to-end vector autocorrelation
    C(t) = <R(t).R(0)> / <R^2> = sum_{p odd} (8 / pi^2 p^2) exp(-p^2 t / tau_R)  ~  exp(-t / tau_R).
The fitted decay time should match tau_R = zeta N^2 b^2 / (3 pi^2 kT) and scale as N^2; the centre of
mass should diffuse with D = kT / (N zeta). Saves rouse_bd_autocorrelation.png.
Reading: R&C Section 8.4 (Eq. 8.37, 8.44); Doi & Edwards "The Theory of Polymer Dynamics" Section 4.1.

# requires: numpy, matplotlib
"""

import math
import os

import matplotlib.pyplot as plt
import numpy as np

from polyphys.simulation import end_to_end_autocorrelation, rouse_dynamics, rouse_time_reduced

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
DT, EVERY = 0.05, 4  # time step and recording interval (reduced units)
N_RUNS, RUN_LENGTH = (2, 50) if QUICK else (5, 100)  # independent chains, run length in units of tau_R


def theory(t: np.ndarray, tau_r: float) -> np.ndarray:
    return sum(8 / (math.pi**2 * p**2) * np.exp(-(p**2) * t / tau_r) for p in range(1, 60, 2))


print(f"Rouse chain Brownian dynamics: dt = {DT}, {N_RUNS} runs x {RUN_LENGTH} tau_R per chain length\n")
print(
    f"{'N':>4} {'tau_R theory':>12} {'tau_1 discrete':>15} {'tau fitted':>11} {'<R^2>/(N-1)b^2':>15} {'D_cm N zeta/kT':>15}"
)
results = []
for N in [8, 16, 32]:
    tau_r = rouse_time_reduced(N)  # continuous-chain formula zeta N^2 b^2 / (3 pi^2 kT)
    tau_1 = 1.0 / (4 * 3.0 * math.sin(math.pi / (2 * N)) ** 2)  # exact slowest mode of N discrete beads
    steps = int(RUN_LENGTH * tau_r / DT)
    max_lag = int(3 * tau_r / (DT * EVERY))
    corr, r2, dcm = [], [], []
    for seed in range(N_RUNS):
        traj = rouse_dynamics(N, steps, dt=DT, seed=100 * N + seed, record_every=EVERY)
        corr.append(end_to_end_autocorrelation(traj, max_lag=max_lag))
        r2.append(float(((traj[:, -1] - traj[:, 0]) ** 2).sum(axis=1).mean()))
        com = traj.mean(axis=1)
        lag = max(1, int(tau_r / (DT * EVERY)))  # MSD of the centre of mass at lag ~ tau_R, all time origins
        msd = float(((com[lag:] - com[:-lag]) ** 2).sum(axis=1).mean())
        dcm.append(msd / (6 * lag * DT * EVERY))
    c = np.mean(corr, axis=0)
    t = np.arange(len(c)) * DT * EVERY
    window = (t > 0.2 * tau_r) & (t < 1.5 * tau_r) & (c > 0.05)  # first mode dominates here
    tau_fit = -1.0 / np.polyfit(t[window], np.log(c[window]), 1)[0]
    results.append((N, tau_r, t, c, tau_fit))
    print(
        f"{N:>4} {tau_r:>12.2f} {tau_1:>15.2f} {tau_fit:>11.2f} {np.mean(r2) / (N - 1):>15.3f} {np.mean(dcm) * N:>15.3f}"
    )

x_n = np.polyfit(np.log([r[0] for r in results]), np.log([r[4] for r in results]), 1)[0]
print(f"\nFitted scaling of the decay time: tau ~ N^{x_n:.2f} (Rouse: N^2)")
print("Interpretation: the fitted decay time agrees with tau_R within the statistical noise (10-30 % for runs")
print("of 50-100 tau_R; it shrinks as 1/sqrt(run length)) and grows ~4x per doubling of N;")
print("<R^2> = (N - 1) b^2 (ideal chain) and D_cm = kT / (N zeta) (Rouse) within the same noise.")
print("A molecular simulation thus reproduces the analytical Rouse model - the basis for coarse-grained MD of melts.")

fig, ax = plt.subplots(figsize=(6.2, 4.4))
for (N, tau_r, t, c, _), col in zip(results, ["C0", "C1", "C2"]):
    ax.semilogy(t / tau_r, c, "o", ms=2.5, c=col, alpha=0.6, label=f"BD, N = {N}")
x = np.linspace(0, 3, 200)
ax.semilogy(x, theory(x, 1.0), "k-", lw=1.5, label=r"Rouse theory $\sum_{p\,odd} 8/(\pi^2 p^2)\,e^{-p^2 t/\tau_R}$")
ax.set(
    xlabel=r"$t / \tau_R$",
    ylabel=r"$\langle \mathbf{R}(t)\cdot\mathbf{R}(0)\rangle / \langle R^2 \rangle$",
    ylim=(0.02, 1.1),
)
ax.set_title("End-to-end vector autocorrelation of a Rouse chain")
ax.grid(alpha=0.3, which="both")
ax.legend(fontsize="small")
fig.tight_layout()
fig.savefig("rouse_bd_autocorrelation.png", dpi=150)
print("Saved rouse_bd_autocorrelation.png")
