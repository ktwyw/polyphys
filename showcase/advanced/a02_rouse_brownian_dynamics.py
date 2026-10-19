"""Advanced 2: Brownian dynamics of bead-spring chains - the Rouse model tested mode by mode.

The Rouse model (1953) describes an unentangled chain as N beads with friction zeta joined by harmonic
springs k = 3 kT / b^2, with no hydrodynamic interactions. Its normal modes X_p relax independently with
tau_p = tau_1 / p^2 (continuum limit; discrete chain: tau_p = zeta / [4 k sin^2(p pi / 2N)]), the centre of
mass diffuses with D = kT / (N zeta), and an inner monomer is subdiffusive, <dr^2> = (12 kT b^2 t / (pi zeta))^(1/2)
for tau_0 < t < tau_R (Doi & Edwards 1986, sec. 4.3; R&C sec. 8.4). We integrate an ensemble of chains with the
Euler-Maruyama scheme in numpy and validate all three predictions. Saves rouse_brownian_dynamics.pdf/.png.

# requires: numpy, matplotlib
"""

import os
import time

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from polyphys import dynamics, simulation, viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(7)
t_start = time.perf_counter()

# Reduced units: kT = zeta = b = 1, so k_spring = 3 and the bead time scale tau_0 = zeta b^2 / kT = 1.
N = 16 if QUICK else 48  # beads per chain
M = 128 if QUICK else 192  # independent chains integrated in parallel
k_spring, zeta, kT = 3.0, 1.0, 1.0
dt = 0.02  # stable: dt k lambda_max / zeta = 0.24 < 2
tau_R = simulation.rouse_time_reduced(N, k_spring, zeta, kT)  # = zeta N^2 b^2 / (3 pi^2 kT)
t_total = (12 if QUICK else 18) * tau_R
steps = int(t_total / dt)
record = 10  # store modes and centre of mass every 10 steps (0.2 time units)
P = 6  # number of Rouse modes analysed

n_idx = np.arange(N)
modes = np.cos(np.outer(np.arange(1, P + 1), np.pi * (n_idx + 0.5) / N)) / N  # (P, N) Rouse transform
inner = slice(N // 2 - N // 8, N // 2 + N // 8)  # inner beads, far from the free ends

# Equilibrium start: harmonic springs give Gaussian bonds with <l^2> = b^2 = 3 kT / k exactly.
r = np.cumsum(rng.normal(scale=np.sqrt(kT / k_spring), size=(M, N, 3)), axis=1)
r0_inner = r[:, inner].copy()
msd_steps = np.unique(np.geomspace(1, steps, 60).astype(int))
msd_t, msd_mono = [], []
X = np.empty(((steps + record - 1) // record, M, P, 3), dtype=np.float32)
com = np.empty(((steps + record - 1) // record, M, 3))
noise = np.sqrt(2 * kT * dt / zeta)
for step in range(steps):
    if step % record == 0:
        X[step // record] = np.einsum("pn,mnd->mpd", modes, r)
        com[step // record] = r.mean(axis=1)
    bond = r[:, 1:] - r[:, :-1]
    f = np.zeros_like(r)
    f[:, :-1] += k_spring * bond
    f[:, 1:] -= k_spring * bond
    r += dt / zeta * f + noise * rng.normal(size=r.shape)
    if step + 1 in msd_steps:  # monomer MSD from the (equilibrium) starting configuration
        msd_t.append((step + 1) * dt)
        msd_mono.append(float(((r[:, inner] - r0_inner) ** 2).sum(axis=2).mean()))
msd_t, msd_mono = np.array(msd_t), np.array(msd_mono)
t_rec = np.arange(len(X)) * record * dt


def autocorrelation(x):
    """Normalised <x(t0 + t) . x(t0)> averaged over time origins and chains (FFT along the time axis)."""
    n = x.shape[0]
    fx = np.fft.rfft(x, n=2 * n, axis=0)
    acf = np.fft.irfft(fx * np.conj(fx), axis=0)[:n].sum(axis=-1).mean(axis=-1)
    acf /= n - np.arange(n)
    return acf / acf[0]


print(
    f"Rouse chains: N = {N} beads, {M} chains, tau_R = {tau_R:.1f} (units zeta b^2 / kT), run = {t_total / tau_R:.0f} tau_R"
)
print(f"{'p':>3} {'tau_p simulated':>16} {'discrete exact':>15} {'tau_1/p^2':>10} {'<X_p^2> sim':>12} {'theory':>8}")
tau_fit = []
acfs = {}
for p in range(1, P + 1):
    acf = autocorrelation(X[:, :, p - 1, :].astype(float))
    acfs[p] = acf
    window = (acf < 0.9) & (acf > 0.15) & (np.arange(len(acf)) < np.argmax(acf < 0.15))
    slope = np.polyfit(t_rec[window], np.log(acf[window]), 1)[0]
    tau_fit.append(-1 / slope)
    tau_chain = zeta / (4 * k_spring * np.sin(p * np.pi / (2 * N)) ** 2)  # discrete chain, exact in time
    tau_exact = -dt / np.log(1 - dt / tau_chain)  # ... and including the finite Euler time step
    x2 = float((X[:, :, p - 1, :].astype(float) ** 2).sum(axis=-1).mean())
    x2_theory = 3 * kT * tau_chain / (N * zeta * (2 - dt / tau_chain))  # equipartition (Euler-corrected), 3D
    print(
        f"{p:>3} {tau_fit[-1]:>16.2f} {tau_exact:>15.2f} {dynamics.rouse_mode_time(p, tau_R):>10.2f}"
        f" {x2:>12.4f} {x2_theory:>8.4f}"
    )
tau_fit = np.array(tau_fit)
slope_p = np.polyfit(np.log(np.arange(1, P + 1)), np.log(tau_fit), 1)[0]

# Centre-of-mass diffusion, averaged over time origins up to tau_R/2... 5 tau_R.
lags = np.unique(np.geomspace(1, len(com) // 3, 25).astype(int))
msd_com = np.array([((com[lag:] - com[:-lag]) ** 2).sum(axis=-1).mean() for lag in lags])
D_sim = np.polyfit(lags * record * dt, msd_com, 1)[0] / 6
D_theory = kT / (N * zeta)  # dynamics.rouse_diffusion gives the same in SI units

mid = (msd_t > 2.0) & (msd_t < max(0.25 * tau_R, 4.0))  # tau_0 << t << tau_R window
expo = np.polyfit(np.log(msd_t[mid]), np.log(msd_mono[mid]), 1)[0]
amp = float(np.mean(msd_mono[mid] / np.sqrt(msd_t[mid])))
# Exact MSD of the inner beads for the discrete Rouse chain: 6 D t + sum over all N-1 internal modes.
pp_all = np.arange(1, N)
tau_all = zeta / (4 * k_spring * np.sin(pp_all * np.pi / (2 * N)) ** 2)
x2_all = 3 * kT * tau_all / (2 * N * zeta)
cos2 = np.cos(np.outer(pp_all, np.pi * (n_idx[inner] + 0.5) / N)) ** 2  # (modes, inner beads)
msd_exact = 6 * kT / (N * zeta) * msd_t + 8 * (
    (cos2.mean(axis=1) * x2_all)[None, :] * (1 - np.exp(-msd_t[:, None] / tau_all))
).sum(axis=1)
dev = float(np.sqrt(np.mean((msd_mono / msd_exact - 1) ** 2)))
amp_theory = np.sqrt(12 * kT * (3 * kT / k_spring) / (np.pi * zeta))

print()
print(f"{'quantity':<48} {'simulation':>11} {'Rouse theory':>13}")
print(f"{'exponent of tau_p ~ p^x':<48} {slope_p:>11.3f} {-2.0:>13.3f}")
print(f"{'tau_1 (end-to-end relaxation)':<48} {tau_fit[0]:>11.2f} {tau_R:>13.2f}")
print(f"{'centre-of-mass D = kT/(N zeta)':<48} {D_sim:>11.4f} {D_theory:>13.4f}")
print(f"{'inner-monomer MSD exponent':<48} {expo:>11.3f} {0.5:>13.3f}")
print(f"{'MSD / t^(1/2) vs (12 kT b^2 / pi zeta)^(1/2)':<48} {amp:>11.3f} {amp_theory:>13.3f}")
print(f"{'rms deviation of MSD from exact Rouse':<48} {dev:>11.3f} {0.0:>13.3f}")
print("Every mode is an independent exponential with tau_p ~ 1/p^2; the subdiffusive t^(1/2) regime is the")
print("signature of a monomer dragging its connected neighbours (the window is very short for N = 16 in quick mode).")

with viz.style("paper"):
    fig, (ax1, ax2, ax3) = viz.figure("double", aspect=0.33, ncols=3)
    for p in (1, 2, 3, 4):
        tt = t_rec[: int(4 * tau_fit[p - 1] / (record * dt))]
        ax1.semilogy(tt / tau_fit[0], acfs[p][: len(tt)], label=f"p = {p}")
        ax1.semilogy(tt / tau_fit[0], np.exp(-tt * p**2 / tau_R), "k:", lw=0.6)
    ax1.set(
        xlabel=r"$t / \tau_1$", ylabel=r"$\langle X_p(t)\cdot X_p(0)\rangle / \langle X_p^2\rangle$", ylim=(1e-2, 1.1)
    )
    ax1.legend(loc="upper right", fontsize="x-small")
    pp = np.arange(1, P + 1)
    ax2.loglog(pp, tau_fit, "o", color=viz.COLORS["vermillion"], ms=4, label="Brownian dynamics")
    ax2.loglog(pp, tau_R / pp**2, "k-", lw=0.8, label=r"$\tau_R / p^2$")
    ax2.set(xlabel="mode number $p$", ylabel=r"$\tau_p$ [$\zeta b^2/kT$]")
    ax2.set_xticks(pp, [str(p) for p in pp], minor=False)
    ax2.set_xticks([], minor=True)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.LogFormatter())
    ax2.legend(loc="upper right", fontsize="x-small")
    ax3.loglog(msd_t, msd_mono, "-", color=viz.COLORS["blue"], label="inner monomer")
    ax3.loglog(msd_t, msd_exact, "-", color="0.5", lw=0.6, label="exact discrete Rouse")
    ax3.loglog(lags * record * dt, msd_com, "-", color=viz.COLORS["green"], label="centre of mass")
    tt = np.geomspace(msd_t[0], msd_t[-1], 30)
    ax3.loglog(tt, amp_theory * np.sqrt(tt), "k:", lw=0.8, label=r"$(12 kT b^2 t/\pi\zeta)^{1/2}$")
    ax3.loglog(tt, 6 * D_theory * tt, "k--", lw=0.8, label=r"$6 D t$, $D = kT/N\zeta$")
    ax3.axvline(tau_R, color="0.6", lw=0.6)
    ax3.text(tau_R * 1.1, msd_mono[0] * 2, r"$\tau_R$", fontsize="small", color="0.4")
    ax3.set(xlabel=r"$t$ [$\zeta b^2/kT$]", ylabel=r"MSD [$b^2$]")
    ax3.legend(loc="upper left", fontsize="xx-small")
    viz.label_panels([ax1, ax2, ax3], y=1.03)
    files = viz.savefig(fig, "rouse_brownian_dynamics")
print("Saved", ", ".join(str(f) for f in files))
print(f"Run time {time.perf_counter() - t_start:.1f} s")
