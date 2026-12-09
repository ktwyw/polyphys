"""Advanced 6: the tube model - reptation, Doi-Edwards relaxation and eta ~ M^3 from a Monte Carlo of the tube.

In an entangled melt each chain is confined to a tube of Z = N/N_e segments of diameter a. It escapes by
reptation, 1D curvilinear diffusion with D_c = kT/(N zeta). The stress still carried at time t is the fraction
of the original tube not yet vacated, psi(t) = sum_(p odd) (8 / p^2 pi^2) exp(-p^2 t / tau_d), with
tau_d = L^2 / (pi^2 D_c) ~ N^3 (de Gennes 1971; Doi & Edwards 1978; R&C sec. 9.2). We simulate primitive chains
as 1D random walks in their tube, measure psi(t) and tau_d(N), and check the Doi-Edwards viscosity
eta = (pi^2/12) G_N tau_d and recoverable compliance J_e = 6 / (5 G_N) by integrating G(t) from polyphys.dynamics.
Saves tube_model_reptation.pdf/.png.

# requires: numpy, matplotlib
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from polyphys import POLYMERS, dynamics, viz  # noqa: E402

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(5)
t_start = time.perf_counter()


def de_survival(t_over_tau, modes=400):
    """Doi-Edwards tube survival function psi(t) = G(t) / G_N."""
    p = np.arange(1, 2 * modes, 2)[:, None]
    return (8 / (np.pi**2 * p**2) * np.exp(-(p**2) * np.atleast_1d(t_over_tau)[None, :])).sum(axis=0)


# ---------------------------------------------------------------------------- Monte Carlo of the tube
# Units: tube segment a = 1, monomer mobility kT/zeta = 1. A chain of N = Z N_e monomers has D_c = 1/N.
N_e = 20
Zs = [4, 8, 16] if QUICK else [4, 8, 16, 32, 64]
walkers = 1500 if QUICK else 6000
delta = 0.25  # curvilinear step = a/4


def reptation_mc(Z):
    """psi(t) for chains reptating in tubes of Z segments: 1D lattice walks of the chain along its tube.

    A part of the original tube survives while neither chain end has passed it, so the surviving length is
    L - (max s - min s) for the curvilinear displacement s(t); psi = <max(0, 1 - range / L)>.
    """
    N, L = Z * N_e, float(Z)
    D_c = 1.0 / N
    dt = delta**2 / (2 * D_c)
    s = np.zeros(walkers)
    s_max, s_min = np.zeros(walkers), np.zeros(walkers)
    psi = [1.0]
    while psi[-1] > 2e-3:
        s += delta * (2 * rng.integers(0, 2, size=walkers) - 1)
        np.maximum(s_max, s, out=s_max)
        np.minimum(s_min, s, out=s_min)
        psi.append(float(np.maximum(0.0, 1.0 - (s_max - s_min) / L).mean()))
    psi = np.array(psi)
    t = np.arange(len(psi)) * dt
    return t, psi, L**2 / (np.pi**2 * D_c)


print(f"Primitive-chain Monte Carlo: {walkers} chains per length, N_e = {N_e}, step a/4")
print(
    f"{'Z':>4} {'N':>6} {'tau_d from int psi':>19} {'terminal slope':>15} {'L^2/pi^2 D_c':>13} {'lattice (L+d)^2':>16}"
)
mc = {}
for Z in Zs:
    t, psi, tau_th = reptation_mc(Z)
    tau_int = 12 / np.pi**2 * _trapezoid(psi, t)  # int psi dt = (pi^2/12) tau_d
    late = (psi < 0.3) & (psi > 0.01)
    slope = np.polyfit(t[late], np.log(psi[late]), 1)[0]
    mc[Z] = (t, psi, tau_th, tau_int, -1 / slope)
    print(
        f"{Z:>4} {Z * N_e:>6} {tau_int:>19.4g} {-1 / slope:>15.4g} {tau_th:>13.4g} {tau_th * (1 + delta / Z) ** 2:>16.4g}"
    )
fitZ = [Z for Z in Zs if Z >= 8]
expo = np.polyfit(np.log([Z * N_e for Z in fitZ]), np.log([mc[Z][3] for Z in fitZ]), 1)[0]
# a lattice walk with step d escapes a tube of length L like a continuous walk in a tube of length ~ L + d
expo_corr = np.polyfit(np.log([Z * N_e for Z in fitZ]), np.log([mc[Z][3] / (1 + delta / Z) ** 2 for Z in fitZ]), 1)[0]

# ---------------------------------------------------------------------------- Doi-Edwards rheology
ps = POLYMERS["PS"]
G_N = 2.0e5  # plateau modulus of polystyrene [Pa] (R&C table 7.1)
tau_0 = 1.0e-9  # Kuhn-monomer relaxation time [s] - illustrative value for a melt well above T_g
Ne_ps = ps.entanglement_mass / ps.kuhn_mass
masses = np.geomspace(5e4, 2e6, 12)
taus = np.array([dynamics.reptation_time(tau_0, M / ps.kuhn_mass, Ne_ps) for M in masses])
etas = np.array([dynamics.reptation_viscosity(G_N, tau) for tau in taus])
eta_expo = np.polyfit(np.log(masses), np.log(etas), 1)[0]

tau_d = taus[masses.searchsorted(2e5)]
tt = np.geomspace(1e-6, 30, 4000) * tau_d
G = np.array([dynamics.reptation_modulus(x, G_N, tau_d) for x in tt])
eta_num = _trapezoid(G, tt)
J_e_num = _trapezoid(G * tt, tt) / eta_num**2
eta_lib = dynamics.reptation_viscosity(G_N, tau_d)

print()
print(f"{'check':<44} {'computed':>11} {'Doi-Edwards':>12}")
print(f"{'tau_d ~ N^x from the Monte Carlo (Z >= 8)':<44} {expo:>11.3f} {3.0:>12.3f}")
print(f"{'  ... with the lattice correction (L+d)^2':<44} {expo_corr:>11.3f} {3.0:>12.3f}")
t_l, psi_l = mc[Zs[-1]][:2]
late = (psi_l < 0.3) & (psi_l > 0.01)
amp = float(np.exp(np.polyfit(t_l[late], np.log(psi_l[late]), 1)[1]))
print(f"{'psi(t) terminal amplitude, Z = ' + str(Zs[-1]):<44} {amp:>11.3f} {8 / np.pi**2:>12.3f}")
print(f"{'eta_0 ~ M^x (library, PS)':<44} {eta_expo:>11.3f} {3.0:>12.3f}")
print(f"{'eta_0 = int G dt, M = 200 kg/mol [Pa s]':<44} {eta_num:>11.4g} {eta_lib:>12.4g}")
print(f"{'J_e G_N = G_N int t G dt / eta^2':<44} {J_e_num * G_N:>11.3f} {1.2:>12.3f}")
print(f"{'tau_d of PS 200 kg/mol (tau_0 = 1 ns, illustr.)':<44} {tau_d:>11.3g} s")
print("Pure reptation gives eta ~ M^3; real melts show M^3.4 because contour-length fluctuations and constraint")
print("release speed up the escape of shorter chains (and J_e G_N ~ 2-3 is measured instead of 1.2).")

with viz.style("paper"):
    fig, (ax1, ax2, ax3) = viz.figure("double", aspect=0.33, ncols=3)
    for i, Z in enumerate(Zs):
        t, psi, tau_th, *_ = mc[Z]
        step = max(1, len(t) // 300)
        ax1.semilogy(t[::step] / tau_th, psi[::step], "-", color=viz.CYCLE[i % 7], lw=1.0, label=f"Z = {Z}")
    xx = np.linspace(1e-3, 6, 300)
    ax1.semilogy(xx, de_survival(xx), "k:", lw=1.0, label="Doi-Edwards")
    ax1.set(xlabel=r"$t / \tau_d$", ylabel=r"tube survival $\psi(t) = G(t)/G_N$", ylim=(2e-3, 1.1), xlim=(0, 6))
    ax1.legend(loc="upper right", fontsize="xx-small")
    Ns = np.array([Z * N_e for Z in Zs])
    ax2.loglog(Ns, [mc[Z][3] for Z in Zs], "o", color=viz.COLORS["vermillion"], ms=4, label="Monte Carlo")
    ax2.loglog(Ns, [mc[Z][2] for Z in Zs], "k-", lw=0.8, label=r"$L^2/\pi^2 D_c \propto N^3$")
    ax2.set(xlabel="monomers per chain $N$", ylabel=r"$\tau_d$ [$\zeta a^2/kT$]")
    ax2.legend(loc="upper left", fontsize="x-small")
    w = np.geomspace(1e-3, 1e4, 200) / tau_d
    p = np.arange(1, 400, 2)[:, None]
    wt = w[None, :] * tau_d / p**2
    Gp = G_N * (8 / (np.pi**2 * p**2) * wt**2 / (1 + wt**2)).sum(axis=0)
    Gpp = G_N * (8 / (np.pi**2 * p**2) * wt / (1 + wt**2)).sum(axis=0)
    ax3.loglog(w * tau_d, Gp, color=viz.COLORS["blue"], label="$G'$")
    ax3.loglog(w * tau_d, Gpp, "--", color=viz.COLORS["vermillion"], label="$G''$")
    ax3.axhline(G_N, color="0.6", lw=0.6)
    ax3.text(2e-3, G_N * 1.3, r"$G_N^0$", fontsize="x-small", color="0.4")
    ax3.set(xlabel=r"$\omega \tau_d$", ylabel="modulus [Pa]", ylim=(G_N * 1e-5, G_N * 4))
    ax3.legend(loc="lower right", fontsize="x-small")
    ax3.set_title("Doi-Edwards, PS", fontsize="small")
    viz.label_panels([ax1, ax2, ax3], y=1.03)
    files = viz.savefig(fig, "tube_model_reptation")
print("Saved", ", ".join(str(f) for f in files))
print(f"Run time {time.perf_counter() - t_start:.1f} s")
