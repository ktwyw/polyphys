"""Elementary Polymer Physics - Week 12 - Example 6: the Doi-Edwards stress relaxation modulus G(t).

After a step strain the stress is carried by the tube segments; it disappears as the chain reptates out of
the deformed tube. The fraction of tube still occupied at time t gives
    G(t) = G_N^0 (8 / pi^2) sum_{p odd} exp(-p^2 t / tau_rep) / p^2      (t > tau_e)
- an almost single exponential (81 % in the p = 1 mode). At t < tau_e the chain has not felt the tube and
G(t) follows the Rouse t^(-1/2) law of Week 11, here represented by the Rouse modes faster than tau_e.
From G(t): eta_0 = int G dt = (pi^2/12) G_N tau_rep and J_e^0 = int t G dt / eta_0^2 = 6 / (5 G_N).
Saves doi_edwards_gt.png.
Reading: R&C Section 9.3 (Eq. 9.24-9.30, Fig. 9.8); Doi & Edwards "The Theory of Polymer Dynamics" Ch. 7.

# requires: matplotlib
"""

import math

import matplotlib.pyplot as plt

from polyphys.constants import N_A, kT
from polyphys.dynamics import EntangledMelt
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T, zeta = 413.15, 1e-6  # 140 degC


def g_total(melt: EntangledMelt, t: float) -> float:
    """Rouse modes faster than tau_e (p >= Z) plus Doi-Edwards reptation."""
    nu_kt = ps.density * 1e3 * N_A / (melt.molar_mass * 1e-3) * kT(T)
    z = max(1, round(melt.Z))
    g_rouse = 0.0
    for p in range(z, int(melt.N) + 1):
        term = math.exp(-2 * p**2 * t / melt.tau_R)
        g_rouse += term
        if term < 1e-12:
            break
    return nu_kt * g_rouse + melt.relaxation_modulus(t)


melt = EntangledMelt(ps, 2e5, T, zeta)
G_N = melt.plateau_modulus
print(melt.summary(), "\n")
print(f"{'t [s]':>9} {'t / tau_rep':>11} {'G_DE [Pa]':>10} {'G total [Pa]':>13} {'G / G_N':>8} {'1st mode only':>14}")
for t in [melt.tau_0, 1e-3, melt.tau_e, 0.1, 1.0, 10.0, melt.tau_rep, 2 * melt.tau_rep, 5 * melt.tau_rep]:
    g_de = melt.relaxation_modulus(t)
    g1 = G_N * 8 / math.pi**2 * math.exp(-t / melt.tau_rep)
    print(
        f"{t:>9.2e} {t / melt.tau_rep:>11.2e} {g_de:>10.4g} {g_total(melt, t):>13.4g} {g_total(melt, t) / G_N:>8.3f} {g1:>14.4g}"
    )

# Moments of G(t): viscosity and steady-state compliance by numerical integration (log grid, trapezoid)
ts = [melt.tau_rep * 10 ** (k / 50) for k in range(-300, 76)]
gs = [melt.relaxation_modulus(t) for t in ts]
m0 = sum(0.5 * (gs[i] + gs[i + 1]) * (ts[i + 1] - ts[i]) for i in range(len(ts) - 1))
m1 = sum(0.5 * (ts[i] * gs[i] + ts[i + 1] * gs[i + 1]) * (ts[i + 1] - ts[i]) for i in range(len(ts) - 1))
print(f"\neta_0 = int G dt        = {m0:.3e} Pa s   (pi^2/12 G_N tau_rep = {melt.viscosity:.3e})")
print(f"J_e^0 = int t G dt / eta^2 = {m1 / m0**2:.3e} 1/Pa  (6 / (5 G_N)       = {1.2 / G_N:.3e})")
print(
    f"tau_w = eta_0 J_e^0     = {m1 / m0:.2f} s  = {m1 / m0 / melt.tau_rep:.3f} tau_rep (weight-average relaxation time)"
)
print("\nInterpretation: the entangled melt is a rubber (G = G_N) from tau_e to ~tau_rep, then relaxes almost as a")
print("single Maxwell element. Real melts relax more broadly (contour-length fluctuations, polydispersity),")
print("so measured G_N J_e^0 is 2-3 rather than 6/5.")

fig, ax = plt.subplots(figsize=(6.5, 4.6))
for M, col in [(1e5, "C0"), (2e5, "C1"), (5e5, "C2")]:
    m = EntangledMelt(ps, M, T, zeta)
    tt = [10 ** (k / 20) for k in range(-100, int(20 * math.log10(4 * m.tau_rep)))]
    ax.loglog(tt, [g_total(m, t) for t in tt], c=col, label=f"M = {M / 1e3:.0f} kg/mol (Z = {m.Z:.0f})")
ax.axhline(G_N, c="grey", ls="--", lw=0.8)
ax.axvline(melt.tau_e, c="grey", ls=":", lw=0.8)
ax.text(melt.tau_e * 1.3, 3e3, r"$\tau_e$")
ax.text(2e-5, G_N * 1.2, r"$G_N^0 = \frac{4}{5}\rho RT/M_e$")
ax.set(xlabel="t [s]", ylabel="G(t) [Pa]", ylim=(1e3, 1e7), title="Rouse + Doi-Edwards G(t), PS at 140 degC")
ax.grid(alpha=0.3, which="both")
ax.legend(loc="lower left", fontsize="small")
fig.tight_layout()
fig.savefig("doi_edwards_gt.png", dpi=150)
print("Saved doi_edwards_gt.png")
