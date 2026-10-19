"""Advanced 3: the Flory-Huggins phase diagram of polystyrene in cyclohexane, from short to very long chains.

Polystyrene dissolves in cyclohexane only above an upper critical solution temperature (UCST) that rises
towards the theta temperature (34.5 degC) as the chains get longer. With chi(T) = A + B/T we solve the
common-tangent binodal and the spinodal across molar masses, locate the critical point numerically, check
the coexisting phases (equal exchange chemical potentials), the mean-field exponent beta = 1/2 of the
coexistence curve, and do the Shultz-Flory extrapolation 1/T_c = (1/theta)[1 + (1/psi_1)(1/sqrt(N) + 1/2N)]
(Shultz & Flory, JACS 74, 4760 (1952); R&C sec. 4.6) that recovers theta and the entropy parameter psi_1.
Saves flory_huggins_phase_diagram.pdf/.png.

# requires: numpy, matplotlib
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from polyphys import solutions, viz  # noqa: E402
from polyphys.polymers import CHI_PARAMETERS  # noqa: E402
from polyphys.solvers import minimize_scalar  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
t_start = time.perf_counter()

model = CHI_PARAMETERS[("PS", "cyclohexane")]  # chi = A + B / T
A, B = model.A, model.B
theta = model.theta_temperature
psi_1 = 0.5 - A  # entropy-of-dilution parameter: chi = 1/2 - psi_1 (1 - theta / T)
rho_ps, V_solvent = 1.05, 108.7  # PS density near 300 K [g/cm^3], cyclohexane molar volume [cm^3/mol]
masses = [4.36e4, 8.9e4, 2.5e5, 1.27e6] if QUICK else [2.0e4, 4.36e4, 8.9e4, 2.5e5, 1.27e6, 1.0e7]
n_temps = 12 if QUICK else 40


def chi_of_T(T):
    return model.chi(T)


def T_of_chi(chi):
    return B / (chi - A)


def lattice_N(M):
    """Chain length in lattice sites (one site = one solvent molecule): N = M v_bar / V_1."""
    return M / (rho_ps * V_solvent)


print(
    f"PS / cyclohexane: chi = {A} + {B}/T  ->  theta = {theta:.1f} K ({theta - 273.15:.1f} degC), psi_1 = {psi_1:.4f}"
)
print(
    f"{'M [g/mol]':>10} {'N':>7} {'phi_c num':>10} {'formula':>8} {'T_c num [K]':>12} {'formula':>8}"
    f" {'beta':>6} {'max |d mu|':>10}"
)
results = []
for M in masses:
    N = lattice_N(M)
    phi_c, chi_c = solutions.critical_point(N)
    Tc_formula = T_of_chi(chi_c)
    # numerical critical point: the highest point of the spinodal curve T_s(phi) (independent of the formulas)
    phi_num = minimize_scalar(lambda p, N=N: -T_of_chi(solutions.spinodal_chi(p, N)), 1e-4, 0.5, tol=1e-12)
    Tc_num = T_of_chi(solutions.spinodal_chi(phi_num, N))
    dT = np.geomspace(0.003, 20.0, n_temps)  # depth of the quench below T_c
    temps, bin_lo, bin_hi, sp_lo, sp_hi, dmu = [], [], [], [], [], []
    for d in dT:
        T = Tc_num - d
        chi = chi_of_T(T)
        try:
            b = solutions.binodal(N, chi)
        except ValueError:  # extremely close to the critical point the bracketing can fail; skip that point
            continue
        s = solutions.spinodal_compositions(N, chi)
        if b is None or s is None:
            continue
        # coexistence check: equal exchange chemical potentials of solvent and polymer in both phases
        mu_s = [solutions.solvent_chemical_potential(p, N, chi) for p in b]
        mu_p = [solutions.polymer_chemical_potential(p, N, chi) / N for p in b]  # per segment
        dmu.append(max(abs(mu_s[1] - mu_s[0]), abs(mu_p[1] - mu_p[0])))
        temps.append(T)
        bin_lo.append(b[0])
        bin_hi.append(b[1])
        sp_lo.append(s[0])
        sp_hi.append(s[1])
    temps, bin_lo, bin_hi = np.array(temps), np.array(bin_lo), np.array(bin_hi)
    near = (Tc_num - temps) < 0.1  # mean-field critical region: phi'' - phi' ~ (T_c - T)^beta
    beta = np.polyfit(np.log(Tc_num - temps[near]), np.log(bin_hi[near] - bin_lo[near]), 1)[0]
    results.append(dict(M=M, N=N, phi_c=phi_c, Tc=Tc_num, T=temps, b=(bin_lo, bin_hi), s=(sp_lo, sp_hi)))
    print(
        f"{M:>10.3g} {N:>7.0f} {phi_num:>10.4f} {phi_c:>8.4f} {Tc_num:>12.2f} {Tc_formula:>8.2f}"
        f" {beta:>6.3f} {max(dmu):>10.1e}"
    )

# Shultz-Flory plot: 1/T_c is linear in (1/sqrt(N) + 1/(2N)); intercept 1/theta, slope 1/(theta psi_1).
x_sf = np.array([1 / np.sqrt(r["N"]) + 1 / (2 * r["N"]) for r in results])
y_sf = np.array([1 / r["Tc"] for r in results])
slope, intercept = np.polyfit(x_sf, y_sf, 1)
theta_fit, psi_fit = 1 / intercept, intercept / slope

r_ref = results[masses.index(2.5e5)]
k = int(np.argmin(np.abs((r_ref["Tc"] - r_ref["T"]) - 5.0)))
print()
print(f"Coexisting phases of M = 250 kg/mol at T_c - {r_ref['Tc'] - r_ref['T'][k]:.1f} K:")
print(f"  dilute phase phi' = {r_ref['b'][0][k]:.2e}, concentrated phase phi'' = {r_ref['b'][1][k]:.3f}")
print()
print(f"{'Shultz-Flory extrapolation':<32} {'fit':>10} {'model input':>12}")
print(f"{'theta [K]':<32} {theta_fit:>10.2f} {theta:>12.2f}")
print(f"{'psi_1':<32} {psi_fit:>10.4f} {psi_1:>12.4f}")
print("The critical point slides to phi_c ~ N^(-1/2) -> 0 and T_c -> theta as N grows: theta is the critical point")
print("of an infinitely long chain. Real PS/cyclohexane cloud points give a larger psi_1 (T_c closer to theta)")
print("because the true chi depends on concentration - a known limitation of the single-parameter FH model")
print("(here the shortest chains are even predicted to demix below the 6.5 degC freezing point of cyclohexane).")

with viz.style("paper"):
    fig, (ax1, ax2, ax3) = viz.figure("double", aspect=0.34, ncols=3)
    colors = viz.CYCLE
    for i, r in enumerate(results):
        c = colors[i % len(colors)]
        tc = r["T"] - 273.15
        top = r["Tc"] - 273.15
        ax1.plot(
            np.r_[r["b"][0][::-1], r["phi_c"], r["b"][1]],
            np.r_[tc[::-1], top, tc],
            "-",
            color=c,
            label=f"{r['M'] / 1e3:g} kg/mol",
        )
        ax1.plot(np.r_[r["s"][0][::-1], r["phi_c"], r["s"][1]], np.r_[tc[::-1], top, tc], "--", color=c, lw=0.7)
        ax1.plot(r["phi_c"], top, "o", color=c, ms=3)
    ax1.axhline(theta - 273.15, color="k", lw=0.6, ls=":")
    ax1.text(0.012, theta - 273.15 + 0.6, rf"$\theta$ = {theta - 273.15:.1f} $^\circ$C", fontsize="x-small")
    ax1.set(xlabel=r"polymer volume fraction $\phi$", ylabel=r"$T$ [$^\circ$C]", xlim=(0, 0.3))
    ax1.legend(loc="center right", fontsize="xx-small", title="binodal (—), spinodal (--)", title_fontsize="xx-small")
    xx = np.linspace(0, x_sf.max() * 1.05, 50)
    ax2.plot(x_sf, 1e3 * y_sf, "o", color=viz.COLORS["vermillion"], ms=4, label="numerical $T_c$")
    ax2.plot(xx, 1e3 * (intercept + slope * xx), "k-", lw=0.8, label=rf"fit: $\theta$ = {theta_fit:.1f} K")
    ax2.set(xlabel=r"$1/\sqrt{N} + 1/(2N)$", ylabel=r"$1000 / T_c$ [K$^{-1}$]")
    ax2.legend(loc="upper left", fontsize="x-small")
    ax2.set_title("Shultz-Flory plot", fontsize="small")
    for i, r in enumerate(results):
        ax3.loglog(r["Tc"] - r["T"], r["b"][1] - r["b"][0], "-", color=colors[i % len(colors)])
    dd = np.geomspace(3e-3, 20.0, 10)
    ax3.loglog(dd, 0.008 * dd**0.5, "k:", lw=0.8)
    ax3.text(0.5, 0.008 * 0.5**0.5 * 0.45, r"$\propto (T_c - T)^{1/2}$", fontsize="x-small")
    ax3.set(xlabel=r"$T_c - T$ [K]", ylabel=r"$\phi'' - \phi'$")
    ax3.set_title("width of the coexistence curve", fontsize="small")
    viz.label_panels([ax1, ax2, ax3], y=1.03)
    files = viz.savefig(fig, "flory_huggins_phase_diagram")
print("Saved", ", ".join(str(f) for f in files))
print(f"Run time {time.perf_counter() - t_start:.1f} s")
