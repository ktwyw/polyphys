"""Publication figure 2: Flory-Huggins phase separation, from free-energy curve to phase diagram.

(a) Free energy of mixing of a symmetric blend (N_A = N_B = 100) for increasing chi N; above
chi N = 2 the curve develops two minima and the common tangent (here horizontal by symmetry) picks
the coexisting compositions (binodal, filled circles); the inflection points are the spinodal.
(b) Upper-critical-solution-temperature phase diagrams of polystyrene in cyclohexane for three molar
masses, using chi(T) = 0.2035 + 91.2 K / T from the polymer database (theta = 34.5 degC). The critical
point moves towards phi -> 0 and T -> theta as N grows (phi_c ~ N^-1/2, theta - T_c ~ N^-1/2).

Demonstrates: annotating a construction (tangent, inflection points) on a curve, a temperature axis
in degC with a reference line, shaded two-phase regions, and pairing a mechanism panel with a data-space
panel. Saves fig_phase_diagram.*

# requires: matplotlib, numpy
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from polyphys import viz  # noqa: E402
from polyphys.polymers import CHI_PARAMETERS  # noqa: E402
from polyphys.solutions import (  # noqa: E402
    binodal,
    critical_point,
    free_energy_of_mixing,
    spinodal_compositions,
    theta_temperature,
)

N_BLEND = 100
V_SOLVENT = 108.7  # cm^3/mol, cyclohexane: one lattice site
V_SPECIFIC_PS = 1 / 1.05  # cm^3/g, polystyrene at room temperature
model = CHI_PARAMETERS[("PS", "cyclohexane")]
theta = theta_temperature(model.A, model.B)

with viz.style("paper"):
    fig, (ax1, ax2) = viz.figure("double", aspect=0.40, ncols=2)

    # (a) f(phi) of a symmetric blend with the common tangent
    phis = np.linspace(1e-4, 1 - 1e-4, 600)
    colors = [viz.COLORS["sky"], viz.COLORS["black"], viz.COLORS["orange"], viz.COLORS["vermillion"]]
    for chi_n, color in zip((1.5, 2.0, 2.5, 3.0), colors):
        chi = chi_n / N_BLEND
        f = [N_BLEND * free_energy_of_mixing(p, N_BLEND, chi, N_BLEND) for p in phis]
        ax1.plot(phis, f, color=color, lw=1.3 if chi_n == 2.0 else 1.1)
        ax1.text(
            0.5, f[300] + 0.012, rf"$\chi N$ = {chi_n:g}", ha="center", va="bottom", fontsize="x-small", color=color
        )
        b = binodal(N_BLEND, chi, N_BLEND)
        s = spinodal_compositions(N_BLEND, chi, N_BLEND)
        if b:
            fb = N_BLEND * free_energy_of_mixing(b[0], N_BLEND, chi, N_BLEND)
            ax1.plot([0.0, 1.0], [fb, fb], ":", color=color, lw=0.8)  # common tangent
            ax1.plot(b, [fb, fb], "o", ms=3.5, color=color, zorder=5)
            fs = [N_BLEND * free_energy_of_mixing(p, N_BLEND, chi, N_BLEND) for p in s]
            ax1.plot(s, fs, "x", ms=4, mew=1.0, color=color, zorder=5)
    ax1.text(0.97, -0.43, "dotted: common tangent\n● binodal   × spinodal", ha="right", fontsize="x-small", color="0.3")
    ax1.set(
        xlabel=r"volume fraction $\phi_A$",
        ylabel=r"$N\,\Delta F_{mix} / (k_B T)$ per site",
        xlim=(0, 1),
        ylim=(-0.47, 0.13),
    )
    ax1.set_title(rf"symmetric blend, $N_A = N_B$ = {N_BLEND}", fontsize="small")

    # (b) T-phi phase diagrams of PS in cyclohexane
    for M, color in zip((1e5, 4e5, 2e6), (viz.COLORS["blue"], viz.COLORS["green"], viz.COLORS["vermillion"])):
        N = M * V_SPECIFIC_PS / V_SOLVENT
        phi_c, chi_c = critical_point(N)
        t_c = model.B / (chi_c - model.A)
        temps = t_c - 45 * np.linspace(0, 1, 60)[1:] ** 1.6
        rows = []
        for t in temps:
            chi = model.chi(t)
            rows.append((t - 273.15, *binodal(N, chi), *spinodal_compositions(N, chi)))
        tc_c = t_c - 273.15
        tt, b_lo, b_hi, s_lo, s_hi = (np.array(c) for c in zip(*rows))
        x_b = np.concatenate([b_lo[::-1], [phi_c], b_hi])
        y_b = np.concatenate([tt[::-1], [tc_c], tt])
        ax2.fill_between(x_b, y_b, -40, color=color, alpha=0.08, lw=0)
        ax2.plot(x_b, y_b, color=color, label=f"M = {M / 1e3:.0f} kg/mol, N = {N:.0f}: $T_c$ = {t_c - 273.15:.1f} °C")
        ax2.plot(np.concatenate([s_lo[::-1], [phi_c], s_hi]), y_b, "--", color=color, lw=0.8)
        ax2.plot(phi_c, tc_c, "o", ms=4, color=color, mec="k", mew=0.5, zorder=5)
    ax2.axhline(theta - 273.15, ls=":", color="0.3", lw=0.8)
    ax2.text(0.003, theta - 273.15 + 0.8, rf"$\Theta$ = {theta - 273.15:.1f} °C", ha="left", fontsize="x-small")
    ax2.text(0.046, -12, "two phases", ha="center", fontsize="x-small", color="0.2")
    ax2.text(0.12, 36.5, "one phase", ha="center", fontsize="x-small", color="0.3")
    ax2.set(xlabel=r"polymer volume fraction $\phi$", ylabel="temperature [°C]", xlim=(0, 0.16), ylim=(-15, 58))
    ax2.set_title("PS / cyclohexane, Flory-Huggins (dashed: spinodal)", fontsize="small")
    ax2.legend(loc="upper right")

    viz.label_panels([ax1, ax2], x=-0.13, y=1.02)
    files = viz.savefig(fig, "fig_phase_diagram", ("pdf", "png", "svg"))

print(f"theta temperature of PS/cyclohexane: {theta - 273.15:.1f} degC")
print(f"{'M [kg/mol]':>11} {'N':>7} {'phi_c':>7} {'chi_c':>7} {'T_c [degC]':>11}")
for M in (1e5, 4e5, 2e6):
    N = M * V_SPECIFIC_PS / V_SOLVENT
    phi_c, chi_c = critical_point(N)
    print(f"{M / 1e3:11.0f} {N:7.0f} {phi_c:7.4f} {chi_c:7.4f} {model.B / (chi_c - model.A) - 273.15:11.1f}")
print("Mean-field theory puts T_c 10-15 K too low and the curves too narrow; the trend with M is right.")
print("Saved", ", ".join(str(f) for f in files))
