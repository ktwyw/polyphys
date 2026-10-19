"""Example 19 - Phase diagram of polystyrene in cyclohexane: binodal and spinodal versus temperature.

Cyclohexane is a theta solvent for polystyrene at 34.5 degC; below it the solution has an upper
critical solution temperature. With chi(T) = 1/2 - psi (1 - theta/T) (theta = 307.2 K, psi = 1.056
from the Shultz-Flory analysis of Example 18), Flory-Huggins theory gives the coexistence curve
(binodal, common tangent) and the stability limit (spinodal, d^2 f/d phi^2 = 0) for each chain length.
The curves are strongly asymmetric: the critical point sits at phi_c = 1/(1 + sqrt N), a few percent.
Saves phase_diagram_ps_cyclohexane.png.

Reading: R&C Sections 4.4-4.6; Hiemenz & Lodge Section 7.5; Shultz & Flory, JACS 74, 4760 (1952).
# requires: matplotlib
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polyphys.real_chain import chi_from_theta
from polyphys.solutions import binodal, critical_point, spinodal_compositions
from polyphys.viz import CYCLE

THETA, PSI = 307.2, 1.056  # K, -; Shultz-Flory parameters for PS/cyclohexane
A = 0.5 - PSI  # entropic part of chi = A + B/T
B = PSI * THETA  # K
V1, V_BAR = 108.7, 0.952  # cyclohexane molar volume [cm^3/mol], PS specific volume [mL/g]
T_FREEZE = 279.65  # K, freezing point of cyclohexane
masses = [2.0e4, 1.0e5, 4.0e5, 2.0e6]  # g/mol

print(
    f"chi(T) = {A:.3f} + {B:.1f}/T  (theta = {THETA - 273.15:.2f} degC); check chi(theta) = {chi_from_theta(THETA, THETA, A):.3f}\n"
)
print(f"{'M [g/mol]':>10} {'N':>6} {'phi_c':>7} {'chi_c':>7} {'T_c [degC]':>11}   binodal at T_c - 5 K (phi', phi'')")

curves = []
for M in masses:
    N = M * V_BAR / V1
    phi_c, chi_c = critical_point(N)
    tc = B / (chi_c - A)
    t_low = T_FREEZE
    chi_max = A + B / t_low
    bin_lo, bin_hi, sp_lo, sp_hi, temps = [], [], [], [], []
    n = 60
    for i in range(1, n + 1):
        chi = chi_c + (chi_max - chi_c) * (i / n) ** 2  # dense near the critical point
        b, s = binodal(N, chi), spinodal_compositions(N, chi)
        bin_lo.append(b[0])
        bin_hi.append(b[1])
        sp_lo.append(s[0])
        sp_hi.append(s[1])
        temps.append(B / (chi - A) - 273.15)
    curves.append((M, N, phi_c, tc - 273.15, bin_lo, bin_hi, sp_lo, sp_hi, temps))
    b5 = binodal(N, A + B / (tc - 5.0))
    print(f"{M:>10.0e} {N:>6.0f} {phi_c:>7.4f} {chi_c:>7.4f} {tc - 273.15:>11.2f}   {b5[0]:.2e}, {b5[1]:.3f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
for ax, logx in zip(axes, (False, True)):
    for color, (M, _N, phi_c, tc, bl, bh, sl, sh, ts) in zip(CYCLE, curves):
        ax.plot(bl[::-1] + [phi_c] + bh, ts[::-1] + [tc] + ts, color=color, label=f"M = {M / 1e3:,.0f} kg/mol")
        ax.plot(sl[::-1] + [phi_c] + sh, ts[::-1] + [tc] + ts, "--", color=color, lw=0.9)
        ax.plot(phi_c, tc, "o", color=color, ms=4)
    ax.axhline(THETA - 273.15, color="0.3", lw=0.8, ls=":")
    ax.text(
        0.98,
        THETA - 273.15 + 0.4,
        r"$\theta$ = 34.1 $^\circ$C",
        ha="right",
        va="bottom",
        transform=ax.get_yaxis_transform(),
        fontsize=8,
    )
    ax.set_ylim(T_FREEZE - 273.15, THETA - 273.15 + 3)
    ax.set_xlabel(r"polymer volume fraction $\phi$")
    ax.set_ylabel(r"temperature [$^\circ$C]")
    ax.grid(alpha=0.3, which="both")
    if logx:
        ax.set_xscale("log")
        ax.set_xlim(1e-8, 1)
        ax.set_title("log scale: the dilute branch")
    else:
        ax.set_xlim(0, 0.3)
        ax.set_title("binodal (solid) and spinodal (dashed)")
        ax.legend(fontsize=8, loc="upper right", bbox_to_anchor=(1.0, 0.93))
fig.suptitle("Polystyrene in cyclohexane, Flory-Huggins with Shultz-Flory chi(T)", fontsize=10)
fig.tight_layout()
fig.savefig("phase_diagram_ps_cyclohexane.png", dpi=150)

print("\nWhat this means: the two-phase region sits under a skewed dome whose top (T_c, phi_c) moves up")
print("towards theta and left towards phi = 0 as M grows. A few kelvin below T_c the dilute phase is")
print("almost pure solvent while the concentrated phase holds 7-18 % polymer.")
print("(Real PS/cyclohexane has phi_c about twice the FH value and a flatter dome: chi depends on phi.)")
print("\nSaved phase_diagram_ps_cyclohexane.png")
