"""Elementary Polymer Physics - Week 5 - Example 9: the phase diagram of a polymer solution (figure).

Two views of the same physics. (a) In the chi-phi plane the binodal and spinodal of a solution of
N = 1000 meet at the critical point; the diagram is strongly asymmetric, hugging the solvent axis.
(b) With chi(T) = A + B/T for PS in cyclohexane the same curves become cloud-point (binodal) curves
in the T-phi plane; longer chains have higher critical temperatures that approach theta from below.
Saves fh_phase_diagram.png. Reading: R&C Sections 4.4-4.5 (Figs 4.8-4.10); Hiemenz & Lodge Chapter 7.

# requires: matplotlib
"""

import matplotlib

matplotlib.use("Agg")

from polyphys import viz
from polyphys.constants import KELVIN_OFFSET
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import binodal, critical_point, spinodal_compositions

model = CHI_PARAMETERS[("PS", "cyclohexane")]
v_bar, v1 = 0.93, 108.7  # PS partial specific volume [cm3/g], cyclohexane molar volume [cm3/mol]
theta = model.theta_temperature

N = 1000
phi_c, chi_c = critical_point(N)
print(f"(a) N = {N}: critical point phi_c = {phi_c:.4f}, chi_c = {chi_c:.4f}")
print(f"{'chi':>6} {'binodal lo':>11} {'spinodal lo':>12} {'spinodal hi':>12} {'binodal hi':>11}")
for chi in (0.54, 0.56, 0.6, 0.65, 0.7):
    b, s = binodal(N, chi), spinodal_compositions(N, chi)
    print(f"{chi:>6.2f} {b[0]:>11.2e} {s[0]:>12.4f} {s[1]:>12.4f} {b[1]:>11.4f}")

print(f"\n(b) PS in cyclohexane, theta = {theta - KELVIN_OFFSET:.1f} degC: cloud-point curves")
curves = {}
for M in (3e5, 1e6, 1e7):
    n = M * v_bar / v1
    pc, cc = critical_point(n)
    tc = model.B / (cc - model.A)
    temps = [tc - dt for dt in (0.05, 0.2, 0.5, 1, 2, 3, 5, 7, 10, 14, 18, 22)]
    pts = []
    for T in temps:
        if T < 6.5 + KELVIN_OFFSET:  # cyclohexane freezes
            break
        lo, hi = binodal(n, model.chi(T))
        pts.append((T, lo, hi))
    curves[M] = (pc, tc, pts)
    print(
        f"  M = {M / 1e3:>6.0f} kg/mol  N = {n:>6.0f}  phi_c = {pc:.4f}  T_c = {tc - KELVIN_OFFSET:5.1f} degC  "
        f"phi'' = {pts[-1][2]:.3f} at {pts[-1][0] - KELVIN_OFFSET:.1f} degC"
    )

with viz.style("paper"):
    fig, axes = viz.figure(width="double", aspect=0.42, ncols=2)
    viz.phase_diagram_chart(axes[0], N=N, chi_max=0.75)
    axes[0].axhline(0.5, color="grey", lw=0.6, ls=":")
    axes[0].text(0.3, 0.505, r"$\chi = 1/2$ ($\theta$)", color="grey", va="top")
    axes[0].set(xlim=(0, 0.5), title=f"N = {N}: binodal and spinodal")

    ax = axes[1]
    for (M, (pc, tc, pts)), color in zip(curves.items(), viz.CYCLE):
        ts = [tc] + [p[0] for p in pts]
        xs = [pc] + [p[2] for p in pts]
        xl = [pc] + [p[1] for p in pts]
        ax.plot(xl[::-1] + xs, [t - KELVIN_OFFSET for t in ts[::-1] + ts], color=color, label=f"{M / 1e3:.0f} kg/mol")
        ax.plot(pc, tc - KELVIN_OFFSET, "o", color=color, ms=3)
    ax.axhline(theta - KELVIN_OFFSET, color="grey", lw=0.6, ls=":")
    ax.text(0.04, theta - KELVIN_OFFSET - 0.4, r"$\theta$ = 34.4 $^\circ$C", color="grey", va="top")
    ax.set(
        xlabel=r"polymer volume fraction $\phi$",
        ylabel=r"T [$^\circ$C]",
        xlim=(0, 0.1),
        title="PS / cyclohexane, cloud-point curves",
    )
    ax.legend(loc="upper right")
    viz.label_panels(axes)
    fig.savefig("fh_phase_diagram.png", dpi=150)
print("Saved fh_phase_diagram.png")
print("\nBoth diagrams are lopsided: the critical point and the whole two-phase region crowd towards the")
print("pure-solvent side, and the dilute branch is almost the T axis itself. Cloud-point measurements")
print("on dilute solutions therefore probe phi' ~ 0 and give T_c(M) directly (Example 10).")
