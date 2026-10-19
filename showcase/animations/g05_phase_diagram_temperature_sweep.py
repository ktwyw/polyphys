"""Animation 5: cooling a polystyrene/cyclohexane solution through its binodal.

A 2 % solution of polystyrene (M = 1000 kg/mol, N = 8762 lattice sites) is cooled from above its UCST. Left: the
Flory-Huggins phase diagram (chi = 0.2035 + 91.2/T, polyphys.polymers.CHI_PARAMETERS) with the state point and,
below the binodal, the tie line between the coexisting phases. Right: the free energy of mixing f(phi) with the
tangent at phi_0 (one phase) or the common tangent (two phases) subtracted, so the double-tangent construction
becomes a horizontal line touching the curve twice (Week 4; polyphys.solutions.binodal). Prints the lever-rule
phase amounts and checks the common tangent. Saves phase_diagram_temperature_sweep.gif.

# requires: numpy, matplotlib, pillow
"""

import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402

from polyphys import solutions, viz  # noqa: E402
from polyphys.polymers import CHI_PARAMETERS  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
model = CHI_PARAMETERS[("PS", "cyclohexane")]
M = 1.0e6
N = M / (1.05 * 108.7)  # lattice sites per chain: M v_bar / V_solvent
phi0 = 0.02
phi_c, chi_c = solutions.critical_point(N)
T_c = model.B / (chi_c - model.A)
n_frames = 30 if QUICK else 80
temps = np.linspace(T_c + 4.0, T_c - 10.0, n_frames)


def f_mix(phi, chi):
    return phi / N * np.log(phi) + (1 - phi) * np.log(1 - phi) + chi * phi * (1 - phi)


def df_mix(phi, chi):
    return (np.log(phi) + 1) / N - np.log(1 - phi) - 1 + chi * (1 - 2 * phi)


# Phase diagram (binodal and spinodal) in the temperature-composition plane.
chis = chi_c + np.geomspace(1e-6, model.chi(temps[-1] - 3) - chi_c, 60 if QUICK else 150)
pd = [(model.B / (c - model.A), solutions.binodal(N, c), solutions.spinodal_compositions(N, c)) for c in chis]
pd = [(T_c, (phi_c, phi_c), (phi_c, phi_c))] + pd  # close the curves at the critical point
T_pd = np.array([p[0] for p in pd]) - 273.15
bl, bh = np.array([p[1][0] for p in pd]), np.array([p[1][1] for p in pd])
sl, sh = np.array([p[2][0] for p in pd]), np.array([p[2][1] for p in pd])

PHI_MAX = 0.08
phis = np.linspace(1e-5, PHI_MAX, 800)
frames = []
print(
    f"PS/cyclohexane, M = {M / 1e3:g} kg/mol (N = {N:.0f}), phi_0 = {phi0}; critical point phi_c = {phi_c:.4f}, T_c = {T_c - 273.15:.2f} degC"
)
print(
    f"{'T [degC]':>9} {'chi':>7} {'state':<34} {'phi_dilute':>11} {'phi_conc':>9} {'conc. fraction':>15} {'tangent err':>12}"
)
for k, T in enumerate(temps):
    chi = model.chi(T)
    b = solutions.binodal(N, chi)
    s = solutions.spinodal_compositions(N, chi)
    if b is not None and b[0] < phi0 < b[1]:
        lo, hi = b
        slope = (f_mix(hi, chi) - f_mix(lo, chi)) / (hi - lo)
        err = max(abs(df_mix(lo, chi) - slope), abs(df_mix(hi, chi) - slope))
        line = f_mix(lo, chi) + slope * (phis - lo)
        frac_conc = (phi0 - lo) / (hi - lo)  # lever rule (volume fraction of the concentrated phase)
        state = "unstable: spinodal decomposition" if s[0] < phi0 < s[1] else "metastable: nucleation and growth"
    else:
        lo = hi = None
        err, frac_conc = 0.0, None
        line = f_mix(phi0, chi) + df_mix(phi0, chi) * (phis - phi0)
        state = "one homogeneous phase"
    frames.append((T, chi, state, lo, hi, frac_conc, f_mix(phis, chi) - line, s))
    if k % max(1, n_frames // 10) == 0 or k == n_frames - 1:
        conc = f"{frac_conc:>15.3f}" if frac_conc is not None else f"{'-':>15}"
        lo_s = f"{lo:>11.2e}" if lo is not None else f"{'-':>11}"
        hi_s = f"{hi:>9.3f}" if hi is not None else f"{'-':>9}"
        print(f"{T - 273.15:>9.2f} {chi:>7.4f} {state:<34} {lo_s} {hi_s} {conc} {err:>12.1e}")
T_cloud = max(fr[0] for fr in frames if fr[3] is not None)
print(
    f"Cloud point of the 2 % solution reached between {T_cloud - 273.15:.2f} and {T_cloud - 273.15 + (temps[0] - temps[1]):.2f} degC."
)
print("Below the binodal the solution splits into an almost pure solvent phase and a concentrated phase;")
print("the lever rule fixes their amounts, and the common tangent (horizontal here) shows why.")

with viz.style("slides"):
    fig, (ax, axf) = plt.subplots(1, 2, figsize=(6, 4.5))
    fig.subplots_adjust(left=0.12, right=0.97, bottom=0.14, top=0.83, wspace=0.42)
    ax.fill_betweenx(T_pd, bl, bh, color=viz.COLORS["sky"], alpha=0.18, lw=0)
    ax.plot(np.r_[bl[::-1], bh], np.r_[T_pd[::-1], T_pd], color=viz.COLORS["blue"], lw=2, label="binodal")
    ax.plot(
        np.r_[sl[::-1], sh], np.r_[T_pd[::-1], T_pd], "--", color=viz.COLORS["vermillion"], lw=1.5, label="spinodal"
    )
    ax.plot(phi_c, T_c - 273.15, "ko", ms=4)
    (tie,) = ax.plot([], [], "-", color="k", lw=1)
    (ends,) = ax.plot([], [], "o", color=viz.COLORS["green"], ms=6, mec="k")
    (point,) = ax.plot([], [], "o", color="k", ms=8, mfc=viz.COLORS["yellow"])
    ax.axvline(phi0, color="0.6", lw=0.6, ls=":")
    ax.set(xlim=(0, PHI_MAX), ylim=(temps[-1] - 273.15 - 1, temps[0] - 273.15 + 1))
    ax.set_xlabel(r"$\phi$ (polymer)", fontsize=11)
    ax.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    ax.set_ylabel(r"$T$ [$^\circ$C]", fontsize=11)
    ax.tick_params(labelsize=9)
    ax.legend(loc="upper right", fontsize=8)
    scale = 1e5
    (curve,) = axf.plot([], [], color=viz.COLORS["blue"], lw=2)
    axf.axhline(0, color="k", lw=1)
    (touch,) = axf.plot([], [], "o", color=viz.COLORS["green"], ms=6, mec="k")
    (p0,) = axf.plot([], [], "o", color="k", ms=7, mfc=viz.COLORS["yellow"])
    axf.set(xlim=(0, PHI_MAX))
    axf.set_xlabel(r"$\phi$ (polymer)", fontsize=11)
    axf.set_xticks([0, 0.02, 0.04, 0.06, 0.08])
    axf.set_ylabel(r"$10^5\,[f - $tangent$]$ / kT (zoomed)", fontsize=10)
    axf.tick_params(labelsize=9)
    status = fig.text(0.5, 0.9, "", ha="center", fontsize=11)
    fig.suptitle(f"Cooling a 2 % PS/cyclohexane solution (M = {M / 1e3:g} kg/mol)", fontsize=12)

    def draw(i):
        T, chi, state, lo, hi, frac, g, s = frames[i]
        Tc = T - 273.15
        point.set_data([phi0], [Tc])
        if lo is not None:
            tie.set_data([lo, hi], [Tc, Tc])
            ends.set_data([lo, hi], [Tc, Tc])
            touch.set_data([lo, hi], [0, 0])
            status.set_text(f"T = {Tc:5.1f} °C  -  {state.split(':')[0]}, {100 * frac:.0f} % concentrated phase")
        else:
            tie.set_data([], [])
            ends.set_data([], [])
            touch.set_data([], [])
            status.set_text(f"T = {Tc:5.1f} °C  -  one homogeneous phase")
        status.set_color(viz.COLORS["vermillion"] if lo is not None else "k")
        curve.set_data(phis, g * scale)
        # rescale the axis to the depth of the current double well (or the curvature near phi_0)
        h = g[(phis > lo) & (phis < hi)].max() if lo is not None else g[phis < 2 * phi0].max() / 3
        axf.set_ylim(-0.5 * h * scale, 3.0 * h * scale)
        p0.set_data([phi0], [np.interp(phi0, phis, g) * scale])
        return point, tie, ends, touch, curve, p0, status

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save("phase_diagram_temperature_sweep.gif", writer=PillowWriter(fps=10), dpi=80)
    fig.savefig("phase_diagram_temperature_sweep_final.png", dpi=150)
size_mb = os.path.getsize("phase_diagram_temperature_sweep.gif") / 1e6
print(
    f"Saved phase_diagram_temperature_sweep.gif ({len(frames)} frames, {size_mb:.1f} MB) and phase_diagram_temperature_sweep_final.png"
)
