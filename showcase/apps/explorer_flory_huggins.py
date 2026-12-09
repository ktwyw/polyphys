"""Desktop explorer: drag chi and N and watch a polymer blend demix (Flory-Huggins theory).

Run:  python showcase/apps/explorer_flory_huggins.py   (opens a window; needs a desktop, not a server)
Only matplotlib is required - no web framework.

Left: free energy of mixing of a symmetric blend (N_A = N_B = N) with the common tangent and the two
coexisting compositions. Right: the phase diagram (binodal and spinodal in the chi-phi plane) for the current
N, with a star at your (phi, chi). Raise chi above chi_c = 2/N and the single well splits into two.

# requires: matplotlib, numpy
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from polyphys import viz
from polyphys.blends import decomposition_mechanism
from polyphys.solutions import binodal_symmetric, critical_point, free_energy_of_mixing, spinodal_compositions

CHI_MAX = 0.15  # top of the phase-diagram axis (exceeds chi_c = 0.1 at the minimum N = 20)


def phase_boundary(N: float, n: int = 60):
    """(phi_binodal, phi_spinodal, chi) arrays tracing both curves of a symmetric blend up to CHI_MAX."""
    _, chi_c = critical_point(N, N)
    if chi_c >= CHI_MAX:
        return np.array([0.5]), np.array([0.5]), np.array([chi_c])
    chis = chi_c + (CHI_MAX - chi_c) * np.linspace(0, 1, n)[1:] ** 2
    b = np.array([binodal_symmetric(N, c) for c in chis])
    s = np.array([spinodal_compositions(N, c, N) for c in chis])
    phib = np.concatenate([b[::-1, 0], [0.5], b[:, 1]])
    phis = np.concatenate([s[::-1, 0], [0.5], s[:, 1]])
    return phib, phis, np.concatenate([chis[::-1], [chi_c], chis])


def build():
    """Create the figure and widgets; returns (fig, widgets dict, update function)."""
    with viz.style("slides"):
        fig = plt.figure(figsize=(12, 6.5))
        ax_f = fig.add_axes([0.07, 0.36, 0.40, 0.56])
        ax_p = fig.add_axes([0.56, 0.36, 0.26, 0.56])
    phis = np.linspace(1e-4, 1 - 1e-4, 500)
    (curve,) = ax_f.plot([], [], color=viz.COLORS["blue"], lw=2)
    (tangent,) = ax_f.plot([], [], ":", color=viz.COLORS["vermillion"], lw=1.5)
    (coexist,) = ax_f.plot([], [], "o", color=viz.COLORS["vermillion"], ms=8)
    (here_f,) = ax_f.plot([], [], "*", color=viz.COLORS["black"], ms=14, zorder=6)
    ax_f.set(xlabel=r"$\phi_A$", ylabel=r"$\Delta F_{mix}/(k_BT)$ per site", xlim=(0, 1))
    (bin_line,) = ax_p.plot([], [], color=viz.COLORS["blue"], label="binodal")
    (sp_line,) = ax_p.plot([], [], "--", color=viz.COLORS["vermillion"], label="spinodal")
    (here_p,) = ax_p.plot([], [], "*", color=viz.COLORS["black"], ms=16, zorder=6)
    ax_p.set(xlabel=r"$\phi_A$", ylabel=r"$\chi$", xlim=(0, 1), ylim=(0, CHI_MAX))
    ax_p.legend(loc="lower center", fontsize=10)
    readout = fig.text(0.84, 0.90, "", family="monospace", fontsize=10, va="top")
    s_n = Slider(fig.add_axes([0.12, 0.20, 0.55, 0.03]), "N", 20.0, 1000.0, valinit=100.0, valstep=10.0)
    s_chi = Slider(fig.add_axes([0.12, 0.14, 0.55, 0.03]), "chi", 0.0, CHI_MAX, valinit=0.03)
    s_phi = Slider(fig.add_axes([0.12, 0.08, 0.55, 0.03]), "phi_A", 0.01, 0.99, valinit=0.3)

    def update(_=None):
        n, chi, phi0 = s_n.val, s_chi.val, s_phi.val
        f = np.array([free_energy_of_mixing(p, n, chi, n) for p in phis])
        curve.set_data(phis, f)
        f0 = free_energy_of_mixing(phi0, n, chi, n)
        here_f.set_data([phi0], [f0])
        b = binodal_symmetric(n, chi)
        if b:
            fb = free_energy_of_mixing(b[0], n, chi, n)  # symmetric: the common tangent is horizontal
            tangent.set_data([0, 1], [fb, fb])
            coexist.set_data(list(b), [fb, fb])
        else:
            tangent.set_data([], [])
            coexist.set_data([], [])
        lo, hi = f.min(), max(f.max(), 0.0)
        pad = 0.08 * (hi - lo or 1e-3)
        ax_f.set_ylim(lo - pad, hi + pad)
        phib, phisp, chis = phase_boundary(n)
        bin_line.set_data(phib, chis)
        sp_line.set_data(phisp, chis)
        here_p.set_data([phi0], [chi])
        _, chi_c = critical_point(n, n)
        if b and b[0] < phi0 < b[1]:
            state = "two phases"
            detail = f"phi' = {b[0]:.3f}\nphi''= {b[1]:.3f}\n{decomposition_mechanism(phi0, n, n, chi).split(' (')[0]}"
        else:
            state = "miscible"
            detail = "one homogeneous\nphase"
        readout.set_text(
            f"chi_c  = {chi_c:.4f}\nchi N  = {chi * n:.2f}\nchi/chi_c = {chi / chi_c:.2f}\n\n{state}\n{detail}"
        )
        fig.canvas.draw_idle()

    for s in (s_n, s_chi, s_phi):
        s.on_changed(update)
    update()
    return fig, {"N": s_n, "chi": s_chi, "phi": s_phi}, update


if __name__ == "__main__":
    build()
    plt.show()
