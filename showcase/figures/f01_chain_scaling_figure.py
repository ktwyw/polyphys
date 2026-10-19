"""Publication figure 1: how big is a polymer coil? Scaling of chain size with solvent quality.

(a) Size R / b against the number of Kuhn monomers N for an athermal, a good, a theta and two poor
solvents, computed with the thermal-blob crossover of polyphys.real_chain.chain_size: chains shorter
than one thermal blob (g_T = b^6 / v^2) are ideal, longer ones swell (R ~ N^0.6) or collapse (R ~ N^1/3).
(b) Radius of gyration of polystyrene against molar mass in a theta solvent (cyclohexane, 34.5 degC)
and in a good solvent (toluene, chi = 0.44), from the polymer database.

Demonstrates: log-log scaling plots with slope guides drawn as small triangles, markers at model
crossovers, direct labelling of curves instead of a legend, a secondary (top) axis in other units,
and export to vector PDF/SVG plus 300-dpi PNG. Saves fig_chain_scaling.*

# requires: matplotlib, numpy
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from polyphys import get_polymer, viz  # noqa: E402
from polyphys.polymers import CHI_PARAMETERS  # noqa: E402
from polyphys.real_chain import chain_size, polymer_chain_size, thermal_blob_monomers  # noqa: E402


def slope_triangle(ax, x0, y0, slope, width=0.5, label=None, below=True):
    """Draw a slope guide of the given log-log slope starting at (x0, y0), ``width`` decades wide."""
    x1 = x0 * 10**width
    y1 = y0 * 10 ** (slope * width)
    corner = (x1, y0) if below else (x0, y1)
    ax.plot([x0, x1, corner[0], x0], [y0, y1, corner[1], y0], color="0.35", lw=0.6)
    text = label or f"{slope:g}"
    if below:
        ax.text((x0 * x1) ** 0.5, y0 / 1.2, text, ha="center", va="top", fontsize="x-small", color="0.25")
    else:
        ax.text(x0 / 1.08, (y0 * y1) ** 0.5, text, ha="right", va="center", fontsize="x-small", color="0.25")


b = 1.0  # Kuhn length: panel (a) is in units of b
Ns = np.logspace(0, 6, 300)
cases = [  # (chi, label, colour)
    (0.0, r"athermal, $\chi = 0$", viz.COLORS["vermillion"]),
    (0.4, r"good, $\chi = 0.4$", viz.COLORS["orange"]),
    (0.5, r"theta, $\chi = 1/2$", viz.COLORS["black"]),
    (0.55, r"poor, $\chi = 0.55$", viz.COLORS["sky"]),
    (0.7, r"poor, $\chi = 0.7$", viz.COLORS["blue"]),
]

with viz.style("paper"):
    fig, (ax1, ax2) = viz.figure("double", aspect=0.40, ncols=2)

    # (a) R/b vs N with thermal-blob crossovers
    for chi, label, color in cases:
        sizes = [chain_size(n, b, chi).size for n in Ns]
        ax1.loglog(Ns, sizes, color=color)
        ax1.text(Ns[-1] * 1.25, sizes[-1], label, va="center", fontsize="x-small", color=color)
        if chi != 0.5:
            g_t = thermal_blob_monomers(b, (1 - 2 * chi) * b**3)
            if 1 < g_t < Ns[-1]:
                ax1.plot(g_t, chain_size(g_t, b, chi).size, "o", ms=3.5, mfc="white", color=color, zorder=5)
    ax1.text(
        1.5e2,
        1.3,
        "open circles: one thermal blob,\n" r"$N = g_T = b^6/v^2$",
        fontsize="x-small",
        color="0.3",
        va="bottom",
    )
    slope_triangle(ax1, 3e2, 1.5e2, 0.588, width=1.0, label="0.588", below=False)
    slope_triangle(ax1, 1e4, 30, 0.5, width=1.0, label="1/2")
    slope_triangle(ax1, 1e4, 7.0, 1 / 3, width=1.0, label="1/3")
    ax1.set(xlabel="number of Kuhn monomers $N$", ylabel="chain size $R / b$", xlim=(1, 1e6), ylim=(1, 5e3))

    # (b) PS: R_g vs M in theta and good solvent
    ps = get_polymer("PS")
    chi_good = CHI_PARAMETERS[("PS", "toluene")].chi(298.15)
    Ms = np.logspace(3.5, 7, 120)
    rg_theta = [ps.radius_of_gyration(m) for m in Ms]
    rg_good = [polymer_chain_size(ps, m, chi_good).radius_of_gyration for m in Ms]
    ax2.loglog(Ms, rg_theta, color=viz.COLORS["black"], label=r"cyclohexane, 34.5 °C ($\Theta$)")
    ax2.loglog(Ms, rg_good, color=viz.COLORS["vermillion"], label=rf"toluene, 25 °C ($\chi$ = {chi_good:.2f})")
    # crossover of the good-solvent curve: one thermal blob per chain
    g_t = thermal_blob_monomers(ps.kuhn_length, (1 - 2 * chi_good) * ps.kuhn_length**3)
    m_t = g_t * ps.kuhn_mass
    ax2.plot([m_t, m_t], [1, 30], ls=":", color="0.5", lw=0.7)
    ax2.text(m_t * 1.15, 1.3, rf"$M_T = g_T M_K \approx$ {m_t / 1e3:.0f} kg/mol", fontsize="x-small", color="0.3")
    slope_triangle(ax2, 1e6, 8.0, 0.5, width=0.7, label="1/2")
    slope_triangle(ax2, 1.5e5, 30, 0.588, width=0.7, label="0.588", below=False)
    ax2.set(
        xlabel="molar mass $M$ [g/mol]", ylabel="radius of gyration $R_g$ [nm]", xlim=(Ms[0], Ms[-1]), ylim=(1, 300)
    )
    ax2.legend(loc="upper left")
    top = ax2.secondary_xaxis("top", functions=(lambda m: m / ps.kuhn_mass, lambda n: n * ps.kuhn_mass))
    top.set_xlabel(r"Kuhn monomers $N = M / M_K$ ($M_K$ = 720 g/mol)", fontsize="small")

    viz.label_panels([ax1, ax2], x=-0.13, y=1.02)
    files = viz.savefig(fig, "fig_chain_scaling", ("pdf", "png", "svg"))

print(f"PS: theta-solvent R_g / M^0.5 = {ps.radius_of_gyration(1e6) / 1e3:.4f} nm (mol/g)^0.5 (R&C: 0.0275)")
print(f"PS in toluene: g_T = {g_t:.0f} Kuhn monomers, crossover molar mass {m_t:.3g} g/mol")
print("Saved", ", ".join(str(f) for f in files))
