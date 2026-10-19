"""Publication figure 4: entropic elasticity from one molecule to a rubber band.

(a) Force against relative extension x/L for lambda-phage DNA (48.5 kbp, L = 16.5 um, l_p = 50 nm, so
b = 2 l_p = 100 nm): Gaussian spring, freely jointed chain (Langevin) and worm-like chain (Marko-Siggia).
All three agree at small force (f < k T / l_p = 0.08 pN); at high force the FJC approaches full extension as
1/f and the WLC as 1/sqrt(f), which is what optical-tweezer data follow. The markers are *illustrative*
data generated from the WLC with 2 % scatter (the real molecule overstretches near 65 pN).
(b) Uniaxial engineering stress of a rubber against stretch ratio: affine and phantom (f = 4) networks with
the same strand density (Mx = 6.2 kg/mol, G_affine = 0.37 MPa), an illustrative Mooney-Rivlin fit and the
three-chain model with finite extensibility (N = 30 Kuhn segments per strand, lambda_max = sqrt(N)).

Demonstrates: a semi-log force axis with a reference line, markers plus model curves, a vertical
asymptote annotation, a compression-tension stress plot through the origin, and export to PDF/SVG/PNG.
Saves fig_force_extension.*

# requires: matplotlib, numpy
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402

from polyphys import viz  # noqa: E402
from polyphys.constants import K_B  # noqa: E402
from polyphys.ideal_chain import DNA_PERSISTENCE_LENGTH, dna_contour_length  # noqa: E402
from polyphys.rubber import (  # noqa: E402
    affine_modulus,
    finite_extensibility_stress,
    maximum_stretch,
    mooney_rivlin_stress,
    phantom_modulus,
    strand_density_from_mx,
    uniaxial_stress,
)
from polyphys.single_chain import force_extension_curve, wlc_extension  # noqa: E402

T = 298.15
L_DNA = dna_contour_length(48502)  # nm
LP = DNA_PERSISTENCE_LENGTH
B = 2 * LP
N_DNA = L_DNA / B

DENSITY, MX = 0.92, 6200.0  # g/cm^3, g/mol (natural-rubber-like network)
nu = strand_density_from_mx(DENSITY, MX)
G_AFF = affine_modulus(nu, T)
G_PH = phantom_modulus(nu, T, 4)
C1, C2 = 0.10e6, 0.05e6  # Pa, illustrative Mooney-Rivlin constants (2 C1 + 2 C2 between phantom and affine)
N_STRAND = 30

with viz.style("paper"):
    fig, (ax1, ax2) = viz.figure("double", aspect=0.40, ncols=2)

    # (a) single-molecule force-extension
    styles = {
        "gaussian": ("Gaussian spring", viz.COLORS["green"], "-."),
        "fjc": ("freely jointed (Langevin)", viz.COLORS["blue"], "--"),
        "wlc": ("worm-like (Marko-Siggia)", viz.COLORS["vermillion"], "-"),
    }
    for model, (label, color, ls) in styles.items():
        args = (L_DNA, LP) if model == "wlc" else (N_DNA, B)
        xs, fs = zip(*force_extension_curve(model, *args, T, n_points=400))
        ax1.semilogy(xs, fs, ls, color=color, label=label)
    rng = np.random.default_rng(7)
    f_data = np.logspace(np.log10(0.03), np.log10(40), 18)  # pN
    x_data = np.array([wlc_extension(f * 1e-12, L_DNA, LP, T) for f in f_data]) / L_DNA
    x_data = np.minimum(x_data * (1 + 0.02 * rng.standard_normal(x_data.size)), 0.995)
    ax1.semilogy(x_data, f_data, "o", ms=3.5, mfc="white", color="k", label="illustrative data", zorder=5)
    kt_lp = K_B * T / (LP * 1e-9) * 1e12
    ax1.axhline(kt_lp, ls=":", color="0.5", lw=0.7)
    ax1.text(0.02, kt_lp * 1.15, rf"$k_BT / l_p$ = {kt_lp:.3f} pN", fontsize="x-small", color="0.3")
    ax1.set(xlabel=r"relative extension $x / L$", ylabel="force [pN]", xlim=(0, 1), ylim=(5e-3, 80))
    ax1.legend(loc="upper left")
    ax1.set_title(rf"$\lambda$-DNA: $L$ = {L_DNA / 1e3:.1f} µm, $l_p$ = {LP:.0f} nm", fontsize="small")

    # (b) rubber elasticity
    lam = np.linspace(0.45, 6.0, 300)
    mpa = 1e-6
    ax2.plot(
        lam, [uniaxial_stress(x, G_AFF) * mpa for x in lam], color=viz.COLORS["black"], label="affine, $G = \\nu k_BT$"
    )
    ax2.plot(
        lam,
        [uniaxial_stress(x, G_PH) * mpa for x in lam],
        "--",
        color=viz.COLORS["blue"],
        label="phantom, $G = \\nu k_BT/2$",
    )
    ax2.plot(
        lam,
        [mooney_rivlin_stress(x, C1, C2) * mpa for x in lam],
        "-.",
        color=viz.COLORS["green"],
        label=rf"Mooney-Rivlin, $2C_1$ = {2 * C1 / 1e6:.2f}, $2C_2$ = {2 * C2 / 1e6:.2f} MPa",
    )
    lam_max = maximum_stretch(N_STRAND)
    lam_fe = lam[lam < 0.985 * lam_max]
    ax2.plot(
        lam_fe,
        [finite_extensibility_stress(x, G_AFF, N_STRAND) * mpa for x in lam_fe],
        color=viz.COLORS["vermillion"],
        label=rf"finite extensibility, $N$ = {N_STRAND}",
    )
    ax2.axvline(lam_max, ls=":", color=viz.COLORS["vermillion"], lw=0.8)
    ax2.text(
        lam_max + 0.08, 3.2, r"$\lambda_{max} = \sqrt{N}$", rotation=90, ha="left", fontsize="x-small", color="0.3"
    )
    ax2.axhline(0, color="0.6", lw=0.5)
    ax2.axvline(1, color="0.6", lw=0.5)
    ax2.text(0.96, 0.25, "compression", ha="right", fontsize="x-small", color="0.3")
    ax2.set(
        xlabel=r"stretch ratio $\lambda = L / L_0$", ylabel="engineering stress [MPa]", xlim=(0.4, 6.0), ylim=(-2.2, 6)
    )
    ax2.legend(loc="upper left")
    ax2.set_title(rf"rubber, $M_x$ = {MX / 1e3:.1f} kg/mol, $G$ = {G_AFF / 1e6:.2f} MPa", fontsize="small")

    viz.label_panels([ax1, ax2], x=-0.12, y=1.02)
    files = viz.savefig(fig, "fig_force_extension", ("pdf", "png", "svg"))

print(f"lambda-DNA: L = {L_DNA / 1e3:.2f} um, N = L / b = {N_DNA:.0f} Kuhn segments, kT/l_p = {kt_lp:.3f} pN")
print(f"{'force [pN]':>10} {'x/L WLC':>9}")
for f in (0.1, 1.0, 10.0):
    print(f"{f:10.1f} {wlc_extension(f * 1e-12, L_DNA, LP, T) / L_DNA:9.3f}")
print(f"rubber: nu = {nu:.3g} strands/m^3, G_affine = {G_AFF / 1e6:.3f} MPa, G_phantom = {G_PH / 1e6:.3f} MPa")
print(f"finite extensibility: lambda_max = sqrt({N_STRAND}) = {lam_max:.2f}; the upturn mimics strain stiffening.")
print("Saved", ", ".join(str(f) for f in files))
