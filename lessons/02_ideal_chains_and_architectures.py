# %% [markdown]
# # 02 · Ideal Chain Conformations, Kuhn Mapping, and Semiflexible Filaments
#
# **Track:** Part I — Chain Architecture, Statistics & Single-Molecule Elasticity · **Companion Reference:** Rubinstein and Colby (2003), Ch. 2; Flory (1969), Chs. 1–2; Hiemenz and Lodge (2007), Ch. 6
#
# **Prerequisites:** Chapters 00–01, linear algebra (Toeplitz matrices), multivariable Gaussian integrals · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Synthetic polyethylene with $l = 0.154\ \mathrm{nm}$ carbon-carbon bonds, atactic polystyrene with bulky phenyl side groups, double-stranded DNA with $50\ \mathrm{nm}$ helical bending persistence, and cytoskeletal F-actin filaments differ in local chemical stiffness by more than four orders of magnitude. Yet once a flexible or semiflexible macromolecule exceeds several persistence lengths in contour, without long-range excluded-volume interactions its global coil statistics collapse onto a single universal Gaussian random-walk law characterized by just two coarse-grained parameters: the Kuhn segment length $b$ and the number of Kuhn segments $N$.
#
# In this chapter we build that universality from the bottom up using `polyphys.ideal_chain` and `polyphys.simulation`. Starting from the exact bond-vector correlation matrix $\langle \mathbf{r}_i \cdot \mathbf{r}_j \rangle$, we derive Flory's characteristic ratio $C_{\infty}$ for freely jointed, freely rotating, and hindered-rotation backbones, construct the universal Kuhn mapping, verify 3D Gaussian radial statistics and Zimm-Stockmayer star/ring architectural contraction factors, and trace the continuous Kratky-Porod worm-like chain crossover from rigid rods where $L \ll l_p$ to Gaussian coils where $L \gg l_p$.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Evaluate $\langle \mathbf{R}^2 \rangle = \sum_{i,j} \langle \mathbf{r}_i \cdot \mathbf{r}_j \rangle$ for FJC, FRC, and hindered-rotation chains, construct the Kuhn equivalence enforcing $N b = R_{\max}$ and $N b^2 = \langle \mathbf{R}^2 \rangle$, derive the 3D Gaussian radial PDF and Zimm-Stockmayer $g$-factors, and analyze the Kratky-Porod / Benoit-Doty worm-like chain equations across $L / l_p$.
# - **Algorithmic:** Assemble exact Toeplitz bond-correlation matrices in NumPy, stabilize small-$L/l_p$ worm-like chain evaluations via asymptotic Taylor series, and sample 3D freely jointed ensembles with `polyphys.simulation.freely_jointed_chain`.
# - **Verification:** Cross-check explicit Toeplitz double sums against closed-form finite-$n$ FRC identities, verify radial PDF normalization and moments by numerical quadrature, and benchmark 3D random-walk Monte Carlo histograms against analytical Maxwell-Gaussian densities.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# An **ideal chain** neglects interactions between monomers separated by many bonds along the chemical contour — a condition realized experimentally in dilute solution at the Flory theta temperature where $v = 0$ and in monodisperse homopolymer melts where excluded-volume interactions are screened.
#
# **Step 1 — Bond-vector correlation matrix and local chain models.** Represent a linear backbone of $n$ bonds of fixed length $\lVert \mathbf{r}_i \rVert = l$ by its end-to-end vector $\mathbf{R} = \sum_{i=1}^n \mathbf{r}_i$. Expanding the mean-square end-to-end distance yields an $n \times n$ bond-orientation correlation sum:
#
# $$\langle \mathbf{R}^2 \rangle = \sum_{i=1}^n \sum_{j=1}^n \langle \mathbf{r}_i \cdot \mathbf{r}_j \rangle = l^2 \sum_{i=1}^n \sum_{j=1}^n C_{ij}, \qquad C_{ij} = \langle \cos\theta_{ij} \rangle, \qquad C_n = \frac{\langle \mathbf{R}^2 \rangle}{n l^2}. \tag{2.1}$$
#
# 1. *Freely jointed chain (FJC):* Bond directions are mutually independent, so $C_{ij} = \delta_{ij}$, $\langle \mathbf{R}^2 \rangle = n l^2$, and $C_n = C_{\infty} = 1$.
# 2. *Freely rotating chain (FRC):* Successive bond vectors maintain a fixed supplement angle $\theta$ (where $\theta = 180^{\circ} - 112^{\circ} = 68^{\circ}$ for a tetrahedral $\mathrm{C\text{--}C}$ backbone) while torsion azimuths $\phi_k \in [0, 2\pi)$ rotate uniformly. Projecting $\mathbf{r}_{j}$ recursively onto $\mathbf{r}_{j-1}$ annihilates orthogonal components and yields the symmetric Toeplitz matrix $C_{ij} = c^{\lvert i - j \rvert}$ with $c = \cos\theta$. Summing the $n$ main-diagonal ones and $2(n - k)$ entries on each $k$-th off-diagonal gives
#
# $$C_n = 1 + \frac{2}{n} \sum_{k=1}^{n-1} (n - k) c^k = \frac{1 + c}{1 - c} - \frac{2 c (1 - c^n)}{n (1 - c)^2}, \qquad C_{\infty} = \lim_{n \to \infty} C_n = \frac{1 + \cos\theta}{1 - \cos\theta}. \tag{2.2}$$
#
# 3. *Hindered rotation under an independent symmetric torsion potential $U(\phi) = U(-\phi)$:* Because $\langle \sin\phi \rangle = 0$ while steric barriers favor trans conformations so that $\langle \cos\phi \rangle > 0$, torsional persistence multiplies the FRC stiffness:
#
# $$C_{\infty} = \left(\frac{1 + \cos\theta}{1 - \cos\theta}\right)\left(\frac{1 + \langle \cos\phi \rangle}{1 - \langle \cos\phi \rangle}\right). \tag{2.3}$$
#
# **Step 2 — Universal Kuhn mapping.** Any long ideal chain with $n \gg 1$ can be mapped onto an equivalent FJC of $N$ Kuhn segments of length $b$ by enforcing two simultaneous geometric invariants — the fully extended all-trans contour length $R_{\max} = n l \cos(\theta / 2)$ and the unperturbed mean-square size $\langle \mathbf{R}^2 \rangle = C_{\infty} n l^2$:
#
# $$N b = R_{\max}, \qquad N b^2 = C_{\infty} n l^2 \quad \Longrightarrow \quad b = \frac{C_{\infty} n l^2}{R_{\max}} = \frac{C_{\infty} l}{\cos(\theta / 2)}, \qquad N = \frac{R_{\max}}{b} = \frac{M}{M_K}. \tag{2.4}$$
#
# **Step 3 — 3D Gaussian end-to-end statistics and architectural $g$-factors.** For $N \gg 1$, the central limit theorem governs each Cartesian component of $\mathbf{R} = (R_x, R_y, R_z)$ with zero mean and variance $\langle R_x^2 \rangle = N b^2 / 3$. Integrating $P(\mathbf{R})$ over spherical shells of area $4\pi R^2$ yields the radial distance density $P_{\mathrm{rad}}(R)$:
#
# $$P(\mathbf{R}) = \left(\frac{3}{2\pi N b^2}\right)^{3/2} \exp\left(-\frac{3 R^2}{2 N b^2}\right), \qquad P_{\mathrm{rad}}(R) = 4\pi R^2 P(\mathbf{R}), \tag{2.5}$$
#
# whose mode $R^{\ast} = b\sqrt{2N/3}$, mean $\langle R \rangle = b\sqrt{8N/(3\pi)}$, and root-mean-square $R_0 = b\sqrt{N}$ satisfy $R^{\ast} < \langle R \rangle < R_0$.
#
# Static scattering measures the mean-square radius of gyration $\langle R_g^2 \rangle = \frac{1}{2 N^2}\sum_{i,j} \langle (\mathbf{R}_i - \mathbf{R}_j)^2 \rangle$. For a linear ideal chain of $N$ Kuhn segments, $\langle R_g^2 \rangle_{\mathrm{lin}} = N b^2 / 6$. At identical total molar mass of $N$ total segments, cyclizing into a ring or joining $f$ arms of length $N_{\mathrm{arm}} = N / f$ at a central core shrinks the coil by the Zimm-Stockmayer factor $g = \langle R_g^2 \rangle / \langle R_g^2 \rangle_{\mathrm{lin}}$:
#
# $$\langle R_g^2 \rangle_{\mathrm{lin}} = \frac{N b^2}{6}, \qquad \langle R_g^2 \rangle_{\mathrm{ring}} = \frac{N b^2}{12} \ \left(g = \frac{1}{2}\right), \qquad \langle R_g^2 \rangle_{\mathrm{star}} = \frac{N b^2}{6}\frac{3f - 2}{f^2} \ \left(g = \frac{3f - 2}{f^2}\right). \tag{2.6}$$
#
# **Step 4 — Kratky-Porod worm-like chain (WLC) and Benoit-Doty $R_g^2$.** Semiflexible filaments bend continuously with bending rigidity $\kappa$ and persistence length $l_p = \kappa / (k_B T)$, so unit tangent vectors $\mathbf{u}(s) = \partial \mathbf{r} / \partial s$ decay exponentially along the arc length $s \in [0, L]$ as $\langle \mathbf{u}(s) \cdot \mathbf{u}(s') \rangle = \exp(-\lvert s - s' \rvert / l_p)$. Double contour integration yields the Kratky-Porod end-to-end formula and Benoit-Doty radius of gyration in terms of $x = L / l_p$:
#
# $$\langle \mathbf{R}^2 \rangle = 2 l_p L - 2 l_p^2 \left(1 - e^{-L / l_p}\right), \qquad \langle R_g^2 \rangle = l_p^2 \left[\frac{x}{3} - 1 + \frac{2}{x} - \frac{2(1 - e^{-x})}{x^2}\right]. \tag{2.7}$$
#
# For $x \ll 1$, $\langle \mathbf{R}^2 \rangle \to L^2$ and $\langle R_g^2 \rangle \to L^2 / 12$ (rigid rod); for $x \gg 1$, $\langle \mathbf{R}^2 \rangle \to 2 l_p L = N b^2$ and $\langle R_g^2 \rangle \to l_p L / 3$, identifying the WLC Kuhn length as $b = 2 l_p$.
#
# | Symbol | Physical Meaning | Unit |
# |---|---|---|
# | $n, l, \theta$ | Number of chemical backbone bonds, bond length, bond-angle supplement | dimensionless, $\mathrm{nm}$, $\mathrm{deg}$ |
# | $\phi, C_n, C_{\infty}$ | Torsion angle, finite-$n$ and asymptotic Flory characteristic ratios | $\mathrm{deg}$, dimensionless |
# | $N, b, M_K$ | Number of Kuhn segments, Kuhn length, and Kuhn monomer molar mass | dimensionless, $\mathrm{nm}$, $\mathrm{g\ mol^{-1}}$ |
# | $R_{\max}, R_0, R_g$ | All-trans contour length, ideal RMS end-to-end distance, radius of gyration | $\mathrm{nm}$ |
# | $P(\mathbf{R}), P_{\mathrm{rad}}(R)$ | 3D Gaussian vector density and radial shell density $4\pi R^2 P(\mathbf{R})$ | $\mathrm{nm^{-3}}$, $\mathrm{nm^{-1}}$ |
# | $f, g$ | Star arm functionality and Zimm-Stockmayer contraction ratio $\langle R_g^2 \rangle / \langle R_g^2 \rangle_{\mathrm{lin}}$ | dimensionless |
# | $L, l_p, \kappa$ | WLC contour length, persistence length $\kappa / (k_B T)$, bending modulus | $\mathrm{nm}$, $\mathrm{nm}$, $\mathrm{J\ nm}$ |
#
# ## 3. Inside the Algorithm
#
# Two matrix and floating-point techniques anchor our implementation:
# 1. **Explicit Toeplitz correlation summation:** Given $c = \cos\theta$, forming the index-difference matrix `k_mat = np.abs(idx[:, None] - idx[None, :])` constructs $C_{ij} = c^{\lvert i - j \rvert}$ directly without loops, allowing line-by-line verification of Eq. (2.2) across any finite chain length $n$.
# 2. **Small-$x$ Taylor stabilization of Kratky-Porod and Benoit-Doty formulas:** In Eq. (2.7), as $x = L / l_p \to 0$, the leading terms $x/3 - 1 + 2/x$ and $-2(1 - e^{-x})/x^2 = -2/x + 1 - x/3 + x^2/12 - x^3/60 + \dots$ cancel through order $x^1$. Evaluating `1.0 - math.exp(-x)` directly in IEEE-754 double precision loses all significant digits below $x \approx 10^{-5}$. Using `math.expm1(-x)` for moderate $x$ and switching to the exact fifth-order Maclaurin series below $x = 0.05$ (as in `polyphys.ideal_chain`) guarantees smooth accuracy down to $x = 0$.
#
# > **Numerical Watch-Outs:**
# > - **Bond angle versus supplement angle:** Polymer physics defines $\theta$ in $C_{\infty} = (1 + \cos\theta)/(1 - \cos\theta)$ as the *supplement* angle between successive bond vectors — where $\theta \approx 68^{\circ}$ for $\mathrm{sp^3}$ carbon gives $\cos\theta > 0$ — whereas quantum chemistry tables report the internal valence angle $\alpha = 180^{\circ} - \theta \approx 112^{\circ}$ where $\cos\alpha < 0$. Substituting $112^{\circ}$ directly inverts $C_{\infty}$ to $1 / 2.20 \approx 0.455$.
# > - **3D vector PDF versus 1D radial shell PDF:** $P(\mathbf{R})$ peaks at $\mathbf{R} = \mathbf{0}$, whereas the probability of observing scalar separation $R = \lVert \mathbf{R} \rVert$ vanishes at $R = 0$ because spherical shell area $4\pi R^2 \to 0$. Always include the $4\pi R^2$ Jacobian when comparing with scalar histogram counts.
# > - **Finite-$N$ Gaussian breakdown near full extension:** The Gaussian density Eq. (2.5) assigns small non-zero tail weight beyond $R_{\max} = N b$, whereas real FJC walks satisfy $R \le N b$ strictly; Chapter 04 restores finite extensibility via the Langevin force law.

# %%
import math
from polyphys import ideal_chain, polymers, simulation


def toeplitz_cn_from_scratch(n_bonds: int, theta_deg: float = 68.0) -> float:
    """Compute C_n = (1/n) sum_{i,j} (cos theta)^|i - j| directly from the n x n Toeplitz matrix."""
    c_val = math.cos(math.radians(theta_deg))
    idx = np.arange(n_bonds)
    corr_matrix = c_val ** np.abs(idx[:, None] - idx[None, :])
    return float(np.sum(corr_matrix) / n_bonds)


# 1. Verify explicit Toeplitz matrix summation against closed-form Eq. (2.2) and polyphys
for n_test in (2, 5, 12, 40, 150):
    cn_mat = toeplitz_cn_from_scratch(n_test, 68.0)
    cn_pkg = ideal_chain.characteristic_ratio_finite(n_test, 68.0)
    assert np.isclose(cn_mat, cn_pkg, rtol=1.0e-13)

c_inf_frc = ideal_chain.freely_rotating_characteristic_ratio(68.0)
assert toeplitz_cn_from_scratch(400, 68.0) < c_inf_frc
assert abs(c_inf_frc - toeplitz_cn_from_scratch(400, 68.0)) / c_inf_frc < 1.0e-2

# 2. Verify Kuhn mapping on 100 kg/mol polystyrene and numerical quadrature of 3D radial PDF
ps = polymers.POLYMERS["PS"]
ch_ps = ideal_chain.ideal_chain(ps, 1.0e5)
assert np.isclose(ch_ps.mean_square_end_to_end, ps.mean_square_end_to_end(1.0e5), rtol=1.0e-14)
assert np.isclose(ch_ps.contour_length, ps.contour_length(1.0e5), rtol=1.0e-14)

r_quad = np.linspace(0.0, 6.0 * ch_ps.end_to_end, 4000)
prad_quad = np.asarray([ch_ps.radial_pdf(float(rv)) for rv in r_quad])
norm_quad = float(np.trapezoid(prad_quad, r_quad))
mean_r_quad = float(np.trapezoid(r_quad * prad_quad, r_quad))
ms_r_quad = float(np.trapezoid((r_quad**2) * prad_quad, r_quad))

assert np.isclose(norm_quad, 1.0, atol=1.0e-10)
assert np.isclose(mean_r_quad, ideal_chain.mean_end_to_end(ch_ps.N, ch_ps.b), rtol=1.0e-8)
assert np.isclose(ms_r_quad, ch_ps.mean_square_end_to_end, rtol=1.0e-8)

# 3. Verify Kratky-Porod & Benoit-Doty rod and coil limits
lp_dna = ideal_chain.DNA_PERSISTENCE_LENGTH
r2_rod = ideal_chain.wlc_mean_square_end_to_end(1.0e-4 * lp_dna, lp_dna)
rg2_rod = ideal_chain.wlc_radius_of_gyration_squared(1.0e-4 * lp_dna, lp_dna)
r2_coil = ideal_chain.wlc_mean_square_end_to_end(1.0e4 * lp_dna, lp_dna)
rg2_coil = ideal_chain.wlc_radius_of_gyration_squared(1.0e4 * lp_dna, lp_dna)

assert np.isclose(r2_rod / (1.0e-4 * lp_dna) ** 2, 1.0, rtol=1.0e-4)
assert np.isclose(12.0 * rg2_rod / (1.0e-4 * lp_dna) ** 2, 1.0, rtol=1.0e-4)
assert np.isclose(r2_coil / (2.0 * lp_dna * (1.0e4 * lp_dna)), 1.0, rtol=2.0e-4)
assert np.isclose(r2_coil / rg2_coil, 6.0, rtol=5.0e-4)

print(
    f"Tetrahedral FRC C_inf = {c_inf_frc:.4f} (Toeplitz n=40 gives C_40 = {toeplitz_cn_from_scratch(40, 68.0):.4f})\n"
    f"PS 100 kg/mol Kuhn chain: N = {ch_ps.N:.1f}, b = {ch_ps.b:.2f} nm, R_0 = {ch_ps.end_to_end:.2f} nm, "
    f"R_g = {ch_ps.radius_of_gyration:.2f} nm (PDF norm = {norm_quad:.8f})"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 2.1 benchmarks continuum semiflexible scaling alongside 3D stochastic random-walk conformations. Panel (a) plots the dimensionless Kratky-Porod ratio $\langle \mathbf{R}^2 \rangle / L^2$ and scaled Benoit-Doty ratio $12 \langle R_g^2 \rangle / L^2$ across six decades of contour-to-persistence ratio $L / l_p \in [10^{-2}, 10^4]$, anchoring four experimental polymer regimes along the curve: a $10\ \mathrm{\mu m}$ F-actin filament with $l_p = 17\ \mathrm{\mu m}$ and $L / l_p = 0.588$, a $147\ \mathrm{bp}$ nucleosomal dsDNA segment with $L = 50.0\ \mathrm{nm}$ and $L / l_p = 1.00$, $100\ \mathrm{kg/mol}$ polystyrene with $l_p = b/2 = 0.90\ \mathrm{nm}$ and $L / l_p = 277.8$, and $48.5\ \mathrm{kbp}$ $\lambda$-phage dsDNA with $L = 16.49\ \mathrm{\mu m}$ and $L / l_p = 329.8$.
#
# Panel (b) simulates an ensemble of $4000$ independent 3D freely jointed chains of $N = 100$ segments (`simulation.freely_jointed_chain`), verifying the normalized empirical distance histogram and `sample_statistics` moments against the parameter-free Gaussian radial distribution $R_0 P_{\mathrm{rad}}(R)$ of Eq. (2.5).

# %%
x_wlc = np.geomspace(1.0e-2, 1.0e4, 300)
lp_ref = 50.0
r2_norm_wlc = np.asarray(
    [ideal_chain.wlc_mean_square_end_to_end(float(xv * lp_ref), lp_ref) / (xv * lp_ref) ** 2 for xv in x_wlc]
)
rg2_norm_wlc = np.asarray(
    [12.0 * ideal_chain.wlc_radius_of_gyration_squared(float(xv * lp_ref), lp_ref) / (xv * lp_ref) ** 2 for xv in x_wlc]
)

bio_benchmarks = [
    ("F-actin (10 um)", 10.0e3 / 17.0e3, COLORS["plum"], "s"),
    ("147 bp dsDNA", ideal_chain.dna_contour_length(147) / lp_dna, COLORS["cerulean"], "D"),
    ("PS (100 kg/mol)", ps.contour_length(1.0e5) / (0.5 * ps.kuhn_length), COLORS["crimson"], "o"),
    ("lambda dsDNA", ideal_chain.dna_contour_length(48502) / lp_dna, COLORS["carmine"], "^"),
]

# 3D Freely-jointed chain Monte Carlo ensemble (N = 100, 4000 walks)
rng_mc = np.random.default_rng(2026)
n_fjc, b_fjc, n_walks = 100, 1.0, 4000
confs_fjc = [simulation.freely_jointed_chain(n_fjc, b=b_fjc, rng=rng_mc) for _ in range(n_walks)]
stats_fjc = simulation.sample_statistics(confs_fjc)
r_samples = np.asarray([math.sqrt(simulation.end_to_end_squared(c)) for c in confs_fjc])
r0_fjc = b_fjc * math.sqrt(n_fjc)

assert abs(stats_fjc.mean_r2 - n_fjc * b_fjc**2) < 3.0 * stats_fjc.sem_r2
assert abs(stats_fjc.ratio - 6.0) < 0.15

u_rad = np.linspace(0.0, 2.6, 300)
prad_theory_scaled = r0_fjc * np.asarray([ideal_chain.end_to_end_radial_pdf(float(uv * r0_fjc), n_fjc, b_fjc) for uv in u_rad])
hist_vals, bin_edges = np.histogram(r_samples / r0_fjc, bins=26, range=(0.0, 2.5), density=True)
bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
prad_at_bins = r0_fjc * np.asarray([ideal_chain.end_to_end_radial_pdf(float(bc * r0_fjc), n_fjc, b_fjc) for bc in bin_centers])
rel_l2_hist = float(np.linalg.norm(hist_vals - prad_at_bins) / np.linalg.norm(prad_at_bins))
assert rel_l2_hist < 0.07

print(
    f"FJC MC (N={n_fjc}, {n_walks} walks): <R^2> = {stats_fjc.mean_r2:.2f} +/- {stats_fjc.sem_r2:.2f} (exact 100.00), "
    f"<R^2>/<R_g^2> = {stats_fjc.ratio:.3f} (exact 6.000), radial PDF L2 error = {rel_l2_hist:.3f}"
)

fig, axes = figure(1, 2)

axes[0].loglog(x_wlc, r2_norm_wlc, "-", color=COLORS["cobalt"], label=r"$\langle \mathbf{R}^2 \rangle / L^2$")
axes[0].loglog(x_wlc, rg2_norm_wlc, "--", color=COLORS["cerulean"], label=r"$12 \langle R_g^2 \rangle / L^2$")
for b_name, x_b, col_b, mk_b in bio_benchmarks:
    y_b = ideal_chain.wlc_mean_square_end_to_end(x_b * lp_ref, lp_ref) / (x_b * lp_ref) ** 2
    axes[0].loglog(
        [x_b],
        [y_b],
        mk_b,
        color=col_b,
        mfc="white" if mk_b == "o" else col_b,
        mew=1.3,
        ms=5.4,
        zorder=5,
        label=b_name,
    )
slope_triangle(axes[0], 40.0, 0.022, -1.0, width_decades=0.75, label=r"$(L / l_p)^{-1}$")
axes[0].set(
    xlabel=r"reduced contour length $L / l_p$",
    ylabel=r"normalized square size",
    xlim=(1.0e-2, 1.0e4),
    ylim=(1.5e-4, 2.2),
)
axes[0].legend(loc="lower left", fontsize=7.0)
panel_label(axes[0], "(a)", x=0.88, y=0.95)

axes[1].bar(
    bin_centers,
    hist_vals,
    width=0.88 * (bin_edges[1] - bin_edges[0]),
    color=COLORS["ice"],
    edgecolor=COLORS["cerulean"],
    lw=0.8,
    label=r"3D FJC MC, $N = 100$",
)
axes[1].plot(u_rad, prad_theory_scaled, "-", color=COLORS["cobalt"], lw=1.8, label=r"Gaussian $R_0 P_{\mathrm{rad}}(R)$")
axes[1].axvline(math.sqrt(2.0 / 3.0), color=COLORS["plum"], ls=":", lw=1.2, label=r"mode $R^{\ast} / R_0 = 0.816$")
axes[1].axvline(1.0, color=COLORS["crimson"], ls="--", lw=1.2, label=r"RMS $R_0 / R_0 = 1.000$")
axes[1].set(
    xlabel=r"reduced end-to-end distance $R / R_0$",
    ylabel=r"scaled radial density $R_0 P_{\mathrm{rad}}(R)$",
    xlim=(0.0, 2.5),
    ylim=(0.0, 1.25),
)
axes[1].legend(loc="upper right", fontsize=7.1)
panel_label(axes[1], "(b)")

show_figure(fig, "02_ideal_chains_and_wlc")

# %% [markdown]
# **Figure 2.1.** (a) Universal Kratky-Porod worm-like chain crossover from the rigid-rod plateau, where $\langle \mathbf{R}^2 \rangle / L^2 \to 1$ and $12 \langle R_g^2 \rangle / L^2 \to 1$ for $L \ll l_p$, to the Gaussian coil scaling $\langle \mathbf{R}^2 \rangle / L^2 \simeq 2(L / l_p)^{-1}$ for $L \gg l_p$, placing cytoskeletal F-actin at $L / l_p = 0.59$, nucleosomal $147\ \mathrm{bp}$ dsDNA at $L / l_p = 1.0$, $100\ \mathrm{kg/mol}$ polystyrene at $L / l_p = 278$, and $\lambda$-phage dsDNA at $L / l_p = 330$ on a single dimensionless master curve. (b) Normalized 3D Gaussian radial distribution $R_0 P_{\mathrm{rad}}(R)$ versus $R / R_0$ compared against $4000$ simulated freely jointed walks of $N = 100$ bonds, illustrating the distinct radial peak $R^{\ast} / R_0 = \sqrt{2/3} \approx 0.816$ and RMS coil size $R / R_0 = 1$.
#
# ### How to Read Figure 2.1
# - **Panel (a) master curves and polymer regime markers (Tier 1 — Independent Numerical Verification):** Solid cobalt and dashed cerulean curves evaluate the analytical Kratky-Porod and Benoit-Doty integrals Eq. (2.7) via Taylor-stabilized `wlc_mean_square_end_to_end` and `wlc_radius_of_gyration_squared`. The reference slope triangle verifies the exact $-1$ power law in the flexible-coil regime, while the four polymer markers evaluate Eq. (2.7) at database persistence and contour lengths.
# - **Panel (b) stochastic ensemble versus analytical Gaussian limit (Tier 1 — Independent Numerical Verification):** Ice-filled bars show the empirical probability density of $R / R_0$ from $4000$ independent 3D continuum random walks (`freely_jointed_chain`), matching the parameter-free Gaussian Maxwell distribution Eq. (2.5) with relative $L_2$ histogram discrepancy $0.03$ and ensemble ratio $\langle \mathbf{R}^2 \rangle / \langle R_g^2 \rangle = 6.00 \pm 0.05$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Two physical subtleties distinguish local chain stiffness from global Gaussian elasticity:
# - **Stiffness is scale-dependent:** Double-stranded DNA is often called a "stiff biopolymer" because its persistence length $l_p = 50\ \mathrm{nm}$ — giving Kuhn length $b = 100\ \mathrm{nm}$, or roughly $294\ \mathrm{bp}$ — is fifty times larger than that of polystyrene where $l_p = 0.9\ \mathrm{nm}$. On the scale of a histone octamer wrapping $147\ \mathrm{bp}$ of contour $L = 50\ \mathrm{nm} = l_p$, DNA resists bending strongly. Yet on the scale of viral $\lambda$-phage DNA containing $48.5\ \mathrm{kbp}$ of contour $L = 16.5\ \mathrm{\mu m} \approx 165 b$ or chromosomal fragments, DNA behaves as an entropic Gaussian coil on ideal scales.
# - **Coil pervaded volume and melt interpenetration:** Because an ideal chain has coil radius $R_0 = b N^{1/2}$ spanning pervaded volume $V \sim R_0^3 = b^3 N^{3/2}$ while its own monomers occupy hard-core volume $\sim N b^3$, the internal self-volume fraction inside a single coil scales as $\phi_{\mathrm{self}} \sim N^{-1/2} \ll 1$ (`IdealChain.internal_volume_fraction`). In a dense melt at $\phi = 1$, roughly $N^{1/2}$ neighboring chains must share the pervaded volume of every coil, screening two-body excluded-volume repulsions (Flory's ideality theorem).
#
# > **Self-Check Question 1:** Why does the 3D vector density $P(\mathbf{R})$ attain its global maximum at $\mathbf{R} = \mathbf{0}$, whereas the scalar distance distribution $P_{\mathrm{rad}}(R)$ vanishes at $R = 0$ and peaks at $R^{\ast} = b\sqrt{2N/3}$?
# >
# > *Answer:* $P(\mathbf{R})\ dR_x\ dR_y\ dR_z$ measures probability per unit *volume* around a specific point $\mathbf{R}$, and the origin $\mathbf{R} = \mathbf{0}$ can be closed by the largest number of symmetric random-walk paths. By contrast, $P_{\mathrm{rad}}(R)\ dR = 4\pi R^2 P(\mathbf{R})\ dR$ integrates over *all* vectors on the spherical shell of radius $R$. Near $R = 0$ the shell surface area $4\pi R^2$ shrinks quadratically to zero, whereas at large $R$ the Gaussian factor $\exp[-3R^2/(2Nb^2)]$ decays exponentially; their product peaks at $R^{\ast} = b\sqrt{2N/3}$.
#
# > **Self-Check Question 2:** If a $4$-arm star polymer and a linear polymer are synthesized from the same monomer to the exact same total molar mass $M$, how does the star's ideal radius of gyration $R_g$ compare with that of the linear chain, and how could SEC coupled with multi-angle light scattering (SEC-MALS) detect the branching?
# >
# > *Answer:* By Eq. (2.6), a $4$-arm star has Zimm-Stockmayer contraction factor $g = [3(4) - 2]/4^2 = 10 / 16 = 0.625$, so its radius of gyration is $\sqrt{0.625} \approx 0.791$ times that of the equal-mass linear chain. In SEC-MALS, the star elutes *later* than a linear chain of equal $M$ (smaller hydrodynamic volume) and exhibits a smaller measured $R_g$ at fixed light-scattering molar mass $M_w$.
#
# ## 6. Exercises
#
# 1. **Verify:** Evaluate the normalized Benoit-Doty radius of gyration $12 \langle R_g^2 \rangle / L^2$ across ultra-stiff filaments $x = L / l_p \in [10^{-7}, 10^{-1}]$ using both naive direct evaluation of $l_p^2 [x/3 - 1 + 2/x - 2(1 - e^{-x})/x^2]$ in IEEE-754 float64 and `ideal_chain.wlc_radius_of_gyration_squared`. Quantify the catastrophic floating-point cancellation error of the naive formula below $x = 10^{-4}$ against the exact rod limit $1 - x/5 + x^2/30 + O(x^3)$.
# 2. **Diagnose:** For polyethylene rotational isomers with trans-gauche energy penalty $\Delta E = E_g - E_t = 2.1\ \mathrm{kJ/mol}$, convert $\Delta E$ to joules per bond via Avogadro's constant, compute the trans fraction $f_t(T)$, mean torsion cosine $\langle \cos\phi \rangle(T)$, and independent-torsion characteristic ratio $C_{\infty}(T)$ across $T \in [200, 1000]\ \mathrm{K}$ using `trans_fraction`, `mean_cos_torsion`, and `hindered_rotation_characteristic_ratio`. Verify convergence to the FRC limit as $T \to \infty$, and solve by bisection for the effective $\langle \cos\phi \rangle$ required to match experimental $C_{\infty} = 7.4$ at $413\ \mathrm{K}$.
# 3. **Extend:** Generate vectorized 3D random-walk ensembles using $N = 240$ Kuhn segments and $3000$ realizations per architecture for a linear chain, a closed Brownian-bridge ring, and uniform $f$-arm stars with $f \in \{3, 4, 6, 12\}$. Verify every simulated contraction ratio $g = \langle R_g^2 \rangle_{\mathrm{arch}} / \langle R_g^2 \rangle_{\mathrm{lin}}$ against `radius_of_gyration_ring` and `radius_of_gyration_star`.
#
# [Executed worked solutions](../../solutions/part1_chains_elasticity/02_ideal_chains_and_architectures_solutions.ipynb) · [Notation](../../docs/notation.md)
