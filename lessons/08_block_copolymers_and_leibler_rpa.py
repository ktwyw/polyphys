# %% [markdown]
# # 08 · Block Copolymer Microphase Separation and Leibler RPA
#
# **Track:** Part II — Solution Thermodynamics, Characterization & Self-Assembly
#
# **Companion Reference:** Leibler (1980); Bates and Fredrickson (1999); Rubinstein and Colby (2003), §4.7; Strobl (2007), §3.4
#
# **Prerequisites:** Chapters 05–07 (Flory–Huggins mixing thermodynamics, Debye coil scattering, homopolymer blend RPA), 1D scalar minimization
#
# **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# In a binary homopolymer blend of equal chain lengths $N_A = N_B = N$, translational mixing entropy per lattice site scales as $N^{-1}$, so unfavorable segment contacts drive macroscopic demixing at zero wavevector, $q \to 0$, once $\chi N > 2$ (Chapter 07). If the $A$ subchain of $f N$ segments and the $B$ subchain of $(1 - f) N$ segments are instead covalently joined end-to-end into a single A–B diblock copolymer of polymerization index $N$, macroscopic phase separation is topologically forbidden: segregating $A$ monomers into a domain much thicker than the unperturbed coil radius $R_g = b\sqrt{N/6}$ would either drag covalently attached $B$ blocks deep into the $A$-rich region or violate melt incompressibility.
#
# Covalent connectivity therefore suppresses long-wavelength composition fluctuations at $q \to 0$ — creating a scattering **correlation hole** where $S(0) = 0$ — while concentrating composition fluctuations at a finite characteristic wavevector $q^{\ast} \sim R_g^{-1}$. When segmental repulsion $\chi N$ increases upon cooling, the scattering peak $S(q^{\ast})$ sharpens until the disordered melt undergoes **microphase separation** into periodic nanoscale morphologies with domain periods of $10$ to $100\ \mathrm{nm}$. Formulating Leibler's (1980) Random-Phase Approximation (**RPA**) links single-chain Gaussian correlations directly to small-angle X-ray and neutron scattering (**SAXS/SANS**), order–disorder thresholds, and strong-segregation domain scaling.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Derive the diblock single-chain correlation matrix $S_{ij}^{(0)}(q)$ and Leibler's structure factor $S(q)/N = [F(x, f) - 2\chi N]^{-1}$ in terms of $x = q^2 R_g^2$, prove the $x \to 0$ correlation-hole divergence $F(x, f) \sim 3/[2 f^2(1 - f)^2 x]$, distinguish the RPA spinodal $(\chi N)_s(f)$ from the first-order order–disorder transition $(\chi N)_{\mathrm{ODT}}(f)$ at $f \neq 1/2$, and contrast weak-segregation $d \propto N^{1/2}$ spacing against Semenov's strong-segregation $d \approx 1.10\ b N^{2/3}\chi^{1/6}$ brush-stretching law.
# - **Algorithmic:** Implement cancellation-safe generalized Debye block integrals $g_1(f, x)$ and golden-section scalar minimization of $F(x, f)$ from scratch in Python/NumPy without black-box optimizers.
# - **Verification:** Recover the symmetric benchmarks $(\chi N)_s(1/2) = 10.495$ and $q^{\ast} R_g = 1.946$ to relative tolerances below $10^{-8}$ against `polyphys.blends`, verify $f \leftrightarrow 1 - f$ exchange symmetry, and confirm the `order_disorder_chi_n` asymmetry guard (**Tier 1 — Independent Numerical Verification**).
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider a monodisperse, incompressible melt of A–B diblock chains, each comprising $N$ Kuhn segments of equal statistical segment length $b$ and reference volume $v$. Monomers $s \in [0, f N]$ belong to block $A$ with volume fraction $f \in (0, 1)$, and monomers $s \in (f N, N]$ belong to block $B$ with volume fraction $1 - f$. The unperturbed whole-chain radius of gyration satisfies $R_g^2 = N b^2 / 6$, defining the dimensionless squared wavevector $x = q^2 R_g^2 = q^2 N b^2 / 6 \ge 0$.
#
# ### Single-Chain Block Correlation Matrix and Generalized Debye Function
#
# Along an ideal Gaussian contour, the Fourier-space pair correlation between segments $s$ and $s'$ averages to $\langle \exp[i\mathbf{q}\cdot(\mathbf{r}(s) - \mathbf{r}(s'))]\rangle_0 = \exp(-q^2 b^2 \lvert s - s'\rvert / 6) = \exp(-x\lvert s - s'\rvert / N)$. Integrating over a contiguous subchain of length $f N$ defines the **generalized Debye block function**
#
# $$g_1(f, x) = \frac{1}{N^2}\int_0^{f N}\int_0^{f N} \exp\left(-\frac{x\lvert s - s'\rvert}{N}\right)\ ds\ ds' = \frac{2\left(f x + e^{-f x} - 1\right)}{x^2}. \tag{8.1}$$
#
# At $f = 1$, $g_1(1, x) = 2(x + e^{-x} - 1)/x^2$ recovers the full-chain Debye form factor $P_{\mathrm{Debye}}(x)$. Expanding $e^{-f x}$ around $x = 0$ gives $g_1(f, x) = f^2\left[1 - \frac{1}{3}f x + \frac{1}{12}(f x)^2 - \dots\right]$, so $g_1(f, 0) = f^2$. The bare intra-chain correlation matrix $S_{ij}^{(0)}(q)$ for species $i, j \in \{A, B\}$ follows immediately from Eq. (8.1):
#
# $$\frac{S_{AA}^{(0)}(q)}{N} = g_1(f, x), \qquad \frac{S_{BB}^{(0)}(q)}{N} = g_1(1 - f, x). \tag{8.2}$$
#
# Because summing all monomer pairs $(s, s') \in [0, N]^2$ decomposes into A–A, B–B, and two symmetric A–B blocks, $S_{AA}^{(0)}(q) + 2 S_{AB}^{(0)}(q) + S_{BB}^{(0)}(q) = N g_1(1, x)$, fixing the off-diagonal cross-correlation without an additional integral:
#
# $$\frac{S_{AB}^{(0)}(q)}{N} = \frac{1}{2}\left[g_1(1, x) - g_1(f, x) - g_1(1 - f, x)\right]. \tag{8.3}$$
#
# ### Random-Phase Approximation and the Correlation Hole
#
# Within the RPA (de Gennes 1979; Leibler 1980), monomers respond as ideal Gaussian chains to self-consistent internal exchange potentials coupled by the Flory interaction parameter $\chi$ and an incompressibility Lagrange multiplier enforcing $\delta\phi_A(\mathbf{q}) + \delta\phi_B(\mathbf{q}) = 0$ for every $\mathbf{q} \neq \mathbf{0}$. Projecting the $2 \times 2$ inverse bare response matrix $\left[\mathbf{S}^{(0)}(q)\right]^{-1}$ onto the incompressibility mode $(1, -1)^{\mathsf{T}}$ yields the collective composition structure factor $S(q) = \langle\lvert\delta\phi_A(\mathbf{q})\rvert^2\rangle / v$:
#
# $$\frac{N}{S(q)} = F(x, f) - 2\chi N, \qquad F(x, f) = \frac{S_{AA}^{(0)} + 2 S_{AB}^{(0)} + S_{BB}^{(0)}}{S_{AA}^{(0)} S_{BB}^{(0)} - \left(S_{AB}^{(0)}\right)^2} = \frac{g_1(1, x)}{g_1(f, x) g_1(1 - f, x) - \frac{1}{4}\left[g_1(1, x) - g_1(f, x) - g_1(1 - f, x)\right]^2}. \tag{8.4}$$
#
# Examining the small-$x$ and large-$x$ asymptotes of $F(x, f)$ reveals why microphase separation selects a finite length scale:
# 1. **Long-wavelength correlation hole at $x = q^2 R_g^2 \ll 1$:** Substituting $g_1(f, x) = f^2 - \frac{1}{3}f^3 x + O(x^2)$ into the denominator of Eq. (8.4) cancels the $O(1)$ term $f^2(1 - f)^2 - \frac{1}{4}[2 f(1 - f)]^2 = 0$ identically because total block stoichiometry is fixed on every chain. Using $1 - f^3 - (1 - f)^3 = 3 f(1 - f)$ leaves denominator $\frac{2}{3}f^2(1 - f)^2 x + O(x^2)$, so
#
# $$F(x, f) \sim \frac{3}{2 f^2(1 - f)^2 x} \to +\infty \implies \frac{S(q)}{N} \sim \frac{2}{3}f^2(1 - f)^2 (q R_g)^2 \to 0 \qquad (q R_g \to 0). \tag{8.5}$$
#
# 2. **Short-wavelength coil regime at $x = q^2 R_g^2 \gg 1$:** For wavelengths much smaller than a block radius, $g_1(f, x) \sim 2 f / x$ while the cross-block interference $g_1(1, x) - g_1(f, x) - g_1(1 - f, x) \sim 2 / x^2$ decays faster by $x^{-1}$, giving
#
# $$F(x, f) \sim \frac{x}{2 f(1 - f)} \to +\infty \implies \frac{S(q)}{N} \sim \frac{2 f(1 - f)}{(q R_g)^2} \qquad (q R_g \gg 1). \tag{8.6}$$
#
# Because $F(x, f)$ diverges both as $x \to 0^+$ and as $x \to \infty$ while remaining strictly positive and smooth on $(0, \infty)$, it attains a unique positive minimum at $x^{\ast}(f) = [q^{\ast}(f) R_g]^2$.
#
# ### Mean-Field Spinodal versus Order–Disorder Transition (ODT)
#
# As $\chi N$ increases from the athermal state $\chi N = 0$, the scattering peak at $q^{\ast} = \sqrt{x^{\ast}(f)} / R_g$ grows linearly in inverse intensity, $N / S(q^{\ast}) = F(x^{\ast}(f), f) - 2\chi N$, and diverges at the **mean-field RPA spinodal**
#
# $$(\chi N)_s(f) = \frac{1}{2}\min_{x > 0} F(x, f) = \frac{1}{2}F(x^{\ast}(f), f). \tag{8.7}$$
#
# For a symmetric diblock with $f = 1/2$, minimizing Eq. (8.4) yields $x^{\ast}(1/2) \approx 3.7852$, corresponding to peak wavevector $q^{\ast} R_g \approx 1.9456$ and threshold $(\chi N)_s(1/2) \approx 10.4949$ — more than five times higher than the homopolymer blend critical value $(\chi N)_c = 2$ because microphase separation pays the conformational entropy cost of localizing A–B junctions near internal interfaces.
#
# **Honest thermodynamic distinction between $(\chi N)_s$ and $(\chi N)_{\mathrm{ODT}}$:** In Leibler's (1980) fourth-order Landau free-energy expansion $\Delta F[\psi] = \sum_{\mathbf{q}} \Gamma_2(q)\lvert\psi_{\mathbf{q}}\rvert^2 + \Gamma_3(f)\dots + \Gamma_4(f)\dots$, the cubic three-wavevector vertex $\Gamma_3(f)$ vanishes by $A \leftrightarrow B$ exchange symmetry **strictly at $f = 1/2$**. Consequently, within mean-field theory, $(\chi N)_{\mathrm{ODT}} = (\chi N)_s = 10.495$ is a continuous second-order transition directly into lamellae (`LAM`) only at $f = 1/2$. For any asymmetric composition $f \neq 1/2$, $\Gamma_3(f) \neq 0$ allows triplets of reciprocal-lattice vectors summing to zero to stabilize body-centered cubic (`BCC`) spheres via a weak first-order transition at $(\chi N)_{\mathrm{ODT}}(f) < (\chi N)_s(f)$ slightly below the RPA spinodal. In `polyphys.blends`, `order_disorder_chi_n(f)` enforces this physical boundary by raising `ValueError` for $f \neq 1/2$ unless `spinodal_proxy=True` is passed explicitly. Moreover, at finite invariant polymerization index $\bar{N} = N b^6 / v^2$, Brazovskii–Fredrickson–Helfand composition fluctuations render even the symmetric $f = 1/2$ transition weakly first-order at $(\chi N)_{\mathrm{ODT}} \approx 10.495 + 41.0\ \bar{N}^{-1/3}$ (Fredrickson and Helfand 1987).
#
# ### Morphology Sequence and Weak- versus Strong-Segregation Domain Spacing
#
# Deep in the ordered regime, spontaneous interfacial curvature bends toward the minority block so the longer majority block gains conformational volume, producing the equilibrium morphology progression as $\min(f, 1 - f)$ decreases from $0.50$ toward $0$ (Matsen and Bates 1996; Bates and Fredrickson 1999): lamellae (`LAM`), bicontinuous double gyroid (`GYR`), hexagonally packed cylinders (`HEX`), and `BCC` spheres.
#
# Near the spinodal in the **weak-segregation regime**, composition profiles remain nearly single-harmonic with domain period fixed by $q^{\ast}$:
#
# $$d_{\mathrm{weak}}(N, f) = \frac{2\pi}{q^{\ast}} = \frac{2\pi R_g}{\sqrt{x^{\ast}(f)}} = \frac{2\pi b}{\sqrt{6 x^{\ast}(f)}} N^{1/2} \approx 3.229\ R_g \qquad (f = 1/2). \tag{8.8}$$
#
# In the **strong-segregation regime** where $\chi N \gg 10$ (Semenov 1985), narrow Helfand–Tagami interfaces of width $w = 2 b / \sqrt{6\chi}$ and tension $\gamma = (b k_B T / v)\sqrt{\chi / 6}$ separate nearly pure $A$ and $B$ layers. In a symmetric lamellar stack of period $d$, each chain of volume $N v$ occupies interfacial area $\Sigma = 2 N v / d$, since two A–B interfaces occur within each repeat period $d$, while stretching uniformly across half-layers of thickness $d / 2$. Combining interfacial free energy $\gamma\Sigma$ with Semenov's brush-stretching elastic penalty yields the free energy per chain
#
# $$\frac{F_{\mathrm{lam}}(d)}{k_B T} = \frac{2 N b}{d}\sqrt{\frac{\chi}{6}} + \frac{\pi^2 d^2}{32 N b^2}. \tag{8.9}$$
#
# Setting $\partial F_{\mathrm{lam}} / \partial d = 0$ balances interfacial area minimization against chain stretching:
#
# $$d_{\mathrm{strong}} = \left(\frac{32}{\pi^2}\right)^{1/3} 6^{-1/6} b N^{2/3}\chi^{1/6} \approx 1.098\ b N^{2/3}\chi^{1/6}. \tag{8.10}$$
#
# Comparing Eqs. (8.8) and (8.10) shows that $d_{\mathrm{strong}} / R_0 \propto N^{1/6}\chi^{1/6}$: strongly segregated chains stretch appreciably beyond their Gaussian random-walk dimensions to reduce costly A–B interfacial area.
#
# | Symbol | Physical Meaning | Unit / Definition |
# | :--- | :--- | :--- |
# | $N$, $f$, $b$, $v$ | Total Kuhn segments, $A$-block volume fraction, Kuhn length, segment volume | $\text{—}$, $\text{—}$, $\mathrm{nm}$, $\mathrm{nm^3}$ |
# | $R_g$, $x = q^2 R_g^2$ | Ideal whole-chain radius of gyration $b\sqrt{N/6}$ and reduced squared wavevector | $\mathrm{nm}$, $\text{—}$ |
# | $g_1(f, x)$, $F(x, f)$ | Generalized Debye block integral and Leibler inverse-susceptibility kernel | $\text{—}$, $\text{—}$ |
# | $S(q) / N$ | Collective RPA composition structure factor per segment $[F(x, f) - 2\chi N]^{-1}$ | $\text{—}$ |
# | $(\chi N)_s(f)$, $(\chi N)_{\mathrm{ODT}}(f)$ | Mean-field RPA spinodal and thermodynamic order–disorder threshold | $\text{—}$ |
# | $d_{\mathrm{weak}}$, $d_{\mathrm{strong}}$ | Periodic domain spacing in weak $N^{1/2}$ and strong $N^{2/3}\chi^{1/6}$ segregation | $\mathrm{nm}$ |
#
# ## 3. Inside the Algorithm
#
# Evaluating $F(x, f)$ and locating its minimum $x^{\ast}(f)$ cleanly across all compositions $f \in (0, 1)$ requires two numerical safeguards:
# 1. **Series guard for $g_1(f, x)$ near $f x = 0$:** Direct evaluation of $2(f x + e^{-f x} - 1)/x^2$ subtracts two nearly equal numbers near unity and divides by $x^2$, losing half of IEEE-754 float64 precision around $f x \sim 10^{-4}$ and all precision by $f x \sim 10^{-8}$. Switching to the four-term Taylor expansion $f^2(1 - y/3 + y^2/12 - y^3/60)$ for $y = f x < 10^{-3}$ maintains full machine precision down to $x = 0$.
# 2. **Derivative-free golden-section search on a composition-aware bracket:** Differentiating Eq. (8.4) analytically produces unwieldy quotients of exponentials, whereas $F(x, f)$ is strictly unimodal on $(0, \infty)$. Golden-section search shrinks a bracket $[a, b]$ by the constant ratio $\varphi = (\sqrt{5} - 1)/2 \approx 0.61803$ per evaluation while reusing one interior function value each step. Because thin minority blocks push coil asymptotics to $x \sim 1 / \min(f, 1 - f)$, scaling the upper bracket as $x_{\mathrm{hi}}(f) = \max(40, 10 / \min(f, 1 - f))$ guarantees capture of $x^{\ast}(f)$ for extreme asymmetries.
#
# > **Numerical Watch-Outs:**
# > - **Catastrophic cancellation in the correlation hole:** Plotting $S(q)/N$ near $q = 0$ with an unguarded `exp(-f*x)` formula produces spurious jagged spikes or negative denominators $g_A g_B - S_{AB}^2 \le 0$ (diagnosed quantitatively in Exercise 2).
# > - **Quadratic flatness near a smooth minimum:** Near $x^{\ast}$, $F(x) \approx F(x^{\ast}) + \frac{1}{2}F''(x^{\ast})(x - x^{\ast})^2$, so float64 function values cannot resolve $x^{\ast}$ finer than $\sqrt{\varepsilon_{\mathrm{mach}}} \approx 1.5 \times 10^{-8}$; set golden-section bracket tolerance around $10^{-10}$ rather than $10^{-16}$.
# > - **Do not conflate $(\chi N)_s(f)$ with $(\chi N)_{\mathrm{ODT}}(f)$ away from $f = 1/2$:** Always label asymmetric RPA curves as the mean-field spinodal $(\chi N)_s(f)$ rather than the thermodynamic first-order ODT.

# %%
from polyphys import blends


def g1_manual(f: float, x):
    """Cancellation-safe generalized Debye block integral g_1(f, x) on scalar or array x >= 0."""
    x_arr = np.asarray(x, dtype=float)
    y = f * x_arr
    out = np.empty_like(x_arr)
    small = y < 1.0e-3
    ys = y[small]
    out[small] = (f**2) * (1.0 - ys / 3.0 + (ys**2) / 12.0 - (ys**3) / 60.0)
    xl = x_arr[~small]
    yl = y[~small]
    out[~small] = 2.0 * (yl + np.exp(-yl) - 1.0) / (xl**2)
    return float(out) if np.ndim(x) == 0 else out


def leibler_F_manual(x, f: float):
    """Leibler RPA kernel F(x, f) = N / S_0(q) evaluated transparently from Eqs. (8.1)-(8.4)."""
    x_arr = np.asarray(x, dtype=float)
    out = np.full_like(x_arr, np.inf)
    pos = x_arr > 0.0
    xp = x_arr[pos]
    g_full = g1_manual(1.0, xp)
    g_a = g1_manual(f, xp)
    g_b = g1_manual(1.0 - f, xp)
    denom = g_a * g_b - 0.25 * (g_full - g_a - g_b) ** 2
    valid = denom > 0.0
    out_pos = np.full_like(xp, np.inf)
    out_pos[valid] = g_full[valid] / denom[valid]
    out[pos] = out_pos
    return float(out) if np.ndim(x) == 0 else out


def golden_section_min_manual(func, lo: float, hi: float, tol: float = 1.0e-10, maxiter: int = 200) -> float:
    """From-scratch golden-section search for the minimum of a unimodal scalar function on [lo, hi]."""
    inv_phi = 0.5 * (np.sqrt(5.0) - 1.0)
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc, fd = func(c), func(d)
    for _ in range(maxiter):
        if abs(hi - lo) <= tol * (abs(c) + abs(d)):
            break
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = func(c)
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = func(d)
    return 0.5 * (lo + hi)


# Cross-check from-scratch golden-section RPA spinodal and peak position against polyphys.blends
f_checks = [0.15, 0.25, 0.35, 0.50, 0.75]
for f_val in f_checks:
    x_hi = max(40.0, 10.0 / min(f_val, 1.0 - f_val))
    x_star_num = golden_section_min_manual(lambda xv, fv=f_val: leibler_F_manual(xv, fv), 0.1, x_hi)
    chi_n_s_num = 0.5 * leibler_F_manual(x_star_num, f_val)
    assert np.isclose(x_star_num, blends.leibler_peak_position(f_val), rtol=1.0e-8)
    assert np.isclose(chi_n_s_num, blends.leibler_spinodal(f_val), rtol=1.0e-10)
    assert np.isclose(chi_n_s_num, blends.leibler_spinodal(1.0 - f_val), rtol=1.0e-12)

x_star_sym = golden_section_min_manual(lambda xv: leibler_F_manual(xv, 0.5), 0.1, 40.0)
q_rg_sym = float(np.sqrt(x_star_sym))
chi_n_sym = 0.5 * leibler_F_manual(x_star_sym, 0.5)
assert np.isclose(chi_n_sym, 10.4949, rtol=1.0e-4)
assert np.isclose(q_rg_sym, 1.9456, rtol=1.0e-4)

# Verify the order_disorder_chi_n guard for asymmetric f != 0.5
assert np.isclose(blends.order_disorder_chi_n(0.5), chi_n_sym, rtol=1.0e-12)
guard_triggered = False
try:
    blends.order_disorder_chi_n(0.30)
except ValueError:
    guard_triggered = True
assert guard_triggered
assert np.isclose(blends.order_disorder_chi_n(0.30, spinodal_proxy=True), blends.leibler_spinodal(0.30), rtol=1.0e-12)

print(
    f"Symmetric f = 0.50 Leibler RPA benchmarks:\n"
    f"  x* = (q* R_g)^2 = {x_star_sym:.6f} -> q* R_g = {q_rg_sym:.5f}\n"
    f"  (chi N)_s(0.50) = (chi N)_ODT(0.50) = {chi_n_sym:.5f}\n"
    f"Asymmetric f = 0.30 RPA spinodal: (chi N)_s(0.30) = {blends.leibler_spinodal(0.30):.4f} "
    f"(order_disorder_chi_n guard verified: {guard_triggered})"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 8.1 pairs the disordered-state RPA structure factor $S(q)/N$ of a symmetric diblock melt approaching $(\chi N)_s = 10.495$ with the full $(\chi N, f)$ phase map combining the exact mean-field RPA spinodal curve $(\chi N)_s(f)$ and the strong-segregation composition windows (`BCC`, `HEX`, `GYR`, `LAM`) of `polyphys.blends.morphology`. We also verify that our vectorized `S(q)/N` curves agree pointwise with `blends.diblock_structure_factor` across all wavevectors and $\chi N$ values.

# %%
N_ref, b_ref, f_sym = 200.0, 0.65, 0.50
rg_ref = b_ref * np.sqrt(N_ref / 6.0)
q_rg_grid = np.linspace(0.02, 4.8, 360)
x_plot = q_rg_grid**2
chi_n_levels = [0.0, 5.0, 8.0, 9.5, 10.2]

s_over_n = {}
for cn in chi_n_levels:
    s_manual = 1.0 / (leibler_F_manual(x_plot, f_sym) - 2.0 * cn)
    s_pkg = np.array([blends.diblock_structure_factor(q_rg / rg_ref, f_sym, N_ref, cn / N_ref, b_ref) for q_rg in q_rg_grid])
    assert np.allclose(s_manual, s_pkg, rtol=1.0e-11)
    s_over_n[cn] = s_manual

# Verify correlation hole S(q -> 0) -> 0
assert s_over_n[10.2][0] < 3.0e-5

f_map = np.linspace(0.08, 0.92, 241)
spinodal_curve = np.array([blends.leibler_spinodal(fv) for fv in f_map])

fig, axes = figure(1, 2)

curve_cols = palette(len(chi_n_levels))
for cn, col in zip(chi_n_levels, curve_cols):
    axes[0].semilogy(q_rg_grid, s_over_n[cn], "-", color=col, lw=1.6, label=rf"$\chi N = {cn:g}$")
axes[0].axvline(q_rg_sym, color="#666666", ls=":", lw=1.0)
axes[0].annotate(
    r"$q^{\ast} R_g = 1.946$",
    xy=(q_rg_sym, 2.2),
    xytext=(2.62, 2.2),
    fontsize=7.8,
    color="#444444",
    arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.85},
)
axes[0].annotate(
    "correlation hole\n" + r"$S(q \to 0) \to 0$",
    xy=(0.22, 2.5e-3),
    xytext=(0.55, 1.4e-3),
    fontsize=7.4,
    color=COLORS["indigo"],
    arrowprops={"arrowstyle": "->", "color": COLORS["indigo"], "lw": 0.85},
)
axes[0].set(
    xlabel=r"reduced wavevector $q R_g$",
    ylabel=r"normalized structure factor $S(q) / N$",
    xlim=(0.0, 4.8),
    ylim=(6.0e-4, 6.0),
)
axes[0].legend(loc="lower right", fontsize=7.3)
panel_label(axes[0], "(a)", x=0.04, y=0.94)

# Panel (b): exact RPA spinodal + schematic strong-segregation morphology windows above spinodal
y_top = 62.0
morph_windows = [
    (0.08, 0.17, COLORS["ice"], None),
    (0.17, 0.28, COLORS["sky"], None),
    (0.28, 0.34, COLORS["apricot"], None),
    (0.34, 0.66, COLORS["peach"], None),
    (0.66, 0.72, COLORS["apricot"], None),
    (0.72, 0.83, COLORS["sky"], None),
    (0.83, 0.92, COLORS["ice"], None),
]
for f_lo, f_hi, fill_col, _ in morph_windows:
    mask = (f_map >= f_lo - 1e-9) & (f_map <= f_hi + 1e-9)
    axes[1].fill_between(
        f_map[mask],
        spinodal_curve[mask],
        y_top,
        color=fill_col,
        alpha=0.65,
        lw=0.0,
        zorder=0,
    )

for f_bound in (0.17, 0.28, 0.34, 0.66, 0.72, 0.83):
    cn_b = blends.leibler_spinodal(f_bound)
    if cn_b < y_top:
        axes[1].plot([f_bound, f_bound], [cn_b, y_top], "--", color="#888888", lw=0.8, zorder=2)

axes[1].plot(f_map, spinodal_curve, "-", color=COLORS["crimson"], lw=1.9, label=r"RPA spinodal $(\chi N)_s(f)$")
axes[1].plot(0.5, chi_n_sym, "o", color=COLORS["indigo"], ms=5.2, zorder=4, label=r"exact ODT $(0.5,\ 10.495)$")
axes[1].text(0.50, 4.2, "disordered melt", ha="center", fontsize=8.0, color="#444444")
axes[1].text(0.50, 46.0, "LAM\n(schematic\nwindows)", ha="center", va="center", fontsize=7.5, color=COLORS["carmine"])
axes[1].text(0.31, 51.0, "GYR", ha="center", fontsize=7.0, color="#555555", rotation=90)
axes[1].text(0.69, 51.0, "GYR", ha="center", fontsize=7.0, color="#555555", rotation=90)
axes[1].text(0.225, 45.0, "HEX", ha="center", fontsize=7.4, color=COLORS["indigo"])
axes[1].text(0.775, 45.0, "HEX", ha="center", fontsize=7.4, color=COLORS["indigo"])
axes[1].text(0.136, 55.5, "BCC", ha="center", fontsize=6.8, color="#444444")
axes[1].text(0.864, 55.5, "BCC", ha="center", fontsize=6.8, color="#444444")
axes[1].set(
    xlabel=r"$A$-block volume fraction $f$",
    ylabel=r"segregation strength $\chi N$",
    xlim=(0.08, 0.92),
    ylim=(0.0, y_top),
)
axes[1].legend(loc="center", bbox_to_anchor=(0.55, 0.34), fontsize=6.3, handlelength=1.4)
panel_label(axes[1], "(b)", x=0.04, y=0.14)

show_figure(fig, "08_leibler_rpa_and_phase_map")

# %% [markdown]
# **Figure 8.1.** (a) Disordered-state RPA collective structure factor $S(q)/N = [F(x, 1/2) - 2\chi N]^{-1}$ of a symmetric diblock copolymer melt across $\chi N \in \{0, 5, 8, 9.5, 10.2\}$, illustrating the $q \to 0$ correlation hole $S(0) = 0$ and peak growth at $q^{\ast} R_g = 1.946$ as $\chi N$ approaches $(\chi N)_s = 10.495$. (b) Diblock phase diagram showing the exact mean-field Leibler RPA spinodal $(\chi N)_s(f)$ (solid crimson curve) and the exact symmetric mean-field ODT at $(f, \chi N) = (0.5, 10.495)$ (indigo marker), overlaid with strong-segregation schematic morphology composition windows (`BCC`, `HEX`, `GYR`, `LAM`) above $(\chi N)_s(f)$.
#
# ### How to Read Figure 8.1
# - **Verification Tiers:** Panel (a) and the solid spinodal locus $(\chi N)_s(f)$ in Panel (b) represent **Tier 1 — Independent Numerical Verification**, cross-checking our from-scratch generalized Debye evaluation and golden-section minimization against `polyphys.blends`. The vertical dashed composition dividers (`BCC` / `HEX` / `GYR` / `LAM` at $\min(f, 1 - f) \in \{0.17, 0.28, 0.34\}$ thresholds) represent a **Tier 4 — Kinematic / Asymptotic Schematic** summary of strong-segregation composition windows (`blends.morphology`); full self-consistent field theory curves these inter-morphology boundaries slightly with $\chi N$ (Matsen and Bates 1996).
# - **Figure 8.1(a):** Cool-to-warm curves evaluate Eq. (8.4) at $f = 0.5$. At $\chi N = 0$ (plum), a shallow maximum already appears near $q^{\ast} R_g = 1.946$ purely from single-chain connectivity; increasing $\chi N$ amplifies $S(q^{\ast})/N$ by more than an order of magnitude without shifting the mean-field peak wavevector $q^{\ast}$.
# - **Figure 8.1(b):** Reading vertically upward at fixed $f$ corresponds to cooling a UCST diblock melt where $\chi(T) = A + B/T$ with $B > 0$: a symmetric melt $(f = 0.50)$ enters the ordered lamellar phase at $\chi N = 10.495$, whereas a strongly asymmetric melt $(f = 0.15)$ remains disordered until $\chi N \approx 36.2$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Comparing a diblock melt against a binary homopolymer blend of matched block lengths clarifies how chain architecture reshapes both thermodynamics and scattering diagnostics:
# - **Cut the covalent junction and $q^{\ast}$ collapses to zero:** Severing every A–B bond turns an $f = 1/2$ diblock melt of length $N$ into an equimolar blend of homopolymers of lengths $N_A = N_B = N/2$. Its critical threshold drops from $(\chi N)_{\mathrm{ODT}} = 10.495$ to $\chi_c (N/2) = 2 \implies \chi_c N = 4.0$, and its Ornstein–Zernike scattering peak moves from $q^{\ast} = 1.946 / R_g$ to $q = 0$.
# - **Linear inverse-peak SAXS plots measure $\chi(T)$:** Because $N / S(q^{\ast}) = 2[(\chi N)_s(f) - \chi N]$ is affine in $\chi$, plotting measured $I^{-1}(q^{\ast}, T)$ against $T^{-1}$ in the disordered regime yields a straight line in mean-field theory; upward curvature near the transition diagnoses Brazovskii–Fredrickson–Helfand composition fluctuations at finite $\bar{N}$.
#
# > **Self-Check Question 1:** Why does $S(q) \to 0$ as $q \to 0$ for any monodisperse incompressible A–B diblock melt regardless of $\chi N < (\chi N)_s(f)$, whereas a binary $A$/$B$ homopolymer blend exhibits $S(0) > 0$ that diverges at the spinodal?
# >
# > *Answer:* In an incompressible binary mixture, $S(0)$ measures fluctuations of the $A$ volume fraction integrated over macroscopic subvolumes $V \gg R_g^3$. Every monodisperse diblock molecule contains the exact stoichiometric fraction $f$ of $A$ segments, so any subvolume much larger than $R_g$ that contains $M$ intact chains automatically contains $f M N$ segments of $A$ up to negligible boundary chains crossing $\partial V$ (whose variance scales with surface area rather than volume). Macroscopic composition variance per unit volume therefore vanishes identically, $S(0) = 0$. Homopolymer $A$ and $B$ chains diffuse independently across $\partial V$, allowing bulk concentration fluctuations at $q = 0$.
#
# > **Self-Check Question 2:** Why does a symmetric diblock's lamellar period scale as $d \propto N^{1/2}$ just above the ODT in weak segregation, yet cross over to $d \propto N^{2/3}\chi^{1/6}$ in strong segregation?
# >
# > *Answer:* Just above the ODT, composition varies gently as a nearly sinusoidal wave with diffuse interfaces spanning the entire domain, so chains retain unperturbed Gaussian random-walk statistics with $d \approx 2\pi / q^{\ast} \propto R_g \propto b N^{1/2}$. Deep in strong segregation, where $\chi N \gg 10$, $A$ and $B$ segregate into nearly pure domains separated by narrow interfaces of width $w = 2 b/\sqrt{6\chi} \ll d$. Enlarging $d$ reduces the total interfacial area per chain $\Sigma = 2 N v / d \propto N / d$ at the cost of stretching chains uniformly across $d / 2$ with elastic energy $\propto d^2 / (N b^2)$; balancing $N\chi^{1/2} / d$ against $d^2 / N$ gives $d^3 \propto N^2 \chi^{1/2}$, or $d \propto N^{2/3}\chi^{1/6}$.
#
# ## 6. Exercises
#
# 1. **Verify:** Prove from Eq. (8.4) that the inverse scattering peak obeys $N / S(q^{\ast}) = 2[(\chi N)_s(f) - \chi N]$, verify its linear slope $-2$ and zero-crossing $(\chi N)_s(f)$ numerically across $\chi N \in [1.0, 10.2]$ for both $f = 0.50$ and $f = 0.35$, and confirm the asymptotic limits $\lim_{x \to 0^+} x F(x, f) = 3 / [2 f^2(1 - f)^2]$ and $\lim_{x \to \infty} F(x, f) / x = 1 / [2 f(1 - f)]$ to within $10^{-3}$.
# 2. **Diagnose:** Evaluate $F(x, 0.5)$ across $x \in [10^{-8}, 10^{-1}]$ using a naive float64 implementation of $g_1(f, x) = 2(f x + e^{-f x} - 1)/x^2$ without a small-$x$ Taylor branch, and compare $x F(x, 0.5)$ against our guarded `leibler_F_manual(x, 0.5)` and the exact limit $24$. Identify the threshold $x$ below which relative error exceeds $1\%$ and explain why naive evaluation eventually returns negative or infinite denominators.
# 3. **Extend:** Minimize Semenov's strong-segregation lamellar free energy per chain Eq. (8.9) numerically via golden-section search across $N \in [100, 10000]$ at $\chi = 0.10$ and $b = 0.65\ \mathrm{nm}$. Verify that the minimized domain spacing $d_{\min}(N)$ matches the analytical formula Eq. (8.10) with prefactor $(32/\pi^2)^{1/3} 6^{-1/6} \approx 1.0980$ to within $10^{-6}$, confirm the fitted log–log exponent $2/3$ against weak-segregation $N^{1/2}$ (`blends.weak_segregation_period`), and determine the chain length $N$ above which strong-segregation stretching exceeds $d_{\mathrm{weak}}$.
#
# [Executed worked solutions](../../solutions/part2_solutions_blends/08_block_copolymers_and_leibler_rpa_solutions.ipynb) · [Notation](../../docs/notation.md)
