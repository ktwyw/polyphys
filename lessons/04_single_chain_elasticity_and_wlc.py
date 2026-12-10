# %% [markdown]
# # 04 · Single-Chain Entropic Elasticity: Freely Jointed and Worm-Like Chains
#
# **Track:** Part I — Chain Architecture, Statistics & Single-Molecule Elasticity · **Companion Reference:** Rubinstein and Colby (2003), §§2.6–2.7, §3.2; Marko and Siggia (1995); Bustamante et al. (1994)
#
# **Prerequisites:** Chapters 01–03, canonical partition functions, Legendre transforms, 1D bracketed root finding · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Optical tweezers, magnetic tweezers, and atomic force microscopes pull individual macromolecules across forces from femtonewtons to hundreds of piconewtons while tracking end-to-end extension $x$ with nanometer precision. At forces well below the thermal scale $k_B T / b$, every flexible polymer responds as a linear Hookean spring whose stiffness increases with absolute temperature $T$ because tension reduces conformational entropy rather than straining covalent bond lengths. Once $x$ approaches a substantial fraction of the contour length, however, the Gaussian spring law predicts extensions exceeding the physical backbone length and misses the distinct high-force stiffening laws of flexible synthetic chains versus semiflexible biopolymers such as double-stranded DNA.
#
# This chapter derives and implements the exact constant-force statistical mechanics of the freely jointed chain (FJC), compares bracketed numerical inversion of the Langevin function against the rational Cohen Padé approximation used in continuum elastomer mechanics, verifies the Legendre-transform Helmholtz stretching free energy against numerical work quadrature, and contrasts the FJC high-extension divergence $(1 - x/R_{\mathrm{max}})^{-1}$ against the steeper $(1 - x/L)^{-2}$ bending-fluctuation divergence of the Marko–Siggia worm-like chain (WLC) and the intermediate Pincus tension-blob regime of swollen real chains.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Derive the Gaussian entropic spring $f = 3 k_B T x / (N b^2)$, the exact FJC constant-force partition function $Z(f) = [(4\pi\sinh y)/y]^N$ and Langevin extension $x/(N b) = \mathcal{L}(y) = \coth y - 1/y$, the Legendre-transform Helmholtz free energy $\Delta F(x)$, the Marko–Siggia WLC interpolation formula showing why WLC tension diverges as $(1 - x/L)^{-2}$ rather than $(1 - x/R_{\mathrm{max}})^{-1}$, and the Pincus tension-blob scaling law $x \propto f^{1/\nu - 1}$.
# - **Algorithmic:** Implement cancellation-safe small-$y$ Langevin evaluation, asymptotic-bracketed bisection for $\mathcal{L}^{-1}(u)$ versus the Cohen Padé approximant $\mathcal{L}^{-1}_{\mathrm{Cohen}}(u) = u(3 - u^2)/(1 - u^2)$, slack-coordinate $s = 1 - x/L$ WLC force inversion, and high-order Gauss–Legendre work quadrature alongside `polyphys.single_chain` and `polyphys.real_chain`.
# - **Verification:** Quantify the peak relative error of the Cohen Padé approximant near $u \approx 0.80$, verify exact FJC Helmholtz free energy against numerical $\int_0^x f(x')\ dx'$ quadrature to machine precision, and verify the high-force $(1 - x/L) \propto f^{-1/2}$ WLC scaling regime for bacteriophage $\lambda$-DNA.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider an ideal polymer chain with one end anchored at the origin and the other subjected to a constant tensile force $\mathbf{f} = f\hat{\mathbf{x}}$ at absolute temperature $T$.
#
# **Step 1 — Gaussian entropic spring and thermal force scale.** From Chapter 01, the unperturbed Gaussian end-to-end vector distribution of an ideal chain of $N$ Kuhn segments of length $b$ and contour length $R_{\mathrm{max}} = N b$ is $P_0(\mathbf{R}) = [3/(2\pi N b^2)]^{3/2}\exp[-3 R^2 / (2 N b^2)]$. Because all bond orientations share equal internal energy, the conformational Helmholtz free energy relative to $x = 0$ is purely entropic, $\Delta F_{\mathrm{Gauss}}(x) = -T \Delta S(x) = -k_B T \ln[P_0(x, 0, 0)/P_0(0, 0, 0)] = 3 k_B T x^2 / (2 N b^2)$, yielding the linear entropic spring law
#
# $$f_{\mathrm{Gauss}}(x) = \frac{\partial \Delta F_{\mathrm{Gauss}}}{\partial x} = \frac{3 k_B T}{N b^2} x = 3\frac{k_B T}{b}\frac{x}{R_{\mathrm{max}}}, \qquad f_T \equiv \frac{k_B T}{b}. \tag{4.1}$$
#
# The characteristic thermal force $f_T = k_B T / b$ equals $4.14\ \mathrm{pN}$ for $b = 1\ \mathrm{nm}$ at $T = 300\ \mathrm{K}$ and represents the tension at which orientational work per Kuhn segment reaches $k_B T$. Equation (4.1) remains accurate only for fractional extensions $u = x / R_{\mathrm{max}} \ll 1$; at $f = 3 f_T$ it predicts $x = R_{\mathrm{max}}$, and for $f > 3 f_T$ it violates finite chain extensibility.
#
# **Step 2 — Exact FJC partition function, Langevin function, and Cohen Padé approximant.** For $N$ freely jointed rigid rods $\mathbf{r}_i$ of fixed length $\lvert\mathbf{r}_i\rvert = b$ under constant force $f\hat{\mathbf{x}}$, the mechanical potential energy is $U = -f\sum_{i=1}^N b\cos\theta_i$, where $\theta_i \in [0, \pi]$ is the polar angle of bond $i$ relative to $\hat{\mathbf{x}}$. Introducing the dimensionless force $y = f b / (k_B T)$, the constant-force canonical partition function factorizes across the $N$ independent bonds:
#
# $$Z(f) = \left[\int_0^{2\pi} d\varphi \int_0^\pi \sin\theta\ e^{y\cos\theta}\ d\theta\right]^N = \left[2\pi \frac{e^y - e^{-y}}{y}\right]^N = \left(\frac{4\pi \sinh y}{y}\right)^N, \qquad y = \frac{f b}{k_B T}. \tag{4.2}$$
#
# From the Gibbs-like free energy $G(f) = -k_B T \ln Z(f)$, the mean fractional extension $u = \langle x \rangle / (N b)$ follows by differentiation with respect to $f$:
#
# $$u = \frac{\langle x \rangle}{N b} = -\frac{1}{N b}\frac{\partial G}{\partial f} = \frac{d}{dy}\ln\left(\frac{\sinh y}{y}\right) = \coth y - \frac{1}{y} \equiv \mathcal{L}(y). \tag{4.3}$$
#
# Expanding Eq. (4.3) for $y \ll 1$ gives $\mathcal{L}(y) = y/3 - y^3/45 + O(y^5)$, recovering Eq. (4.1) to leading order. For strong tension $y \gg 1$, $\coth y = 1 + O(e^{-2y})$, so $1 - u \simeq 1/y$ and the FJC force diverges inversely with the remaining slack:
#
# $$f_{\mathrm{FJC}}(x) = \frac{k_B T}{b}\mathcal{L}^{-1}\left(\frac{x}{R_{\mathrm{max}}}\right) \simeq \frac{k_B T}{b}\frac{1}{1 - x/R_{\mathrm{max}}} \quad \text{as } \frac{x}{R_{\mathrm{max}}} \to 1^{-}. \tag{4.4}$$
#
# Because $\mathcal{L}^{-1}(u)$ has no elementary closed form, continuum rubber-elasticity models frequently employ the rational $[3/2]$ Padé approximation derived by Cohen (1991),
#
# $$\mathcal{L}^{-1}_{\mathrm{Cohen}}(u) = \frac{u(3 - u^2)}{1 - u^2}, \qquad \lvert u \rvert < 1, \tag{4.5}$$
#
# which matches the exact small-extension slope $3u$ as $u \to 0$ and the exact pole residue $(1 - u)^{-1}$ as $u \to 1^{-}$, incurring a bounded maximum relative error near $5\%$ around $u \approx 0.80$.
#
# **Step 3 — Legendre-transform FJC Helmholtz free energy.** Converting from controlled tension $f$ to controlled extension $x = u N b$ via the Legendre transform $\Delta F_{\mathrm{FJC}}(x) = [G(f) - G(0)] + f x$ with $\beta = \mathcal{L}^{-1}(u)$ yields the exact reversible work of stretching:
#
# $$\Delta F_{\mathrm{FJC}}(x) = \int_0^x f_{\mathrm{FJC}}(x')\ dx' = N k_B T \left[u\beta - \ln\left(\frac{\sinh\beta}{\beta}\right)\right], \qquad \beta = \mathcal{L}^{-1}\left(\frac{x}{N b}\right). \tag{4.6}$$
#
# Checking $\partial \Delta F_{\mathrm{FJC}}/\partial x$: since $\partial u/\partial x = 1/(N b)$ and $d\ln[(\sinh\beta)/\beta]/d\beta = \mathcal{L}(\beta) = u$, the $\partial\beta/\partial u$ chain-rule terms cancel identically, leaving $\partial \Delta F_{\mathrm{FJC}}/\partial x = (k_B T / b)\beta = f_{\mathrm{FJC}}(x)$.
#
# **Step 4 — Worm-like chain (WLC) and Marko–Siggia interpolation.** Semiflexible filaments such as double-stranded DNA possess a continuous bending modulus $\kappa_b = k_B T l_p$ parameterized by persistence length $l_p$ along contour length $L$. At low tension, a long WLC with $L \gg l_p$ behaves as an ideal coil with effective Kuhn length $b_{\mathrm{eff}} = 2 l_p$ and $N_{\mathrm{eff}} = L / (2 l_p)$, so $x/L \simeq \frac{2}{3} f l_p / (k_B T)$. At high tension $f \gg k_B T / l_p$, the tangent unit vector $\mathbf{t}(s) = (\mathbf{t}_{\perp}(s), t_x(s))$ undergoes small transverse thermal undulations $\lvert\mathbf{t}_{\perp}\rvert \ll 1$ with $t_x = \sqrt{1 - \lvert\mathbf{t}_{\perp}\rvert^2} \simeq 1 - \frac{1}{2}\lvert\mathbf{t}_{\perp}\rvert^2$. Equipartition across bending modes $q$ gives $\langle\lvert\mathbf{t}_{\perp}(q)\rvert^2\rangle = 2 k_B T / (\kappa_b q^2 + f)$, whose integral over $q \in (-\infty, \infty)$ yields $1 - x/L = \frac{1}{2}\langle\lvert\mathbf{t}_{\perp}\rvert^2\rangle = [k_B T / (4 f l_p)]^{1/2}$. Marko and Siggia (1995) connected both exact asymptotes via the interpolation formula
#
# $$\frac{f l_p}{k_B T} = \frac{1}{4(1 - x/L)^2} - \frac{1}{4} + \frac{x}{L} \quad \Longrightarrow \quad 1 - \frac{x}{L} \simeq \sqrt{\frac{k_B T}{4 f l_p}} \propto f^{-1/2} \quad \text{for } f \gg \frac{k_B T}{l_p}. \tag{4.7}$$
#
# Notice the physical difference in high-extension stiffening: the WLC tension diverges as $(1 - x/L)^{-2}$, which is strictly steeper than the FJC divergence $(1 - x/R_{\mathrm{max}})^{-1}$ in Eq. (4.4), because pulling out continuous short-wavelength bending modes requires progressively higher tension than aligning discrete hinged links. For bacteriophage $\lambda$-DNA studied by Bustamante et al. (1994) and Marko and Siggia (1995), $L = 16.4\ \mathrm{\mu m}$ and $l_p = 50\ \mathrm{nm}$, so $k_B T / l_p \approx 0.082\ \mathrm{pN}$ at $298\ \mathrm{K}$.
#
# **Step 5 — Pincus tension blobs for swollen real chains.** In a good solvent where excluded volume swells an unstretched chain to $R_F \simeq b N^\nu$ with $\nu \approx 0.588$, an intermediate tension $k_B T / R_F < f < k_B T / b$ partitions the macromolecule into a linear string of tension blobs of diameter $\xi_f = k_B T / f$. Inside each blob, thermal energy exceeds mechanical work so the subchain of $g_f \simeq (\xi_f / b)^{1/\nu}$ segments retains unperturbed self-avoiding statistics; above scale $\xi_f$, the $N / g_f$ blobs align parallel to $\mathbf{f}$, giving Pincus (1976) nonlinear scaling before finite extensibility sets in:
#
# $$x \simeq \frac{N}{g_f}\xi_f = N b \left(\frac{f b}{k_B T}\right)^{1/\nu - 1} \propto f^{0.701} \quad \Longleftrightarrow \quad f \propto x^{\nu/(1 - \nu)} \approx x^{1.43}. \tag{4.8}$$
#
# | Symbol | Physical Meaning | SI / Working Unit |
# |---|---|---|
# | $x, R_{\mathrm{max}}, L$ | Mean extension along force and contour length $N b$ or $L$ | $\mathrm{nm}$ or $\mathrm{\mu m}$ |
# | $u = x / R_{\mathrm{max}}$ | Dimensionless fractional chain extension $\lvert u \rvert < 1$ | Dimensionless |
# | $b, l_p$ | Kuhn segment length and WLC bending persistence length | $\mathrm{nm}$ |
# | $f, f_T = k_B T / b$ | Applied tensile force and monomer thermal force scale | $\mathrm{N}$ or $\mathrm{pN}$ |
# | $y = f b / (k_B T)$ | Dimensionless FJC segment orientational work | Dimensionless |
# | $\mathcal{L}(y), \mathcal{L}^{-1}(u)$ | Langevin function $\coth y - 1/y$ and exact numerical inverse | Dimensionless |
# | $\Delta F_{\mathrm{FJC}}(x)$ | Isothermal Helmholtz stretching free energy relative to $x = 0$ | $\mathrm{J}$ or $k_B T$ |
# | $\xi_f = k_B T / f$ | Pincus tension-blob correlation size in a good solvent | $\mathrm{nm}$ |
#
# ## 3. Inside the Algorithm
#
# Evaluating single-chain force–extension and free-energy relations across $0 \le u < 1$ exposes three floating-point hazards that must be guarded explicitly. Below we build transparent NumPy/Python implementations of $\mathcal{L}(y)$, asymptotic-bracketed bisection for $\mathcal{L}^{-1}(u)$, Legendre-transform Helmholtz free energy $\Delta F_{\mathrm{FJC}}(x)$ cross-checked against 64-point Gauss–Legendre work quadrature, and slack-variable WLC inversion, verifying each routine against `polyphys.single_chain` and `polyphys.real_chain`.
#
# > **Numerical Watch-Outs:**
# > - **Small-$y$ catastrophic cancellation in $\coth y - 1/y$:** As $y \to 0$, both $\coth y \simeq 1/y + y/3$ and $1/y$ diverge while their difference vanishes as $y/3$. Subtracting `1.0 / np.tanh(y) - 1.0 / y` directly at $y = 10^{-8}$ loses all 16 IEEE-754 digits; switching to the Taylor expansion $y/3 - y^3/45$ for $\lvert y \rvert < 10^{-4}$ guarantees full double precision down to $y = 0$.
# > - **Overflow in $\ln(\sinh\beta / \beta)$ at high FJC extension:** When $u = 1 - 10^{-4}$, $\beta = \mathcal{L}^{-1}(u) \approx 10^4$ overflows `math.sinh(beta)` above $\beta \approx 710$. Writing $\ln(\sinh\beta / \beta) = \beta - \ln(2\beta) + \ln(1 - e^{-2\beta})$ for $\beta > 50$ avoids overflow across the entire domain $u \in [0, 1)$.
# > - **Slack-coordinate WLC inversion near $x \to L$:** Solving Eq. (4.7) directly in $x/L \in [0, 1)$ loses precision when $1 - x/L < 10^{-10}$ because `1.0 - frac` rounds toward zero. Parameterizing the root search directly in the slack variable $s = 1 - x/L \in (0, 1]$ via $1/(4 s^2) + 3/4 - s = f l_p / (k_B T)$ keeps relative accuracy uniform at arbitrarily large forces.

# %%
import math
from polyphys.constants import FLORY_EXPONENT_GOOD, K_B
from polyphys.real_chain import pincus_extension, tension_blob_size
from polyphys.single_chain import (
    fjc_extension,
    fjc_force,
    fjc_free_energy,
    inverse_langevin,
    inverse_langevin_cohen,
    thermal_force_scale,
    wlc_extension,
    wlc_high_force_extension,
)


def langevin_safe(y: float) -> float:
    if abs(y) < 1.0e-4:
        return y / 3.0 - (y**3) / 45.0
    return 1.0 / math.tanh(y) - 1.0 / y


def inv_langevin_bisect(u: float, tol: float = 1.0e-13) -> float:
    if u == 0.0:
        return 0.0
    sgn, au = (1.0 if u > 0.0 else -1.0), abs(u)
    lo, hi = (max(1.0, 0.5 / (1.0 - au)), 1.5 / (1.0 - au)) if au > 0.9 else (1.0e-14, 10.0)
    while langevin_safe(lo) > au:
        lo *= 0.5
    while langevin_safe(hi) < au:
        hi *= 2.0
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol * max(1.0, mid):
            return sgn * mid
        if langevin_safe(mid) < au:
            lo = mid
        else:
            hi = mid
    return sgn * 0.5 * (lo + hi)


def fjc_helmholtz_legendre(x_nm: float, N: float, b_nm: float, T: float) -> float:
    u = x_nm / (N * b_nm)
    if u == 0.0:
        return 0.0
    beta = inv_langevin_bisect(u)
    if beta < 1.0e-4:
        log_sinh_over_b = (beta**2) / 6.0 - (beta**4) / 180.0
    elif beta > 50.0:
        log_sinh_over_b = beta - math.log(2.0 * beta)
    else:
        log_sinh_over_b = math.log(math.sinh(beta) / beta)
    return N * K_B * T * (u * beta - log_sinh_over_b)


# 1. Verify exact inverse Langevin vs library and quantify Cohen Pade approximation error
u_grid = np.linspace(0.01, 0.995, 400)
beta_num = np.array([inv_langevin_bisect(float(u)) for u in u_grid])
beta_lib = np.array([inverse_langevin(float(u)) for u in u_grid])
beta_cohen = np.array([inverse_langevin_cohen(float(u)) for u in u_grid])
assert np.allclose(beta_num, beta_lib, rtol=1.0e-12, atol=1.0e-12)

cohen_rel_err = beta_cohen / beta_lib - 1.0
idx_worst = int(np.argmax(np.abs(cohen_rel_err)))
u_worst, max_cohen_err = float(u_grid[idx_worst]), float(abs(cohen_rel_err[idx_worst]))
assert 0.048 < max_cohen_err < 0.051 and 0.78 < u_worst < 0.82

# 2. Verify Legendre-transform FJC Helmholtz free energy vs 64-point Gauss-Legendre quadrature
N_fjc, b_fjc, T_ref = 100.0, 1.0, 300.0
gl_nodes, gl_weights = np.polynomial.legendre.leggauss(64)
u_checks = np.array([0.05, 0.25, 0.50, 0.75, 0.90, 0.97])
dF_legendre, dF_lib, dF_quad = [], [], []
for u_val in u_checks:
    x_target = float(u_val * N_fjc * b_fjc)
    dF_legendre.append(fjc_helmholtz_legendre(x_target, N_fjc, b_fjc, T_ref))
    dF_lib.append(fjc_free_energy(x_target, N_fjc, b_fjc, T_ref))
    pts = 0.5 * x_target * (gl_nodes + 1.0)
    forces_pts = np.array([fjc_force(float(xp), N_fjc, b_fjc, T_ref) for xp in pts])
    work_j = float(0.5 * x_target * 1.0e-9 * np.sum(gl_weights * forces_pts))
    dF_quad.append(work_j)

dF_legendre = np.array(dF_legendre)
dF_lib = np.array(dF_lib)
dF_quad = np.array(dF_quad)
rel_l2_quad = float(np.linalg.norm(dF_legendre - dF_quad) / np.linalg.norm(dF_legendre))
assert np.allclose(dF_legendre, dF_lib, rtol=1.0e-12)
assert rel_l2_quad < 1.0e-12

# 3. Verify Pincus tension-blob scaling exponent 1/nu - 1 in good solvent
f_pincus = np.geomspace(0.05e-12, 1.0e-12, 25)
x_pincus = np.array([pincus_extension(2000.0, 1.0, float(f_val), T_ref) for f_val in f_pincus])
pincus_slope = float(np.polyfit(np.log(f_pincus), np.log(x_pincus), 1)[0])
assert np.isclose(pincus_slope, 1.0 / FLORY_EXPONENT_GOOD - 1.0, rtol=1.0e-12)
assert np.isclose(tension_blob_size(1.0e-12, T_ref), K_B * T_ref / 1.0e-12 * 1.0e9, rtol=1.0e-12)

print(
    f"Thermal scale k_B T / b (b = 1 nm, 300 K) = {thermal_force_scale(1.0, T_ref) * 1.0e12:.3f} pN | "
    f"Cohen max relative error = {100.0 * max_cohen_err:.2f}% at u = {u_worst:.2f} | "
    f"FJC Helmholtz vs quadrature rel L2 error = {rel_l2_quad:.2e} | "
    f"Pincus exponent = {pincus_slope:.4f}"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 4.1(a) compares dimensionless force $f b / (k_B T)$ versus fractional extension $x / R_{\mathrm{max}}$ across the Gaussian spring, exact FJC, Cohen Padé approximant, and a Kuhn-matched Marko–Siggia WLC with $b = 2 l_p$ so all four models share the identical low-force linear stiffness $f b / (k_B T) \simeq 3 x / R_{\mathrm{max}}$. Above the thermal scale $f = k_B T / b$, finite extensibility causes both FJC and WLC tensions to bend sharply upward, with WLC $(1 - u)^{-2}$ stiffening rising far above FJC $(1 - u)^{-1}$ for $u > 0.5$. Figure 4.1(b) models optical-tweezers stretching of bacteriophage $\lambda$-DNA with $L = 16.4\ \mathrm{\mu m}$ and $l_p = 50\ \mathrm{nm}$ at $T = 298\ \mathrm{K}$, verifying that the remaining fractional slack $1 - x/L$ collapses onto the high-force bending-fluctuation law $[k_B T / (4 f l_p)]^{1/2} \propto f^{-1/2}$ rather than the FJC $f^{-1}$ decay.

# %%
u_plot = np.linspace(0.0, 0.94, 240)
fb_gauss = 3.0 * u_plot
fb_fjc = np.array([0.0 if u == 0.0 else inverse_langevin(float(u)) for u in u_plot])
fb_cohen = np.array([0.0 if u == 0.0 else inverse_langevin_cohen(float(u)) for u in u_plot])
# WLC matched to the same low-force Kuhn length b = 2 l_p => f b / (k_B T) = 2 * (f l_p / k_B T)
fb_wlc_matched = 2.0 * (0.25 / ((1.0 - u_plot) ** 2) - 0.25 + u_plot)

L_dna_nm, lp_dna_nm, T_dna = 16400.0, 50.0, 298.0
f_dna_pn = np.geomspace(1.0e-2, 1.0e2, 200)
f_dna_n = f_dna_pn * 1.0e-12
slack_wlc = np.array([1.0 - wlc_extension(float(f_n), L_dna_nm, lp_dna_nm, T_dna) / L_dna_nm for f_n in f_dna_n])
slack_wlc_asymp = np.array(
    [1.0 - wlc_high_force_extension(float(f_n), L_dna_nm, lp_dna_nm, T_dna) / L_dna_nm for f_n in f_dna_n]
)
slack_fjc_matched = np.array(
    [1.0 - fjc_extension(float(f_n), L_dna_nm / (2.0 * lp_dna_nm), 2.0 * lp_dna_nm, T_dna) / L_dna_nm for f_n in f_dna_n]
)

high_mask = f_dna_pn >= 5.0
high_force_slope = float(np.polyfit(np.log(f_dna_pn[high_mask]), np.log(slack_wlc[high_mask]), 1)[0])
rel_l2_high_asymp = float(
    np.linalg.norm(slack_wlc[f_dna_pn >= 10.0] - slack_wlc_asymp[f_dna_pn >= 10.0])
    / np.linalg.norm(slack_wlc[f_dna_pn >= 10.0])
)
assert -0.525 < high_force_slope < -0.495
assert rel_l2_high_asymp < 0.03
print(
    f"lambda-DNA high-force slack slope (f >= 5 pN) = {high_force_slope:.3f} | "
    f"Rel L2 gap vs [k_B T / (4 f l_p)]^(1/2) above 10 pN = {rel_l2_high_asymp:.3f}"
)

fig, axes = figure(1, 2)

axes[0].axhline(1.0, color="#888888", ls=":", lw=0.9)
axes[0].text(0.03, 2.45, r"thermal scale $f = k_B T / b$", fontsize=7.8, color="#555555")
axes[0].plot(u_plot, fb_wlc_matched, "-", color=COLORS["crimson"], lw=1.8, label=r"WLC, $b = 2 l_p$")
axes[0].plot(u_plot, fb_fjc, "-", color=COLORS["cobalt"], lw=1.8, label=r"exact FJC, $\mathcal{L}^{-1}(u)$")
axes[0].plot(u_plot, fb_cohen, "--", color=COLORS["cerulean"], lw=1.5, label="Cohen Padé")
axes[0].plot(u_plot, fb_gauss, "-.", color=COLORS["plum"], lw=1.4, label=r"Gaussian $3u$")
axes[0].set(
    xlabel=r"fractional extension $u = x / R_{\mathrm{max}}$",
    ylabel=r"dimensionless force $f b / (k_B T)$",
    xlim=(0.0, 0.95),
    ylim=(0.0, 26.0),
)
axes[0].legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), fontsize=7.8)
panel_label(axes[0], "(a)", x=0.03, y=0.96)

f_char_pn = thermal_force_scale(lp_dna_nm, T_dna) * 1.0e12
axes[1].axvline(f_char_pn, color="#888888", ls=":", lw=0.9)
axes[1].text(f_char_pn * 1.22, 0.72, r"$k_B T / l_p$", fontsize=7.8, color="#555555")
axes[1].loglog(f_dna_pn, slack_wlc, "-", color=COLORS["crimson"], lw=1.8, label=r"$\lambda$-DNA WLC")
axes[1].loglog(f_dna_pn, slack_wlc_asymp, "--", color=COLORS["coral"], lw=1.4, label=r"$[k_B T / (4 f l_p)]^{1/2}$")
axes[1].loglog(f_dna_pn, slack_fjc_matched, "-.", color=COLORS["cobalt"], lw=1.5, label=r"FJC, $b = 2 l_p$")
slope_triangle(axes[1], 6.0, 0.048, -0.5, width_decades=0.65, label=r"$-1/2$")
axes[1].set(
    xlabel=r"tensile force $f$ (pN)",
    ylabel=r"remaining slack $1 - x / L$",
    xlim=(1.0e-2, 1.0e2),
    ylim=(6.0e-3, 1.3),
)
axes[1].legend(loc="lower left", fontsize=7.8)
panel_label(axes[1], "(b)", x=0.86, y=0.95)

show_figure(fig, "04_single_chain_elasticity")

# %% [markdown]
# **Figure 4.1.** (a) Dimensionless force–extension curves $f b / (k_B T)$ versus fractional extension $u = x / R_{\mathrm{max}}$ comparing the linear Gaussian spring $3u$, the exact freely jointed chain $\mathcal{L}^{-1}(u)$, the rational Cohen Padé approximant $u(3 - u^2)/(1 - u^2)$, and the Kuhn-matched Marko–Siggia worm-like chain with $b = 2 l_p$. (b) Double-logarithmic slack curve $1 - x/L$ versus tensile force $f$ for bacteriophage $\lambda$-DNA with $L = 16.4\ \mathrm{\mu m}$ and $l_p = 50\ \mathrm{nm}$ at $T = 298\ \mathrm{K}$, demonstrating the WLC bending-fluctuation scaling $1 - x/L \propto f^{-1/2}$ above $k_B T / l_p \approx 0.082\ \mathrm{pN}$ in contrast to the steeper $f^{-1}$ slack decay of an equivalent low-force FJC.
#
# ### How to Read Figure 4.1
# - **Panel (a) model hierarchy (Tier 1 — Independent Numerical Verification):** All four curves share the initial tangent $3u$ below $f = k_B T / b$. The Cohen Padé dashed curve tracks exact numerical bisection of Eq. (4.3) closely across the entire nonlinear rise, whereas the WLC solid crimson curve diverges as $(1 - u)^{-2}$, exceeding the FJC $(1 - u)^{-1}$ force by more than threefold once $u > 0.85$.
# - **Panel (b) $\lambda$-DNA high-tension asymptotics (Tier 1 — Independent Numerical Verification):** Plotting fractional slack $1 - x/L$ isolated in the slack solver `wlc_extension` eliminates near-unity rounding and reveals why $1 - x/L \propto f^{-1/2}$ means a semiflexible filament approaches full extension much more slowly with force than an FJC where $1 - x/L \propto f^{-1}$: reaching $x/L = 0.99$ on $\lambda$-DNA requires roughly $205\ \mathrm{pN}$ (above the experimental $\approx 65\ \mathrm{pN}$ B-to-S overstretching transition of real dsDNA), whereas a Kuhn-matched FJC reaches $0.99$ near $4.1\ \mathrm{pN}$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Single-chain statistical mechanics clarifies two counterintuitive thermo-mechanical phenomena encountered across elastomer and biopolymer physics:
#
# 1. **Gough–Joule thermoelastic heating and contraction:** Because an ideal FJC or constant-$l_p$ WLC stores zero potential energy in bond stretching, its force at fixed extension scales linearly with absolute temperature, $f(x, T) \propto T$. Consequently, heating a chain held at fixed extension increases tension, while heating a chain supporting a dead-weight constant force $f$ decreases $y = f b / (k_B T)$ and causes the chain to contract with $(\partial x / \partial T)_f < 0$.
# 2. **Discrete hinged links versus continuous bending undulations:** Matching $b = 2 l_p$ guarantees identical mean-square size $\langle R^2 \rangle_0 = 2 l_p L$ and identical linear spring constant $3 k_B T / (2 l_p L)$ at low force, yet high tension probes sub-persistence-length fluctuations where a hinged FJC lacks bending modes of wavelength $\lambda < l_p$.
#
# > **Self-Check Question 1:** Why does the Marko–Siggia WLC force diverge as $(1 - x/L)^{-2}$ near full extension whereas the FJC force diverges only as $(1 - x/R_{\mathrm{max}})^{-1}$?
# >
# > *Answer:* In an FJC of $N$ rigid hinged rods, each rod has two angular degrees of freedom whose transverse fluctuations scale as $\langle\theta^2\rangle \sim k_B T / (f b)$, so $1 - \langle\cos\theta\rangle \simeq \frac{1}{2}\langle\theta^2\rangle \propto f^{-1}$ and $f \propto (1 - x/R_{\mathrm{max}})^{-1}$. In a continuous WLC, tension $f$ suppresses transverse bending modes only down to the correlation length $\xi_{\mathrm{bend}} = \sqrt{\kappa_b / f} \propto f^{-1/2}$; shorter wavelengths remain thermally excited, integrating to $1 - x/L \sim k_B T / (f \xi_{\mathrm{bend}}) \propto f^{-1/2}$, which inverts to $f \propto (1 - x/L)^{-2}$.
#
# > **Self-Check Question 2:** Under what force window does a chain in a good solvent obey the nonlinear Pincus law $x \propto f^{1/\nu - 1}$ in Eq. (4.8), and what happens outside both ends of that window?
# >
# > *Answer:* Pincus scaling holds when the tension-blob size $\xi_f = k_B T / f$ satisfies $b \ll \xi_f \ll R_F$, corresponding to $k_B T / R_F \ll f \ll k_B T / b$. For weaker forces $f \ll k_B T / R_F$, the tension blob exceeds the entire swollen coil so $\xi_f > R_F$ and linear response $x \sim f R_F^2 / (k_B T) \propto f^1$ is recovered. For stronger forces $f \gtrsim k_B T / b$, $\xi_f$ shrinks to a single Kuhn monomer so excluded-volume interactions are completely pulled out, crossing over to ideal FJC/WLC finite-extensibility behavior.
#
# ## 6. Exercises
#
# 1. **Verify:** For an ideal FJC with $N = 100$ and $b = 1.0\ \mathrm{nm}$ held at fixed fractional extension $u = 0.60$, evaluate the energetic force component $f_e = f - T(\partial f / \partial T)_x$ numerically across $T \in [280, 360]\ \mathrm{K}$ using central differences, and verify the Gough–Joule thermal expansion coefficient $\alpha_f = (1/x)(\partial x / \partial T)_f$ at dead-load forces $f = 0.05\ \mathrm{pN}$ in the linear regime where $\alpha_f \to -1/T$ and $f = 5.0\ \mathrm{pN}$ in the nonlinear regime.
# 2. **Diagnose:** Evaluate the unguarded expression `1.0 / np.tanh(y) - 1.0 / y` versus `langevin` across `y = np.geomspace(1.0e-9, 1.0e-1, 41)` and measure the digit loss against the four-term series $y/3 - y^3/45 + 2 y^5/945 - y^7/4725$; then compare the two-term Taylor inverse $3u + \frac{9}{5}u^3$ against Cohen's Padé formula Eq. (4.5) across $u \in [0.02, 0.98]$.
# 3. **Extend:** Compute the isothermal reversible work $W(u) / (k_B T)$ required to stretch bacteriophage $\lambda$-DNA with $L = 16.4\ \mathrm{\mu m}$, $l_p = 50\ \mathrm{nm}$, and $T = 298\ \mathrm{K}$ across $u = x/L \in [0.05, 0.98]$ by deriving the exact closed-form integral of Eq. (4.7) and verifying it against 64-point Gauss–Legendre numerical quadrature of `wlc_force`.
#
# [Executed worked solutions](../../solutions/part1_chains_elasticity/04_single_chain_elasticity_and_wlc_solutions.ipynb) · [Notation](../../docs/notation.md)
