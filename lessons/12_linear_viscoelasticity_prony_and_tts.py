# %% [markdown]
# # 12 · Linear Viscoelasticity, Passive Prony Inversion, and Time–Temperature Superposition
#
# **Track:** Part III — Networks, Chain Dynamics & Viscoelastic Rheology · **Estimated Study Time:** 60–75 minutes
#
# **Companion Reference:** Ferry (1980), Chs. 3, 11; Rubinstein and Colby (2003), §§7.7–7.8; Lawson and Hanson (1974); Williams, Landel, and Ferry (1955)
#
# **Prerequisites:** Chapters 09–11 (Rubber Elasticity, Rouse and Zimm Chain Dynamics, Reptation and Tube Theory)
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Chapters 10 and 11 established how thermal chain motion generates broad hierarchies of relaxation times: $\tau_p = \tau_R / p^2$ for unentangled Rouse modes and $\tau_{\mathrm{rep}} / p^2$ for odd tube-escape modes in entangled melts. In experimental rheometry and finite-element stress analysis, however, we rarely observe individual molecular eigenmodes directly. Instead, instruments measure macroscopic dynamic moduli $G'(\omega)$ and $G''(\omega)$ over three to four decades of angular frequency at several temperatures, or record a step-strain relaxation modulus $G(t)$ corrupted by transducer noise.
#
# Turning those measurements into predictive constitutive calculations requires solving three coupled mathematical problems without violating thermodynamics:
# 1. **Passive spectral inversion:** Representing $G(t)$ as a discrete Generalized Maxwell (Prony) series $G_e + \sum_i G_i \exp(-t/\tau_i)$ discretizes a first-kind Fredholm integral equation (inverse Laplace transform). Unconstrained least-squares regression produces alternating negative weights $G_i < 0$ that violate the second law of thermodynamics, whereas post-hoc clipping of negative modes destroys fit accuracy and viscoelastic moments. Enforcing $G_i \ge 0$ directly during optimization requires active-set non-negative least squares (Lawson–Hanson NNLS).
# 2. **Multi-decade hereditary quadrature:** Evaluating the Boltzmann superposition integral $\sigma(t) = \int_{-\infty}^t G(t - t')\dot{\gamma}(t')\ dt'$ across modes spanning six or more decades fails under naive uniform time stepping; mode-by-mode active-memory windowing eliminates fast-mode aliasing at machine precision.
# 3. **Time–temperature superposition (TTS):** Combining entropic modulus scaling $b_T = \rho_{\mathrm{ref}} T_{\mathrm{ref}} / (\rho T)$ with horizontal Williams–Landel–Ferry (WLF) frequency shifting $a_T(T)$ collapses narrow isothermal sweeps into a ten-decade master curve from which plateau modulus $G_N^0$, entanglement molar mass $M_e$, and zero-shear viscosity $\eta_0$ can be extracted.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Derive dynamic responses of Maxwell, Kelvin–Voigt, and Zener elements including the geometric-mean loss-tangent peak $\omega_{\mathrm{peak}} = (\tau\ \tau_{\mathrm{ret}})^{-1/2}$, prove the Kramers–Kronig log-frequency loss-area identity, state the Karush–Kuhn–Tucker (KKT) passivity conditions for Prony inversion, and formulate $b_T$-reduced WLF time–temperature superposition.
# - **Algorithmic:** Implement active-set Householder-QR Lawson–Hanson NNLS transparently in NumPy alongside `polyphys.solvers.nnls` and `fit_prony`, evaluate mode-windowed Boltzmann superposition `stress_history`, and align multi-isotherm sweeps onto a master curve via pairwise log-modulus overlap minimization.
# - **Verification:** Verify Zener peak identities, Kramers–Kronig quadrature convergence, and multi-decade Boltzmann startup/step-reversal integrals against exact analytical formulas (Tier 1), and quantify synthetic Prony spectrum and WLF parameter recovery under controlled Gaussian noise (Tier 2).
#
# ---
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# ### 2.1 Mechanical Prototypes: Maxwell, Kelvin–Voigt, and the Zener Solid
#
# Small-strain shear rheometry probes linear viscoelasticity whenever the Weissenberg number $\mathrm{Wi} = \tau_{\max}\dot{\gamma} \ll 1$ or the oscillatory strain amplitude satisfies $\gamma_0 \ll 1$. Three canonical spring-dashpot topologies clarify how elastic storage and viscous dissipation couple:
# - **Maxwell liquid** — hookean spring $G$ in series with Newtonian dashpot $\eta = G\tau$: step strain decays exponentially as $G(t) = G\exp(-t/\tau)$, creep grows unboundedly as $J(t) = 1/G + t/\eta$, and oscillatory shear $\gamma(t) = \gamma_0\sin(\omega t)$ yields storage modulus $G'(\omega) = G(\omega\tau)^2 / [1 + (\omega\tau)^2]$ and loss modulus $G''(\omega) = G\omega\tau / [1 + (\omega\tau)^2]$ crossing at $\omega_c = 1/\tau$.
# - **Kelvin–Voigt solid** — spring $G$ in parallel with dashpot $\eta$: step stress produces retarded creep $J(t) = [1 - \exp(-t/\tau_{\mathrm{ret}})]/G$ governed by retardation time $\tau_{\mathrm{ret}} = \eta/G$, with $G'(\omega) = G$ and $G''(\omega) = \eta\omega$.
# - **Zener standard linear solid** — equilibrium spring $G_e > 0$ in parallel with a Maxwell arm of parameters $G_1$ and $\tau$: step strain relaxes from instantaneous glassy modulus $G_0 = G_e + G_1$ to equilibrium rubbery modulus $G_e$ via $G(t) = G_e + G_1\exp(-t/\tau)$. Under constant stress $\sigma_0$, Laplace inversion of $\hat{J}(s) = [s\hat{G}(s)]^{-1}$ yields retarded creep $J(t) = G_e^{-1} - (G_e^{-1} - G_0^{-1})\exp(-t/\tau_{\mathrm{ret}})$ with creep retardation time $\tau_{\mathrm{ret}} = \tau(G_e + G_1)/G_e > \tau$. Writing $x = \omega\tau$, the Zener loss tangent satisfies
#
# $$\tan\delta(\omega) = \frac{G''(\omega)}{G'(\omega)} = \frac{G_1 x}{G_e + (G_e + G_1)x^2}, \qquad \omega_{\mathrm{peak}} = \frac{1}{\tau}\sqrt{\frac{G_e}{G_e + G_1}} = \frac{1}{\sqrt{\tau\ \tau_{\mathrm{ret}}}}. \tag{12.1}$$
#
# While $G''(\omega)$ itself peaks at $\omega = 1/\tau$, dividing by the rising storage modulus shifts the $\tan\delta$ peak downward to the exact geometric mean of the stress-relaxation rate $1/\tau$ and creep-retardation rate $1/\tau_{\mathrm{ret}}$.
#
# ### 2.2 Generalized Maxwell Spectra, Passivity, and the Kramers–Kronig Loss-Area Rule
#
# Placing $M$ Maxwell arms $(G_i, \tau_i)$ in parallel with an optional network modulus $G_e \ge 0$ defines the **Generalized Maxwell** or **Prony series** representation:
#
# $$G(t) = G_e + \sum_{i=1}^{M} G_i \exp\left(-\frac{t}{\tau_i}\right), \qquad G'(\omega) = G_e + \sum_{i=1}^{M} \frac{G_i(\omega\tau_i)^2}{1 + (\omega\tau_i)^2}, \qquad G''(\omega) = \sum_{i=1}^{M} \frac{G_i\omega\tau_i}{1 + (\omega\tau_i)^2}. \tag{12.2}$$
#
# Under sinusoidal strain $\gamma(t) = \gamma_0\sin(\omega t)$, the cycle-averaged mechanical power dissipated as heat per unit volume is $\bar{\mathcal{P}} = \frac{1}{2}\gamma_0^2 \omega G''(\omega)$. Thermodynamic passivity requires $\bar{\mathcal{P}} \ge 0$ across all frequencies and arbitrary small-strain histories, which is guaranteed when $G_e \ge 0$ and every mode weight satisfies $G_i \ge 0$.
#
# For an uncrosslinked viscoelastic liquid where $G_e = 0$, time moments of $G(t)$ determine terminal flow and recoverable compliance directly from the Prony pairs:
#
# $$\eta_0 = \int_0^{\infty} G(t)\ dt = \sum_{i=1}^{M} G_i\tau_i, \qquad J_e^0 = \frac{1}{\eta_0^2}\int_0^{\infty} t\ G(t)\ dt = \frac{\sum_{i=1}^{M} G_i\tau_i^2}{\left(\sum_{i=1}^{M} G_i\tau_i\right)^2}, \qquad \tau_w = \eta_0 J_e^0 = \frac{\sum_{i=1}^{M} G_i\tau_i^2}{\sum_{i=1}^{M} G_i\tau_i}. \tag{12.3}$$
#
# Furthermore, integrating each mode's loss curve over logarithmic frequency via the substitution $u = \omega\tau_i$ with $d\ln\omega = du / u$ yields $\int_0^{\infty} [u / (1 + u^2)](du/u) = \int_0^{\infty} (1 + u^2)^{-1}\ du = \pi / 2$. Summing over all $M$ modes establishes the exact Kramers–Kronig log-loss area identity:
#
# $$\frac{2}{\pi}\int_{-\infty}^{\infty} G''(\omega)\ d\ln\omega = \sum_{i=1}^{M} G_i = G(0) - G_e. \tag{12.4}$$
#
# ### 2.3 Ill-Posed Prony Inversion and Active-Set Lawson–Hanson NNLS
#
# Suppose relaxation observations $b_k = G_{\mathrm{obs}}(t_k) - G_e$ are sampled at times $t_1 < \dots < t_N$, and we fix a logarithmic grid of candidate relaxation times $\tau_1 < \dots < \tau_M$. Defining design-matrix entries $A_{kj} = \exp(-t_k/\tau_j)$ turns Prony fitting into a linear problem $\mathbf{A}\mathbf{g} \approx \mathbf{b}$. Because real exponentials decay smoothly without orthogonality, closely spaced modes (for example, two or more modes per decade) produce nearly collinear columns in $\mathbf{A}$ with large Euclidean condition number $\kappa_2(\mathbf{A})$.
#
# Unconstrained ordinary least squares (OLS), $\hat{\mathbf{g}}^{\mathrm{OLS}} = \arg\min_{\mathbf{g}} \lVert\mathbf{A}\mathbf{g} - \mathbf{b}\rVert_2^2$, projects measurement noise along tiny singular values of $\mathbf{A}$, generating large alternating positive and negative amplitudes $\hat{g}_j^{\mathrm{OLS}} < 0$. Post-hoc clipping $\tilde{g}_j = \max(0, \hat{g}_j^{\mathrm{OLS}})$ is mathematically inconsistent: zeroing negative modes without re-adjusting their positive neighbors inflates $\mathbf{A}\tilde{\mathbf{g}}$ above the data and biases $\sum_j g_j$ and $\eta_0$. Instead, **Lawson–Hanson active-set NNLS** solves the convex constrained optimization problem directly:
#
# $$\min_{\mathbf{g} \ge \mathbf{0}} \frac{1}{2}\left(\lVert\mathbf{A}\mathbf{g} - \mathbf{b}\rVert_2^2 + \lambda\lVert\mathbf{g}\rVert_2^2\right) \iff \mathbf{g} \ge \mathbf{0}, \quad \mathbf{w} = \mathbf{A}^{\mathsf{T}}(\mathbf{b} - \mathbf{A}\mathbf{g}) - \lambda\mathbf{g} \le \mathbf{0}, \quad g_j w_j = 0, \tag{12.5}$$
#
# where $\lambda \ge 0$ is an optional Tikhonov ridge penalty (`l2_penalty`). At convergence, all passive modes with $g_j > 0$ have zero reduced gradient $w_j = 0$ and are solved via Householder QR, while all active modes pinned at the boundary $g_j = 0$ have non-positive gradient $w_j \le 0$.
#
# ### 2.4 Mode-Windowed Boltzmann Superposition and Time–Temperature Superposition
#
# By linearity and time-translation invariance, every infinitesimal past strain increment $d\gamma(t') = \dot{\gamma}(t')\ dt'$ relaxes independently according to $G(t - t')$:
#
# $$\sigma(t) = G_e \gamma(t) + \sum_{i=1}^{M} G_i \int_{0}^{t} \exp\left(-\frac{t - t'}{\tau_i}\right)\dot{\gamma}(t')\ dt' \qquad \text{for } \gamma(t \le 0) = 0. \tag{12.6}$$
#
# When a polymer spectrum spans $\tau_{\min} = 10^{-4}\ \mathrm{s}$ to $\tau_{\max} = 10^2\ \mathrm{s}$, evaluating Eq. (12.6) at $t = 30\ \mathrm{s}$ on a single global quadrature grid $[0, t]$ misses the narrow boundary layer $[t - 5\tau_{\min}, t]$ where fast modes contribute. Because $\exp(-36) \approx 2.32 \times 10^{-16}$ lies below IEEE-754 double-precision unit roundoff, restricting each mode's composite Simpson quadrature to its active memory window $[a_i, t]$ with $a_i = \max(0, t - 36\tau_i)$ and at least $40$ subintervals per $\tau_i$ achieves machine-precision accuracy across arbitrarily wide spectra at $O(M)$ cost.
#
# Finally, in a **thermorheologically simple** melt above $T_g$, temperature alters monomeric friction $\zeta(T)$ identically for every Rouse and reptation mode while entropic modulus scales proportionally to $\rho(T) T$. Defining vertical reduction factor $b_T$ and horizontal WLF shift factor $a_T$ relative to $T_{\mathrm{ref}}$ collapses all isothermal dynamic sweeps onto a single master curve:
#
# $$b_T = \frac{\rho_{\mathrm{ref}} T_{\mathrm{ref}}}{\rho(T) T}, \qquad \log_{10} a_T = -\frac{C_1(T - T_{\mathrm{ref}})}{C_2 + (T - T_{\mathrm{ref}})}, \qquad b_T G'(\omega; T) = G'(\omega a_T; T_{\mathrm{ref}}), \quad b_T G''(\omega; T) = G''(\omega a_T; T_{\mathrm{ref}}). \tag{12.7}$$
#
# ### 2.5 Notation & SI Units Table
#
# | Symbol | Physical Meaning | SI Unit |
# |---|---|---|
# | $G(t)$, $J(t)$ | Shear stress-relaxation modulus and creep compliance | $\mathrm{Pa}$, $\mathrm{Pa^{-1}}$ |
# | $G'(\omega)$, $G''(\omega)$, $\tan\delta$ | Storage modulus, loss modulus, and loss tangent $G''/G'$ | $\mathrm{Pa}$, $\mathrm{Pa}$, Dimensionless |
# | $\lvert\eta^{\ast}(\omega)\rvert$, $\eta_0$, $J_e^0$ | Complex viscosity magnitude, zero-shear viscosity, and steady-state compliance | $\mathrm{Pa\ s}$, $\mathrm{Pa\ s}$, $\mathrm{Pa^{-1}}$ |
# | $(G_i, \tau_i)$, $G_e$ | Prony mode modulus-time pairs and equilibrium network modulus | $\mathrm{Pa}$, $\mathrm{s}$, $\mathrm{Pa}$ |
# | $\tau_{\mathrm{ret}}$, $\omega_{\mathrm{peak}}$ | Zener creep retardation time and $\tan\delta$ peak angular frequency | $\mathrm{s}$, $\mathrm{rad\ s^{-1}}$ |
# | $\mathbf{A}$, $\mathbf{g}$, $\mathbf{w}$ | Exponential Prony kernel matrix, mode vector, and KKT dual gradient | Dimensionless, $\mathrm{Pa}$, $\mathrm{Pa}$ |
# | $a_T$, $b_T$, $C_1$, $C_2$ | Horizontal time shift, vertical entropic modulus shift, and WLF constants | Dimensionless, Dimensionless, Dimensionless, $\mathrm{K}$ |
#
# ---
#
# ## 3. Inside the Algorithm
#
# We construct and verify four transparent algorithmic components against `polyphys`:
# 1. **Tier 1 — Zener peak & Kramers–Kronig quadrature verification:** Confirm Eq. (12.1) against `StandardLinearSolid.loss_peak_frequency()` and integrate Eq. (12.4) over $\ln\omega \in [-24, 24]$ via composite Simpson quadrature to verify $(2/\pi)\int G''(\omega)\ d\ln\omega = \sum_i G_i$.
# 2. **Tier 1 & Tier 2 — Transparent active-set Lawson–Hanson NNLS vs OLS and post-hoc clipping:** Implement the outer passive-set selection loop and inner feasibility step $\alpha = \min_{z_j \le 0} g_j / (g_j - z_j)$ directly in NumPy, verify exact mode-for-mode agreement and KKT complementarity with `polyphys.viscoelasticity.fit_prony`, and invert noisy stretched-exponential (Kohlrausch–Williams–Watts, KWW) data $G_{\mathrm{KWW}}(t) = G_0\exp[-(t/\tau_0)^{\beta}]$ whose exact zero-shear viscosity is $\eta_{0,\mathrm{KWW}} = (G_0\tau_0/\beta)\Gamma(1/\beta)$.
# 3. **Tier 1 — Mode-windowed Boltzmann quadrature across 6 decades:** Compare `GeneralizedMaxwell.stress_history` against closed-form analytical startup shear $\sigma^+(t) = \dot{\gamma}_0\sum_i G_i\tau_i[1 - \exp(-t/\tau_i)]$.
# 4. **Tier 2 — Multi-isotherm overlap alignment & WLF extraction:** Shift seven synthetic DMA sweeps of entangled polystyrene with $M_w \approx 200\ \mathrm{kg/mol}$ from $130\ \text{to}\ 190\ ^{\circ}\mathrm{C}$ vertically by $b_T$ and horizontally by pairwise log-modulus residual minimization (`minimize_scalar`), then recover $(C_1, C_2)$ via `fit_wlf` and $M_e$ from the plateau $\tan\delta$ minimum.
#
# > **Numerical Watch-Outs:**
# > - **Never clip unconstrained OLS Prony fits post hoc:** When $\kappa_2(\mathbf{A}) \gg 10^3$, positive OLS modes inflate to cancel neighboring negative modes; setting negative modes to zero leaves the inflated positive modes uncompensated, overpredicting $G(t)$ by factors of two or more.
# > - **Match the $\tau_i$ grid to the observed time window:** Placing candidate modes far outside $[t_{\min}/3, 3t_{\max}]$ creates unidentifiable columns where $A_{kj} \approx 0$ or $A_{kj} \approx 1$; use $1$ to $3$ modes per decade across the measured span.
# > - **Apply $b_T$ before optimizing $a_T$:** On a flat entanglement plateau where $G'(\omega)$ varies slowly, omitting $b_T = \rho_{\mathrm{ref}} T_{\mathrm{ref}}/(\rho T)$ forces the horizontal optimizer to slide isotherms artificially by fractions of a decade to compensate vertical thermal-modulus drift.

# %%
import math
from polyphys.constants import N_A, kT
from polyphys.dynamics import EntangledMelt, entanglement_mass_from_plateau
from polyphys.glass_transition import fit_wlf, wlf_log_shift, wlf_reference_shift
from polyphys.polymers import POLYMERS
from polyphys.solvers import integrate, minimize_scalar
from polyphys.viscoelasticity import GeneralizedMaxwell, StandardLinearSolid, fit_prony, vertical_shift


def nnls_active_set_numpy(A: np.ndarray, b: np.ndarray, tol_factor: float = 1e-12) -> tuple[np.ndarray, np.ndarray]:
    """Transparent Lawson-Hanson active-set NNLS returning (g, w) satisfying KKT conditions."""
    m, n = A.shape
    g = np.zeros(n, dtype=float)
    passive: list[int] = []
    active = set(range(n))
    tol = tol_factor * max(1.0, float(np.max(np.abs(b))))

    for _ in range(5 * n + 30):
        w = A.T @ (b - A @ g)
        if not active:
            break
        j_best = max(active, key=lambda j: float(w[j]))
        if w[j_best] <= tol:
            break
        passive.append(j_best)
        active.remove(j_best)

        while passive:
            A_p = A[:, passive]
            Q_p, R_p = np.linalg.qr(A_p, mode="reduced")
            z_p = np.linalg.solve(R_p, Q_p.T @ b)
            if np.min(z_p) > 0.0:
                g[:] = 0.0
                g[passive] = z_p
                break
            bad = [idx for idx, val in enumerate(z_p) if val <= 0.0]
            alpha = min(g[passive[idx]] / (g[passive[idx]] - z_p[idx]) for idx in bad)
            for idx, j_col in enumerate(passive):
                g[j_col] += alpha * (z_p[idx] - g[j_col])
            dropped = [j_col for j_col in passive if g[j_col] <= 1e-15 * max(1.0, float(np.max(np.abs(b))))]
            if not dropped:
                dropped = [min(passive, key=lambda j_col: g[j_col])]
            for j_col in dropped:
                g[j_col] = 0.0
                passive.remove(j_col)
                active.add(j_col)

    w_final = A.T @ (b - A @ g)
    return g, w_final


# 1. Tier 1: Zener loss-tangent peak identity and Kramers-Kronig log-loss area integral
sls = StandardLinearSolid(G_e=4.0e4, G_1=1.6e5, tau=0.25)
omega_peak_exact = 1.0 / math.sqrt(sls.tau * sls.retardation_time)
omega_peak_num = minimize_scalar(lambda w: -sls.tan_delta(w), 0.1, 20.0, tol=1e-12)
assert np.isclose(sls.loss_peak_frequency(), omega_peak_exact, rtol=1e-15)
assert np.isclose(omega_peak_num, omega_peak_exact, rtol=1e-8)

gm_wide = GeneralizedMaxwell(
    [1.2e5, 8.5e4, 6.0e4, 4.5e4, 3.2e4, 1.8e4],
    [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
)
kk_area = (2.0 / math.pi) * integrate(lambda u: gm_wide.loss_modulus(math.exp(u)), -24.0, 24.0, n=2400)
kk_rel_err = abs(kk_area - gm_wide.instantaneous_modulus) / gm_wide.instantaneous_modulus
assert kk_rel_err < 1e-5

# 2. Tier 1 & Tier 2: Prony inversion on noisy KWW relaxation (OLS vs clipped OLS vs Lawson-Hanson NNLS)
G0_kww, tau0_kww, beta_kww = 2.0e5, 1.0, 0.42
eta0_kww_exact = (G0_kww * tau0_kww / beta_kww) * math.gamma(1.0 / beta_kww)
rng = np.random.default_rng(202612)
t_obs = np.geomspace(1e-3, 1e2, 36)
g_clean = G0_kww * np.exp(-((t_obs / tau0_kww) ** beta_kww))
g_obs = g_clean * (1.0 + 0.015 * rng.standard_normal(t_obs.size))

tau_grid = np.geomspace(1e-3, 1e2, 16)  # 3 modes per decade across 5 decades
A_prony = np.exp(-t_obs[:, None] / tau_grid[None, :])
cond_A = float(np.linalg.cond(A_prony))

g_ols, *_ = np.linalg.lstsq(A_prony, g_obs, rcond=None)
g_clip = np.maximum(0.0, g_ols)
g_nnls_manual, w_kkt = nnls_active_set_numpy(A_prony, g_obs)
gm_prony = fit_prony(t_obs.tolist(), g_obs.tolist(), tau_grid.tolist())
g_nnls_pkg = np.array(gm_prony.moduli)

assert np.allclose(g_nnls_manual, g_nnls_pkg, rtol=1e-10, atol=1e-6)
assert np.min(g_ols) < -3.0e4  # unconstrained OLS violates passivity strongly
assert np.min(g_nnls_pkg) >= 0.0
assert np.max(w_kkt) <= 1e-8 * G0_kww
assert np.max(np.abs(g_nnls_manual * w_kkt)) <= 1e-7 * (G0_kww**2)

rmse_ols = float(np.sqrt(np.mean((A_prony @ g_ols - g_obs) ** 2)))
rmse_clip = float(np.sqrt(np.mean((A_prony @ g_clip - g_obs) ** 2)))
rmse_nnls = float(np.sqrt(np.mean((A_prony @ g_nnls_pkg - g_obs) ** 2)))
assert rmse_clip > 50.0 * rmse_nnls

# 3. Tier 1: Mode-windowed Boltzmann startup integration across 6 decades (1e-4 s to 10 s)
gdot_startup = 0.02
t_eval = [1e-3, 1e-2, 0.1, 1.0, 10.0, 30.0]
sigma_num = np.array(gm_wide.stress_history(t_eval, lambda _tp: gdot_startup))
sigma_exact = np.array([
    gdot_startup * sum(g * tau * (1.0 - math.exp(-t / tau)) for g, tau in zip(gm_wide.moduli, gm_wide.times))
    for t in t_eval
])
boltz_rel_l2 = float(np.linalg.norm(sigma_num - sigma_exact) / np.linalg.norm(sigma_exact))
assert boltz_rel_l2 < 1e-8

# 4. Tier 2: 7-isotherm entangled PS (200 kg/mol) DMA sweeps -> b_T + overlap a_T -> WLF master curve
ps = POLYMERS["PS"]
T_ref = 433.15  # 160 degC
temps_iso = [403.15, 413.15, 423.15, 433.15, 443.15, 453.15, 463.15]  # 130 to 190 degC
omega_sweep = np.geomspace(0.1, 100.0, 13)


def ps_melt_density(T: float) -> float:
    return ps.density * (1.0 - 6.0e-4 * (T - 413.15))


c1_true_ref, c2_true_ref = wlf_reference_shift(13.7, 50.0, ps.Tg, T_ref)
c1_140, c2_140 = wlf_reference_shift(13.7, 50.0, ps.Tg, 413.15)
zeta_ref = 1.0e-6 * (10.0 ** wlf_log_shift(T_ref, 413.15, c1_140, c2_140))

melt_ps = EntangledMelt(ps, 2.0e5, T_ref, zeta_ref)
nu_kt_ps = ps_melt_density(T_ref) * 1e3 * N_A / (2.0e5 * 1e-3) * kT(T_ref)
modes_g, modes_tau = [], []
for p_odd in range(1, 101, 2):
    tau_p = melt_ps.tau_rep / (p_odd**2)
    if tau_p < melt_ps.tau_e:
        break
    modes_g.append(melt_ps.plateau_modulus * 8.0 / (math.pi**2 * p_odd**2))
    modes_tau.append(tau_p)
for p_rouse in range(max(1, round(melt_ps.Z)), int(melt_ps.N) + 1):
    modes_g.append(nu_kt_ps)
    modes_tau.append(melt_ps.tau_R / (2.0 * p_rouse**2))
gm_ps_ref = GeneralizedMaxwell(modes_g, modes_tau)

iso_raw: dict[float, tuple[np.ndarray, np.ndarray]] = {}
iso_red: dict[float, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
for T in temps_iso:
    a_true = 10.0 ** wlf_log_shift(T, T_ref, c1_true_ref, c2_true_ref)
    b_t = vertical_shift(T, T_ref, ps_melt_density(T), ps_melt_density(T_ref))
    gp_i = np.array([gm_ps_ref.storage_modulus(w * a_true) for w in omega_sweep]) / b_t
    gpp_i = np.array([gm_ps_ref.loss_modulus(w * a_true) for w in omega_sweep]) / b_t
    gp_noisy = gp_i * (1.0 + 0.015 * rng.standard_normal(omega_sweep.size))
    gpp_noisy = gpp_i * (1.0 + 0.015 * rng.standard_normal(omega_sweep.size))
    iso_raw[T] = (gp_noisy, gpp_noisy)
    iso_red[T] = (np.log10(omega_sweep), np.log10(b_t * gp_noisy), np.log10(b_t * gpp_noisy))


def overlap_mismatch(log_a: float, moving, fixed, log_a_fixed: float) -> float:
    xm, gpm, gppm = moving
    xf, gpf, gppf = fixed
    xs = xm + log_a
    xfs = xf + log_a_fixed
    mask = (xs >= xfs.min()) & (xs <= xfs.max())
    if int(np.sum(mask)) < 3:
        return 1.0e3
    d_gp = gpm[mask] - np.interp(xs[mask], xfs, gpf)
    d_gpp = gppm[mask] - np.interp(xs[mask], xfs, gppf)
    return float(np.mean(d_gp**2 + d_gpp**2))


log_a_est = {T_ref: 0.0}
for T in sorted(temps_iso, key=lambda t_val: abs(t_val - T_ref))[1:]:
    t_nb = min(log_a_est, key=lambda t_done: abs(t_done - T))
    obj = lambda s, T_cur=T, nb=t_nb: overlap_mismatch(s, iso_red[T_cur], iso_red[nb], log_a_est[nb])
    s_grid = np.arange(-5.5, 5.5, 0.02)
    s_init = float(s_grid[int(np.argmin([obj(s) for s in s_grid]))])
    log_a_est[T] = minimize_scalar(obj, s_init - 0.05, s_init + 0.05)

c1_fit, c2_fit = fit_wlf(temps_iso, [log_a_est[T] for T in temps_iso], T_ref)
assert abs(c1_fit - c1_true_ref) / c1_true_ref < 0.08
assert abs(c2_fit - c2_true_ref) / c2_true_ref < 0.10

# Extract plateau modulus G_N^0 and entanglement molar mass M_e from minimum of tan(delta)
x_master_all = np.concatenate([iso_red[T][0] + log_a_est[T] for T in temps_iso])
ord_m = np.argsort(x_master_all)
w_master = 10.0 ** x_master_all[ord_m]
gp_master = 10.0 ** np.concatenate([iso_red[T][1] for T in temps_iso])[ord_m]
gpp_master = 10.0 ** np.concatenate([iso_red[T][2] for T in temps_iso])[ord_m]
idx_plateau = int(np.argmin(gpp_master / gp_master))
gn_est = float(gp_master[idx_plateau])
me_est = entanglement_mass_from_plateau(ps_melt_density(T_ref), gn_est, T_ref)
assert abs(me_est - ps.entanglement_mass) / ps.entanglement_mass < 0.08

print(
    f"[Tier 1 Exact Identities] Zener omega_peak = {omega_peak_exact:.4f} rad/s (opt = {omega_peak_num:.4f} rad/s) | "
    f"Kramers-Kronig area rel err = {kk_rel_err:.2e}\n"
    f"[Tier 1 Boltzmann Quadrature] 6-decade startup relative L2 error = {boltz_rel_l2:.2e}\n"
    f"[Tier 2 Prony Inversion] cond(A) = {cond_A:.2e} | min(G_OLS) = {np.min(g_ols)/1e3:.1f} kPa vs min(G_NNLS) = "
    f"{np.min(g_nnls_pkg):.1f} Pa\n"
    f"  RMSE: OLS = {rmse_ols:.1f} Pa, Clipped OLS = {rmse_clip:.1f} Pa, Lawson-Hanson NNLS = {rmse_nnls:.1f} Pa | "
    f"eta_0 NNLS = {gm_prony.zero_shear_viscosity/1e5:.3f}e5 Pa s (exact KWW = {eta0_kww_exact/1e5:.3f}e5 Pa s)\n"
    f"[Tier 2 TTS Master Curve] WLF fit at 160 degC: C1 = {c1_fit:.2f} (true {c1_true_ref:.2f}), "
    f"C2 = {c2_fit:.1f} K (true {c2_true_ref:.1f} K) | M_e from min(tan delta) = {me_est:,.0f} g/mol "
    f"(database {ps.entanglement_mass:,.0f} g/mol)"
)

# %% [markdown]
# ---
#
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 12.1 pairs our two inverse viscoelastic benchmarks. Panel (a) contrasts unconstrained OLS mode weights $\hat{G}_i^{\mathrm{OLS}}$ — which oscillate deeply into the thermodynamically forbidden $G_i < 0$ half-plane when $\kappa_2(\mathbf{A}) \approx 2.3 \times 10^3$ — against passive Lawson–Hanson NNLS mode weights $\hat{G}_i^{\mathrm{NNLS}} \ge 0$ and the analytical KWW logarithmic relaxation spectrum $H_{\mathrm{KWW}}(\tau)\Delta\ln\tau$. Panel (b) collapses the seven $b_T$-reduced polystyrene isotherms spanning $130\ \text{to}\ 190\ ^{\circ}\mathrm{C}$ onto a nine-decade master curve at $T_{\mathrm{ref}} = 160\ ^{\circ}\mathrm{C}$ using the cool-to-warm `palette(7)` sequence.

# %%
fig, axes = figure(1, 2)

# Continuous KWW approximate logarithmic mode weight H(tau) * d(ln tau) for visual reference
d_lntau = float(np.log(tau_grid[1] / tau_grid[0]))
tau_fine = np.geomspace(1e-3, 1e2, 200)
# First-order Widder / Schwarzl approximation H(tau) ~ -dG/d(ln t)|_{t=tau}
h_kww_band = G0_kww * beta_kww * ((tau_fine / tau0_kww) ** beta_kww) * np.exp(-((tau_fine / tau0_kww) ** beta_kww)) * d_lntau

axes[0].axhspan(-215.0, 0.0, color=COLORS["peach"], alpha=0.80, zorder=0, label=r"non-passive ($G_i < 0$)")
axes[0].axhline(0.0, color="#555555", ls=":", lw=0.9)
axes[0].semilogx(
    tau_fine,
    h_kww_band / 1e3,
    "-",
    color=COLORS["cerulean"],
    lw=1.5,
    label=r"KWW $H(\tau)\Delta\ln\tau$",
)
axes[0].semilogx(
    tau_grid,
    g_ols / 1e3,
    "s--",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.2,
    ms=4.6,
    lw=1.1,
    label="unconstrained OLS",
)
axes[0].semilogx(
    tau_grid,
    g_nnls_pkg / 1e3,
    "o-",
    color=COLORS["cobalt"],
    ms=4.8,
    lw=1.6,
    label="Lawson-Hanson NNLS",
)
axes[0].set(
    xlabel=r"mode time $\tau_i$ (s)",
    ylabel=r"mode weight $G_i$ (kPa)",
    xlim=(6e-4, 1.6e2),
    ylim=(-215.0, 155.0),
)
axes[0].legend(loc="lower right", fontsize=6.8)
panel_label(axes[0], "(a)", x=0.04, y=0.94)

iso_colors = palette(len(temps_iso))
w_ref_grid = np.geomspace(2e-4, 2e5, 240)
axes[1].loglog(
    w_ref_grid,
    [gm_ps_ref.storage_modulus(w) for w in w_ref_grid],
    "-",
    color="#333333",
    lw=1.2,
    zorder=1,
)
axes[1].loglog(
    w_ref_grid,
    [gm_ps_ref.loss_modulus(w) for w in w_ref_grid],
    "--",
    color="#555555",
    lw=1.1,
    zorder=1,
)
for col, T in zip(iso_colors, temps_iso):
    w_shifted = omega_sweep * (10.0 ** log_a_est[T])
    gp_s = 10.0 ** iso_red[T][1]
    gpp_s = 10.0 ** iso_red[T][2]
    axes[1].loglog(w_shifted, gp_s, "o", color=col, ms=3.4, zorder=3, label=rf"{T - 273.15:.0f} $^\circ$C")
    axes[1].loglog(w_shifted, gpp_s, "s", color=col, mfc="white", mew=0.9, ms=3.1, zorder=2)

slope_triangle(axes[1], 1.5e-3, 1.2e2, 2.0, width_decades=0.65, label=r"$\omega^2$", above=False)
slope_triangle(axes[1], 1.5e-3, 6.5e3, 1.0, width_decades=0.65, label=r"$\omega^1$", above=True)
axes[1].set(
    xlabel=r"reduced frequency $\omega a_T$ (rad s$^{-1}$)",
    ylabel=r"reduced moduli $b_T G'$, $b_T G''$ (Pa)",
    xlim=(1e-4, 3e5),
    ylim=(1e1, 3e6),
)
axes[1].legend(loc="lower right", ncol=2, fontsize=6.4, columnspacing=0.8)
panel_label(axes[1], "(b)", x=0.04, y=0.94)

show_figure(fig, "12_prony_and_tts_master")

# %% [markdown]
# **Figure 12.1.** (a) Discrete Prony spectrum recovery on a 16-mode grid at $3$ modes per decade from noisy stretched-exponential relaxation observations with $G_0 = 200\ \mathrm{kPa}, \tau_0 = 1.0\ \mathrm{s}, \beta = 0.42$, and $1.5\%$ Gaussian noise: unconstrained OLS oscillates deeply into the shaded non-passive region $G_i < 0$, whereas active-set Lawson–Hanson NNLS (`fit_prony`) enforces $G_i \ge 0$ and tracks the continuous KWW relaxation distribution cleanly. (b) Time–temperature superposition master curve of entangled polystyrene of $M_w = 200\ \mathrm{kg/mol}$ at $T_{\mathrm{ref}} = 160\ ^{\circ}\mathrm{C}$ assembled from seven isothermal sweeps between $130\ \text{and}\ 190\ ^{\circ}\mathrm{C}$ in cool-to-warm Josey colors — filled circles for $b_T G'$ and open squares for $b_T G''$ — overlaid on the exact tube-plus-Rouse reference spectrum with solid $G'$ and dashed $G''$ showing terminal $\omega^2$ and $\omega^1$ scalings, rubbery plateau $G_N^0 \approx 0.20\ \mathrm{MPa}$, and high-frequency Rouse transition.
#
# ### How to Read Figure 12.1
# - **Panel (a) mode distributions and shaded band (Tier 2 — Synthetic Inverse / Identifiability Test):** Crimson open squares come from unconstrained `np.linalg.lstsq` on the ill-conditioned exponential kernel with $\kappa_2(\mathbf{A}) \approx 2.3 \times 10^3$; cobalt filled circles come from active-set Householder-QR Lawson–Hanson NNLS verified to match `polyphys.viscoelasticity.fit_prony` and satisfy all KKT conditions Eq. (12.5); the cerulean curve shows the first-order analytical KWW spectral weight $H(\tau)\Delta\ln\tau$ for reference.
# - **Panel (b) multi-isotherm master curve (Tier 2 — Synthetic Calibration & Overlap Recovery):** Colored markers show synthetic noisy isothermal DMA observations reduced vertically by $b_T = \rho_{\mathrm{ref}} T_{\mathrm{ref}}/(\rho T)$ and shifted horizontally by pairwise overlap minimization without knowing the true WLF parameters in advance; dark solid and dashed baselines show the exact generating Generalized Maxwell spectrum at $160\ ^{\circ}\mathrm{C}$, and slope triangles confirm terminal liquid scaling $G' \propto \omega^2$ and $G'' \propto \omega^1$.
#
# ---
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# - **Why $J_e^0$ is far harder to invert than $\eta_0$:** In Eq. (12.3), zero-shear viscosity weights modes linearly by $\tau_i$ via $\eta_0 = \sum_i G_i\tau_i$, whereas recoverable compliance weights modes quadratically by $\tau_i^2$ via $\eta_0^2 J_e^0 = \sum_i G_i\tau_i^2$. Unweighted least-squares fitting in $G(t)$ prioritizes early-time high-modulus data and leaves small relative errors in the weak terminal tail $G(t) < 0.02 G_0$, which perturb $\sum_i G_i\tau_i^2$ much more strongly than $\sum_i G_i\tau_i$.
# - **When time–temperature superposition fails (thermorheological complexity):** TTS requires every relaxation mechanism in the sample to share a single temperature shift factor $a_T(T)$. It breaks down in immiscible or weakly miscible polymer blends whose components have distinct $T_g$ values, in semicrystalline polymers where crystalline lamellae restrict amorphous mobility differently across temperature, and very close to $T_g$ where segmental alpha and local beta relaxations decouple.
#
# > **Self-Check Question 1:** Suppose unconstrained OLS gives negative Prony weights $G_i < 0$ on a dense mode grid. Why does clipping negative modes to zero via $\tilde{G}_i = \max(0, \hat{G}_i^{\mathrm{OLS}})$ fail so severely compared with active-set NNLS?
# >
# > *Answer:* In unconstrained OLS, collinear adjacent columns $\exp(-t/\tau_j)$ and $\exp(-t/\tau_{j+1})$ engage in large cancellation: if $\hat{G}_j^{\mathrm{OLS}} = -116\ \mathrm{kPa}$, its neighbor inflates to $\hat{G}_{j+1}^{\mathrm{OLS}} \approx +136\ \mathrm{kPa}$ so their sum still matches $G(t)$. Clipping $\hat{G}_j^{\mathrm{OLS}}$ to zero removes the negative term while leaving the $+136\ \mathrm{kPa}$ neighbor intact, overpredicting $G(t)$ and $\eta_0$. Active-set NNLS re-solves the Householder-QR least-squares problem on the surviving passive subset so the KKT optimality condition $\mathbf{A}_P^{\mathsf{T}}(\mathbf{A}_P\mathbf{g}_P - \mathbf{b}) = \mathbf{0}$ holds identically.
#
# > **Self-Check Question 2:** In dynamic frequency sweeps of an entangled polymer melt, why should horizontal shift optimization minimize simultaneous residuals in both $\log_{10}(b_T G')$ and $\log_{10}(b_T G'')$ rather than shifting $G'$ alone?
# >
# > *Answer:* Across the rubbery plateau where $\tau_e^{-1} \gg \omega \gg \tau_{\mathrm{rep}}^{-1}$, $b_T G'(\omega)$ is nearly horizontal, so shifting a nearly flat line horizontally is poorly conditioned and hypersensitive to vertical noise or tiny $b_T$ errors. Over that exact same frequency band, $b_T G''(\omega)$ passes through a well-defined minimum between the terminal loss peak and the Rouse transition, anchoring the horizontal shift $a_T$ uniquely.
#
# ---
#
# ## 6. Exercises
#
# 1. **Verify:** For a Zener `StandardLinearSolid(G_e=2.5e4, G_1=1.75e5, tau=0.40)`, verify analytically and by numerical optimization that $G''(\omega)$ peaks at $\omega = 1/\tau$ whereas $\tan\delta(\omega)$ peaks at the lower geometric-mean frequency $\omega_{\mathrm{peak}} = (\tau\ \tau_{\mathrm{ret}})^{-1/2}$. Then verify on a 5-mode `GeneralizedMaxwell` fluid that composite Simpson integration of the Kramers–Kronig log-loss integral $(2/\pi)\int_{-L}^{L} G''(e^u)\ du$ converges across $n \in \{100, 400, 1600\}$ to $\sum_i G_i$.
# 2. **Diagnose:** On the 6-decade `gm_wide` spectrum spanning $\tau_i \in [10^{-4}, 10^1]\ \mathrm{s}$, evaluate startup stress $\sigma^+(t)$ at $t = 20\ \mathrm{s}$ using naive global Simpson quadrature on $[0, t]$ with $n = 200$ intervals and explain why it underpredicts or overpredicts the short-mode contributions by tens of percent while `gm_wide.stress_history` matches the analytical solution to $< 10^{-9}$. In addition, quantify the systematic error in extracted $M_e$ and WLF $C_1$ when the seven PS isotherms are shifted horizontally without applying the entropic vertical shift $b_T$.
# 3. **Extend:** Simulate a smooth strain-and-recovery pulse $\gamma(t) = A[\exp(-t/t_b) - \exp(-t/t_a)]$ with $A = 0.30$, $t_a = 0.20\ \mathrm{s}$, and $t_b = 0.55\ \mathrm{s}$ — where $\gamma(t) \ge 0$ for all $t \ge 0$ and $\gamma(t) \to 0$ as $t \to \infty$ — verifying mode-windowed Boltzmann superposition (`stress_history`) against the exact closed-form analytical integral to $< 10^{-5}$ relative $L_2$ error and demonstrating negative stress rebound while strain remains non-negative. Pair this with an exact verification of WLF reference-temperature invariance (`wlf_reference_shift`) transforming $(C_1, C_2)$ between $T_g = 373.0\ \mathrm{K}$, $413.15\ \mathrm{K}$, and $433.15\ \mathrm{K}$.
#
# [Executed worked solutions](../../solutions/part3_networks_dynamics/12_linear_viscoelasticity_prony_and_tts_solutions.ipynb) · [Notation](../../docs/notation.md)
