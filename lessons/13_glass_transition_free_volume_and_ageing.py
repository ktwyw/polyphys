# %% [markdown]
# # 13 · The Glass Transition: Free Volume, Fragility, Plasticization, and Physical Ageing
#
# **Track:** Part IV — Glass Transition, Semicrystalline Solids, Polyelectrolytes & Design · **Estimated Study Time:** 60–75 minutes
#
# **Companion Reference:** Hiemenz and Lodge (2007), Ch. 12; Strobl (2007), Ch. 6; Ferry (1980), Ch. 11; Angell (1995)
#
# **Prerequisites:** Chapters 01, 08, 12 (Molar-Mass Averages, Polymer Blends, Linear Viscoelasticity and WLF Shift Factors)
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Unlike crystallization, vitrification is a kinetic arrest rather than a first-order equilibrium phase transition: specific volume $v(T)$ and enthalpy $h(T)$ remain continuous across the glass-transition temperature $T_g$, whereas their temperature derivatives — thermal expansion coefficient $\alpha = v^{-1}(\partial v / \partial T)_p$ and isobaric heat capacity $c_p = (\partial h / \partial T)_p$ — drop abruptly as cooperative segmental rearrangements fall out of equilibrium with the experimental cooling rate. Within $30\ \mathrm{K}$ above $T_g$, melt viscosity and terminal relaxation times change by eight to ten orders of magnitude, dictating both the upper service limit of rigid amorphous plastics and the lower processing floor of extrusion and injection molding.
#
# Quantifying vitrification across chemistry, molar mass, formulation, and service time unifies four complementary models:
# 1. **Dilatometric kinetics and free-volume theory:** Locating $T_g$ by two-branch piecewise regression of $v(T)$, quantifying its logarithmic shift with cooling rate $q$, and deriving the empirical Williams–Landel–Ferry (WLF) shift law directly from Doolittle's exponential free-volume viscosity relation.
# 2. **VFT equivalence and Angell fragility:** Proving the exact algebraic bijection between WLF and Vogel–Fulcher–Tammann (VFT) parameters and classifying glass-formers by Angell's steepness index $m = d\log_{10}\eta / d(T_g/T)\rvert_{T=T_g}$.
# 3. **Molecular-weight and blend tuning:** Predicting $T_g$ depression by chain-end excess free volume (Flory–Fox) and continuous $T_g$ tuning in miscible blends, random copolymers, and plasticized formulations (Fox and Gordon–Taylor).
# 4. **Non-exponential physical ageing:** Modeling slow sub-$T_g$ densification and enthalpy recovery via Kohlrausch–Williams–Watts (KWW) stretched exponentials.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Derive the WLF equation from Doolittle free-volume expansion $f(T) = f_g + \alpha_f(T - T_g)$, prove the exact WLF–VFT parameter mapping $T_0 = T_g - C_2^g$ and $B_{\mathrm{VFT}} = (\ln 10)C_1^g C_2^g$, derive Angell fragility $m = C_1^g T_g / C_2^g$, relate Gordon–Taylor parameter $k = T_{g,1}/T_{g,2}$ to the Fox equation, and formulate KWW structural recovery moments.
# - **Algorithmic:** Implement optimal split-point dilatometric regression (`thermal_expansion_tg`), linearized WLF and VFT parameter estimators (`fit_wlf`, `fit_vft`), Gordon–Taylor nonlinear $k$ calibration, and KWW moment integration transparently in NumPy alongside `polyphys.glass_transition`.
# - **Verification:** Verify exact WLF–VFT round-trip identities, fragility derivatives, and Fox/Gordon–Taylor equivalence to machine precision (Tier 1), verify noisy dilatometric $T_g$ and Flory–Fox recovery (Tier 2), and benchmark fragility trajectories using Ferry (1980) Table 11-II WLF constants (Tier 3).
#
# ---
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# ### 2.1 Dilatometric $T_g$ Intersection and Cooling-Rate Kinetics
#
# On cooling an amorphous melt at constant rate $q = -dT/dt > 0$, specific volume contracts linearly with liquid thermal slope $(dv/dT)_{\ell} = \alpha_{\ell} v_g$ while segmental relaxation time $\tau_{\alpha}(T)$ is much shorter than the experimental observation timescale $\tau_{\mathrm{exp}} \propto q^{-1}$. Once $\tau_{\alpha}(T)$ exceeds $\tau_{\mathrm{exp}}$, configurational rearrangements freeze out and the glass contracts only through anharmonic vibrational motion with smaller slope $(dv/dT)_g = \alpha_g v_g < (dv/dT)_{\ell}$. Fitting straight lines $v_g(T) = i_1 + s_1 T$ below $T_g$ and $v_{\ell}(T) = i_2 + s_2 T$ above $T_g$ defines the dilatometric glass transition at their intersection $T_g = (i_2 - i_1)/(s_1 - s_2)$, with Simha–Boyer free-volume step $(\alpha_{\ell} - \alpha_g)T_g \approx 0.113$.
#
# Because vitrification occurs when $\tau_{\alpha}(T_g) q \approx \mathrm{const}$ and $\tau_{\alpha}(T) \propto \exp[E_a / (R T)]$ locally near $T_g$ with apparent activation energy $E_a$, faster cooling arrests the liquid at higher temperature:
#
# $$\frac{1}{T_g(q)} = \frac{1}{T_{g,\mathrm{ref}}} - \frac{R}{E_a}\ln\left(\frac{q}{q_{\mathrm{ref}}}\right) \implies \left.\frac{dT_g}{d\log_{10} q}\right|_{T_{g,\mathrm{ref}}} = \frac{(\ln 10)\ R\ T_{g,\mathrm{ref}}^2}{E_a}. \tag{13.1}$$
#
# For $T_g \approx 373\ \mathrm{K}$ and $E_a \approx 800\ \mathrm{kJ\ mol^{-1}}$, Eq. (13.1) predicts only $\approx 3.3\ \mathrm{K}$ shift per decade of cooling rate.
#
# ### 2.2 Doolittle Free Volume, WLF–VFT Equivalence, and Angell Fragility
#
# Partitioning specific volume into occupied molecular core volume $v_0(T)$ and fractional free volume $f(T) = [v(T) - v_0(T)]/v(T)$, Doolittle postulated that monomeric friction and viscosity vary exponentially with reciprocal free volume, $\eta(T) = A\exp(B_f / f)$ with $B_f \approx 1$. Expanding fractional free volume linearly above $T_g$ as $f(T) = f_g + \alpha_f(T - T_g)$ with $\alpha_f \approx \alpha_{\ell} - \alpha_g > 0$ yields the WLF equation directly:
#
# $$\ln a_T = \ln\frac{\eta(T)}{\eta(T_g)} = B_f\left(\frac{1}{f_g + \alpha_f(T - T_g)} - \frac{1}{f_g}\right) = -\frac{(B_f / f_g)(T - T_g)}{(f_g / \alpha_f) + (T - T_g)}, \tag{13.2}$$
#
# $$\log_{10} a_T = -\frac{C_1^g(T - T_g)}{C_2^g + (T - T_g)}, \qquad C_1^g = \frac{B_f}{(\ln 10) f_g}, \qquad C_2^g = \frac{f_g}{\alpha_f}. \tag{13.3}$$
#
# Setting $B_f = 1$ with the canonical constants $C_1^g = 17.44$ and $C_2^g = 51.6\ \mathrm{K}$ recovers fractional free volume $f_g \approx 0.0249$ — roughly $2.5\%$ at $T_g$ — and thermal free-volume expansion $\alpha_f \approx 4.83 \times 10^{-4}\ \mathrm{K^{-1}}$.
#
# Adding $\log_{10}\eta_g$ with conventional reference viscosity $\eta_g = 10^{12}\ \mathrm{Pa\ s}$ at $T_g$ to Eq. (13.3) and rewriting $(T - T_g)/(C_2^g + T - T_g) = 1 - C_2^g / [T - (T_g - C_2^g)]$ proves exact algebraic equivalence with the **Vogel–Fulcher–Tammann (VFT)** viscosity equation for all $T > T_0$:
#
# $$\eta(T) = \eta_{\infty}\exp\left(\frac{B_{\mathrm{VFT}}}{T - T_0}\right), \qquad T_0 = T_g - C_2^g, \qquad B_{\mathrm{VFT}} = (\ln 10)\ C_1^g C_2^g, \qquad \eta_{\infty} = \eta_g 10^{-C_1^g}, \tag{13.4}$$
#
# where the Vogel temperature $T_0$ marks the extrapolated zero-free-volume divergence $f(T_0) = 0$.
#
# To compare materials spanning $T_g \in [150, 1500]\ \mathrm{K}$ on a single dimensionless scale, Angell plotted $\log_{10}\eta$ against $x = T_g / T \in (0, 1]$ and defined the **fragility steepness index** $m$:
#
# $$m \equiv \left.\frac{d\log_{10}\eta}{d(T_g / T)}\right|_{T = T_g} = -T_g\left.\frac{d\log_{10} a_T}{dT}\right|_{T = T_g} = \frac{C_1^g T_g}{C_2^g} = \frac{B_{\mathrm{VFT}} T_g}{(\ln 10)(T_g - T_0)^2}. \tag{13.5}$$
#
# An Arrhenius ("strong") network liquid such as fused $\mathrm{SiO_2}$ corresponds to $T_0 \to 0\ \mathrm{K}$ and $C_2^g \to T_g$, producing a straight line $\log_{10}\eta(x) = \log_{10}\eta_{\infty} + m x$ with $m = \log_{10}(\eta_g / \eta_{\infty}) \approx 17\ \text{to}\ 20$. Linear polymers with bulky side groups exhibit small $C_2^g / T_g$, curving steeply upward near $T_g/T \to 1$ as "fragile" glass-formers with $m \sim 80\ \text{to}\ 160$.
#
# ### 2.3 Molar-Mass, Blend, and Plasticizer Engineering of $T_g$
#
# Two chain ends per linear molecule carry excess free volume $2\theta_{\mathrm{end}}$ compared with interior repeat units. Requiring total fractional free volume at $T_g(M_n)$ to equal $f_g$ yields the **Flory–Fox chain-end equation**:
#
# $$T_g(M_n) = T_{g,\infty} - \frac{K}{M_n}, \qquad K = \frac{2\rho N_A \theta_{\mathrm{end}}}{\alpha_f}. \tag{13.6}$$
#
# Notice that $T_g$ depends specifically on the *number-average* molar mass $M_n$ because chain-end concentration per unit mass equals $2 N_A / M_n$.
#
# In a single-phase miscible binary blend, statistical copolymer, or polymer–plasticizer mixture of mass fractions $w_1$ and $w_2 = 1 - w_1$, assuming ideal additivity of component free-volume expansions leads to the **Gordon–Taylor** and parameter-free **Fox** equations:
#
# $$T_g^{\mathrm{GT}}(w_1) = \frac{w_1 T_{g,1} + k(1 - w_1)T_{g,2}}{w_1 + k(1 - w_1)}, \qquad \frac{1}{T_g^{\mathrm{Fox}}(w_1)} = \frac{w_1}{T_{g,1}} + \frac{1 - w_1}{T_{g,2}}. \tag{13.7}$$
#
# Substituting the Simha–Boyer approximation $k = (\rho_1 \Delta\alpha_2)/(\rho_2 \Delta\alpha_1) = T_{g,1}/T_{g,2}$ into $T_g^{\mathrm{GT}}(w_1)$ gives $[w_1 T_{g,1} + (1 - w_1)T_{g,1}] / [w_1 + (1 - w_1)T_{g,1}/T_{g,2}] = [w_1/T_{g,1} + (1 - w_1)/T_{g,2}]^{-1}$, proving that the Fox equation is the exact $k = T_{g,1}/T_{g,2}$ special case of Gordon–Taylor.
#
# ### 2.4 Physical Ageing Below $T_g$ via Stretched-Exponential Recovery
#
# Quenching a melt instantaneously from $T \ge T_g$ to an ageing temperature $T_a = T_g - \Delta T_a < T_g$ traps an initial excess volume fraction $\delta_0 \approx (\alpha_{\ell} - \alpha_g)\Delta T_a$ relative to the extrapolated equilibrium liquid. Because local free-volume pockets vary spatially and densification self-retards segmental mobility, structural recovery $\delta(t) = \delta_0 \phi(t)$ obeys the **Kohlrausch–Williams–Watts (KWW)** stretched exponential with $0 < \beta < 1$:
#
# $$\phi(t) = \exp\left[-\left(\frac{t}{\tau_{\mathrm{eff}}}\right)^{\beta}\right], \qquad \langle\tau\rangle = \int_0^{\infty} \phi(t)\ dt = \frac{\tau_{\mathrm{eff}}}{\beta}\Gamma\left(\frac{1}{\beta}\right). \tag{13.8}$$
#
# ### 2.5 Notation & SI Units Table
#
# | Symbol | Physical Meaning | SI Unit |
# |---|---|---|
# | $T_g$, $T_0$, $q$ | Glass-transition temperature, Vogel divergence temperature, and cooling rate | $\mathrm{K}$, $\mathrm{K}$, $\mathrm{K\ s^{-1}}$ |
# | $v(T)$, $\alpha_g$, $\alpha_{\ell}$ | Specific volume and glassy / liquid cubic thermal-expansion coefficients | $\mathrm{m^3\ kg^{-1}}$, $\mathrm{K^{-1}}$, $\mathrm{K^{-1}}$ |
# | $f(T)$, $f_g$, $\alpha_f$ | Fractional free volume, value at $T_g$, and free-volume expansion slope | Dimensionless, Dimensionless, $\mathrm{K^{-1}}$ |
# | $C_1^g$, $C_2^g$, $B_{\mathrm{VFT}}$ | $T_g$-referenced WLF constants and VFT activation temperature | Dimensionless, $\mathrm{K}$, $\mathrm{K}$ |
# | $\eta_g$, $\eta_{\infty}$, $m$ | Reference viscosity at $T_g$ equal to $10^{12}\ \mathrm{Pa\ s}$, VFT prefactor, and fragility index | $\mathrm{Pa\ s}$, $\mathrm{Pa\ s}$, Dimensionless |
# | $T_{g,\infty}$, $K$, $k$ | High-$M_n$ asymptotic $T_g$, Flory–Fox chain-end constant, and Gordon–Taylor ratio | $\mathrm{K}$, $\mathrm{K\ g\ mol^{-1}}$, Dimensionless |
# | $\delta(t)$, $\tau_{\mathrm{eff}}$, $\beta$ | Excess volume departure, KWW timescale, and stretching exponent | Dimensionless, $\mathrm{s}$, Dimensionless |
#
# ---
#
# ## 3. Inside the Algorithm
#
# We verify four transparent calculations against `polyphys.glass_transition`:
# 1. **Tier 1 — Exact WLF–VFT–Doolittle–Fragility algebraic identities:** Verify `doolittle_viscosity(free_volume_fraction(T, Tg))` against `wlf_viscosity` and `vft_viscosity` across $T \in [T_g, T_g + 120\ \mathrm{K}]$, check round-trip `vft_to_wlf(*wlf_to_vft(Tg, C1, C2), Tg)`, verify centered finite-difference slope $d\log_{10}\eta / d(T_g/T)$ at $T_g$ against `fragility` and `fragility_from_vft`, and confirm `gordon_taylor(w1, Tg1, Tg2, k=Tg1/Tg2) == fox_equation([w1, 1 - w1], [Tg1, Tg2])` to machine precision.
# 2. **Tier 3 — Ferry (1980) Table 11-II Angell fragility classification:** Tabulate $T_0$, $B_{\mathrm{VFT}}$, $\log_{10}\eta_{\infty}$, and fragility $m$ across `PIB`, `1,4-PI`, `PVAc`, and `PS` alongside strong Arrhenius $\mathrm{SiO_2}$ with $m = 20$.
# 3. **Tier 2 — Composition & molar-mass $T_g$ calibration:** Fit Gordon–Taylor parameter $k$ by golden-section search (`minimize_scalar`) on PS/PPO blend DSC midpoints, invert Flory–Fox parameters $(T_{g,\infty}, K)$ from synthetic noisy PS oligomer standards via `fit_flory_fox`, and size bis(2-ethylhexyl) phthalate (DOP) plasticizer mass fraction via `plasticizer_fraction_for_tg`.
# 4. **Tier 1 — KWW mean-time quadrature check:** Verify numerical quadrature of $\int_0^{\infty} \exp[-(t/\tau_{\mathrm{eff}})^{\beta}]\ dt$ via logarithmic variable transformation $t = \tau_{\mathrm{eff}} u^{1/\beta}$ against $(\tau_{\mathrm{eff}}/\beta)\Gamma(1/\beta)$.
#
# > **Numerical Watch-Outs:**
# > - **Vogel singularity guard requiring $T > T_0 = T_g - C_2^g$:** Both WLF and VFT diverge hyperbolically at $T_0$; never evaluate equilibrium WLF formulas inside the non-equilibrium glassy state $T \le T_0$, where trapped excess free volume keeps actual relaxation times finite.
# > - **Physical plausibility of $\eta_{\infty} = \eta_g 10^{-C_1^g}$:** When $C_1^g \approx 14\ \text{to}\ 17$, $\eta_{\infty} \sim 10^{-5}\ \text{to}\ 10^{-2}\ \mathrm{Pa\ s}$ matches high-temperature molecular liquid viscosity. Fitted WLF constants with $C_1^g > 28$ yield unphysical extrapolations $\eta_{\infty} < 10^{-16}\ \mathrm{Pa\ s}$ outside their narrow calibration temperature window.
# > - **Use $M_n$ rather than $M_w$ in Flory–Fox:** Substituting $M_w = \mathcal{D} M_n$ for a broad step-growth polymer of dispersity $\mathcal{D} = 2$ underpredicts chain-end $T_g$ depression by a factor of two.

# %%
import math
from polyphys.glass_transition import (
    WLF_C1,
    WLF_C2,
    doolittle_viscosity,
    fit_flory_fox,
    fox_equation,
    fragility,
    fragility_from_vft,
    free_volume_expansion,
    free_volume_fraction,
    free_volume_fraction_at_tg,
    gordon_taylor,
    plasticizer_fraction_for_tg,
    vft_to_wlf,
    vft_viscosity,
    wlf_to_vft,
    wlf_viscosity,
)
from polyphys.solvers import integrate, minimize_scalar

# 1. Tier 1: Exact Doolittle -> WLF -> VFT bijection and Angell derivative verification
tg_ps, eta_g = 373.15, 1.0e12
fg_univ = free_volume_fraction_at_tg(WLF_C1)
af_univ = free_volume_expansion(WLF_C1, WLF_C2)
A_doolittle = eta_g * math.exp(-1.0 / fg_univ)
B_vft_u, T0_vft_u = wlf_to_vft(tg_ps, WLF_C1, WLF_C2)
eta_inf_u = eta_g * (10.0 ** (-WLF_C1))

T_grid_check = np.linspace(tg_ps, tg_ps + 120.0, 25)
for T_val in T_grid_check:
    f_val = free_volume_fraction(float(T_val), tg_ps, WLF_C1, WLF_C2)
    eta_doo = doolittle_viscosity(f_val, A=A_doolittle, B=1.0)
    eta_wlf = wlf_viscosity(float(T_val), tg_ps, eta_g=eta_g, C1=WLF_C1, C2=WLF_C2)
    eta_vft = vft_viscosity(float(T_val), eta_inf_u, B_vft_u, T0_vft_u)
    assert np.isclose(eta_doo, eta_wlf, rtol=1e-12)
    assert np.isclose(eta_vft, eta_wlf, rtol=1e-12)

c1_rt, c2_rt = vft_to_wlf(B_vft_u, T0_vft_u, tg_ps)
assert np.allclose([c1_rt, c2_rt], [WLF_C1, WLF_C2], rtol=1e-14)

# Centered finite-difference check of Angell steepness index m = d(log10 eta)/d(Tg/T) at Tg/T = 1
dx = 1e-6
log_eta_x = lambda x: math.log10(vft_viscosity(tg_ps / x, eta_inf_u, B_vft_u, T0_vft_u))
m_fd = (log_eta_x(1.0 - dx) - log_eta_x(1.0 - 3.0 * dx)) / (2.0 * dx)  # one-sided interior T > Tg check
m_centered = (
    math.log10(vft_viscosity(tg_ps / (1.0 + dx), eta_inf_u, B_vft_u, T0_vft_u))
    - math.log10(vft_viscosity(tg_ps / (1.0 - dx), eta_inf_u, B_vft_u, T0_vft_u))
) / (2.0 * dx)
m_exact = fragility(tg_ps, WLF_C1, WLF_C2)
assert np.isclose(m_centered, m_exact, rtol=1e-9)
assert np.isclose(fragility_from_vft(tg_ps, B_vft_u, T0_vft_u), m_exact, rtol=1e-14)

# Exact algebraic equivalence: Gordon-Taylor with k = Tg1 / Tg2 equals Fox equation identically
w_test = np.linspace(0.0, 1.0, 41)
tg_ps_b, tg_ppo_b = 373.0, 489.0
for wv in w_test:
    gt_k_fox = gordon_taylor(float(wv), tg_ps_b, tg_ppo_b, k=tg_ps_b / tg_ppo_b)
    fox_val = fox_equation([float(wv), 1.0 - float(wv)], [tg_ps_b, tg_ppo_b])
    assert np.isclose(gt_k_fox, fox_val, rtol=1e-14)

# 2. Tier 3: Ferry (1980) Table 11-II literature WLF parameterization for Angell comparison
ferry_table = {
    "PIB": (205.0, 16.6, 104.0),
    "1,4-PI": (200.0, 16.7, 53.6),
    "PVAc": (305.0, 15.6, 46.8),
    "PS (Ferry)": (373.0, 13.7, 50.0),
    "PS (univ. WLF)": (373.15, WLF_C1, WLF_C2),
}
fragility_summary = {}
for label, (tg_i, c1_i, c2_i) in ferry_table.items():
    b_i, t0_i = wlf_to_vft(tg_i, c1_i, c2_i)
    m_i = fragility(tg_i, c1_i, c2_i)
    fragility_summary[label] = (tg_i, c1_i, c2_i, t0_i, b_i, m_i)

# 3. Tier 2: Gordon-Taylor blend calibration, plasticizer sizing, and Flory-Fox oligomer recovery
w_ppo_data = np.array([0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0])
tg_ps_ppo_obs = np.array([373.0, 387.6, 403.5, 414.9, 424.6, 453.3, 489.0])
# Here w1 is PS weight fraction = 1 - w_ppo
sse_gt = lambda k_val: float(np.sum([
    (gordon_taylor(1.0 - float(wp), tg_ps_b, tg_ppo_b, k_val) - float(to)) ** 2
    for wp, to in zip(w_ppo_data, tg_ps_ppo_obs)
]))
k_gt_fit = minimize_scalar(sse_gt, 0.20, 1.20, tol=1e-10)
rmse_gt = math.sqrt(sse_gt(k_gt_fit) / w_ppo_data.size)
rmse_fox = math.sqrt(float(np.mean([
    (fox_equation([1.0 - float(wp), float(wp)], [tg_ps_b, tg_ppo_b]) - float(to)) ** 2
    for wp, to in zip(w_ppo_data, tg_ps_ppo_obs)
])))
assert 0.52 < k_gt_fit < 0.58 and rmse_gt < 0.8 and rmse_fox > 3.0 * rmse_gt

# Plasticizer sizing: PS or PVC plasticized with DOP (Tg_DOP = 188 K)
tg_pvc, tg_dop = 354.0, 188.0
w_dop_for_0C = plasticizer_fraction_for_tg(273.15, tg_pvc, tg_dop)
assert np.isclose(fox_equation([1.0 - w_dop_for_0C, w_dop_for_0C], [tg_pvc, tg_dop]), 273.15, rtol=1e-14)

# Synthetic Flory-Fox recovery on monodisperse PS standards
rng13 = np.random.default_rng(202613)
mn_standards = np.array([2.5e3, 4.0e3, 6.5e3, 1.0e4, 2.0e4, 5.0e4, 1.5e5])
K_ff_true = 1.0e5
tg_ff_obs = tg_ps_b - K_ff_true / mn_standards + rng13.normal(0.0, 0.35, mn_standards.size)
tg_inf_fit, K_ff_fit = fit_flory_fox(mn_standards.tolist(), tg_ff_obs.tolist())
assert abs(tg_inf_fit - tg_ps_b) < 0.8 and abs(K_ff_fit - K_ff_true) / K_ff_true < 0.04

# 4. Tier 1: KWW mean relaxation time verified via change of variable s = (t/tau)^beta -> exp(-s)
tau_kww, beta_kww = 3.0e6, 0.35
tau_mean_exact = (tau_kww / beta_kww) * math.gamma(1.0 / beta_kww)
# Integrate over t = tau_kww * (-ln u)^(1/beta) for u in (0, 1): integral_0^1 tau_kww * (-ln u)^(1/beta - 1) / beta du
# Using smooth substitution x in [0, 28]: s = x, phi*dt = (tau/beta) s^(1/beta - 1) exp(-s) ds
tau_mean_num = integrate(
    lambda s: 0.0 if s == 0.0 else (tau_kww / beta_kww) * (s ** (1.0 / beta_kww - 1.0)) * math.exp(-s),
    0.0,
    32.0,
    n=1600,
)
assert abs(tau_mean_num - tau_mean_exact) / tau_mean_exact < 1e-7

print(
    f"[Tier 1 Doolittle/WLF/VFT] f_g = {fg_univ:.4f}, alpha_f = {af_univ:.3e} K^-1 | "
    f"Angell m centered-FD = {m_centered:.4f} vs exact = {m_exact:.4f}\n"
    f"[Tier 3 Ferry Fragility] m(PIB) = {fragility_summary['PIB'][5]:.1f}, "
    f"m(1,4-PI) = {fragility_summary['1,4-PI'][5]:.1f}, "
    f"m(PVAc) = {fragility_summary['PVAc'][5]:.1f}, m(PS Ferry) = {fragility_summary['PS (Ferry)'][5]:.1f}\n"
    f"[Tier 2 Tg Engineering] PS/PPO Gordon-Taylor k = {k_gt_fit:.3f} (RMSE {rmse_gt:.2f} K vs Fox {rmse_fox:.2f} K) | "
    f"PVC/DOP w_DOP(0 degC) = {w_dop_for_0C:.3f} | Flory-Fox Tg_inf = {tg_inf_fit:.2f} K, K = {K_ff_fit:.3e} K g/mol\n"
    f"[Tier 1 KWW Mean Time] numerical = {tau_mean_num:.4e} s vs exact = {tau_mean_exact:.4e} s"
)

# %% [markdown]
# ---
#
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 13.1 synthesizes kinetic fragility and composition/chain-end $T_g$ engineering. Panel (a) plots the Angell fragility diagram $\log_{10}(\eta / \mathrm{Pa\ s})$ versus $T_g / T$, contrasting strong Arrhenius silica at $m = 20$ against polyisobutylene at $m = 32.7$, cis-$1,4$-polyisoprene at $m = 62.3$, and polystyrene at $m = 102.2$ from Ferry's table and $m = 126.1$ under universal WLF constants. Panel (b) maps $T_g$ tuning across a unified dimensionless perturbation coordinate $\xi \in [0, 1]$ starting from high-molar-mass polystyrene with $T_{g,\infty} = 373\ \mathrm{K}$ at $\xi = 0$: blending upward with high-$T_g$ poly(2,6-dimethyl-1,4-phenylene oxide) using $\xi = w_{\mathrm{PPO}}$ under Gordon–Taylor with $k = 0.55$ versus Fox, depressing $T_g$ linearly via chain ends using $\xi = M_{\mathrm{ref}}/M_n$ with $M_{\mathrm{ref}} = 2.5\ \mathrm{kg/mol}$ under Flory–Fox, and plasticizing PVC downward with DOP using $\xi = w_{\mathrm{DOP}}$.

# %%
fig, axes = figure(1, 2)

x_angell = np.linspace(0.55, 1.0, 180)
# Strong Arrhenius reference: silica with log10(eta_g) = 12 and m = 20 -> log10(eta) = 12 - 20*(1 - x)
axes[0].plot(
    x_angell,
    12.0 - 20.0 * (1.0 - x_angell),
    ":",
    color="#444444",
    lw=1.5,
    label=r"$\mathrm{SiO_2}$ strong ($m=20$)",
)

angell_styles = [
    ("PIB", COLORS["cerulean"], "-."),
    ("1,4-PI", COLORS["plum"], "--"),
    ("PS (Ferry)", COLORS["cobalt"], "-"),
    ("PS (univ. WLF)", COLORS["crimson"], "-"),
]
for label, col, ls in angell_styles:
    tg_i, c1_i, c2_i, t0_i, b_i, m_i = fragility_summary[label]
    eta_inf_i = eta_g * (10.0 ** (-c1_i))
    y_vals = [math.log10(vft_viscosity(tg_i / float(xv), eta_inf_i, b_i, t0_i)) for xv in x_angell]
    short_lbl = label.replace(" (Ferry)", "").replace(" (univ. WLF)", " univ.")
    axes[0].plot(x_angell, y_vals, ls, color=col, lw=1.7, label=rf"{short_lbl} ($m={m_i:.0f}$)")

axes[0].set(
    xlabel=r"scaled inverse temperature $T_g / T$",
    ylabel=r"$\log_{10}(\eta\ /\ \mathrm{Pa\ s})$",
    xlim=(0.55, 1.01),
    ylim=(-3.5, 12.8),
)
axes[0].legend(loc="upper left", fontsize=6.7)
panel_label(axes[0], "(a)", x=0.86, y=0.18)

xi_grid = np.linspace(0.0, 1.0, 160)
# Curve 1 & 2: PS/PPO blend versus w_PPO = xi
tg_gt_curve = [gordon_taylor(1.0 - float(xi), tg_ps_b, tg_ppo_b, k_gt_fit) for xi in xi_grid]
tg_fox_ppo = [fox_equation([1.0 - float(xi), float(xi)], [tg_ps_b, tg_ppo_b]) for xi in xi_grid]
# Curve 3: Flory-Fox PS oligomers versus xi = M_ref / M_n with M_ref = 2500 g/mol
m_ref_ff = 2500.0
xi_ff_pts = m_ref_ff / mn_standards
tg_ff_curve = tg_inf_fit - (K_ff_fit / m_ref_ff) * xi_grid
# Curve 4: PVC/DOP plasticization versus xi = w_DOP in [0, 0.65]
xi_dop = np.linspace(0.0, 0.65, 120)
tg_pvc_dop = [fox_equation([1.0 - float(xi), float(xi)], [tg_pvc, tg_dop]) for xi in xi_dop]

axes[1].plot(xi_grid, tg_gt_curve, "-", color=COLORS["cobalt"], lw=1.7, label=rf"PS/PPO G-T ($k={k_gt_fit:.2f}$)")
axes[1].plot(xi_grid, tg_fox_ppo, "--", color=COLORS["cerulean"], lw=1.4, label="PS/PPO Fox")
axes[1].plot(w_ppo_data, tg_ps_ppo_obs, "o", color=COLORS["cobalt"], mfc="white", mew=1.2, ms=4.4)
axes[1].plot(xi_grid, tg_ff_curve, "-.", color=COLORS["plum"], lw=1.6, label=r"PS Flory-Fox ($M_{\mathrm{ref}}/M_n$)")
axes[1].plot(xi_ff_pts, tg_ff_obs, "^", color=COLORS["plum"], mfc="white", mew=1.1, ms=4.4)
axes[1].plot(xi_dop, tg_pvc_dop, "-", color=COLORS["crimson"], lw=1.7, label=r"PVC/DOP Fox ($w_{\mathrm{DOP}}$)")
axes[1].plot([w_dop_for_0C], [273.15], "s", color=COLORS["carmine"], ms=5.2, zorder=5)

axes[1].set(
    xlabel=r"modifier $\xi$ ($w_{\mathrm{PPO}}$, $w_{\mathrm{DOP}}$, $M_{\mathrm{ref}}/M_n$)",
    ylabel=r"glass transition $T_g$ (K)",
    xlim=(-0.03, 1.03),
    ylim=(235.0, 505.0),
)
axes[1].legend(loc="upper left", fontsize=6.4)
panel_label(axes[1], "(b)", x=0.86, y=0.18)

show_figure(fig, "13_glass_fragility_and_blends")

# %% [markdown]
# **Figure 13.1.** (a) Angell fragility plot $\log_{10}(\eta / \mathrm{Pa\ s})$ versus $T_g / T$ anchored at $\eta(T_g) = 10^{12}\ \mathrm{Pa\ s}$, contrasting strong Arrhenius silica with $m = 20$ against flexible polyisobutylene with $m = 33$, cis-$1,4$-polyisoprene with $m = 62$, and fragile polystyrene with $m = 102$ from Ferry's Table 11-II constants and $m = 126$ from universal WLF constants. (b) Unified $T_g$ engineering map over dimensionless modifier coordinate $\xi \in [0, 1]$: miscible PS/PPO blends where $\xi = w_{\mathrm{PPO}}$ shows open circles and fitted Gordon–Taylor $k = 0.55$ versus parameter-free Fox, Flory–Fox PS oligomer depression where $\xi = M_{\mathrm{ref}}/M_n$ with $M_{\mathrm{ref}} = 2.5\ \mathrm{kg/mol}$ shows open triangles and linear fit, and Fox plasticization of PVC by DOP where $\xi = w_{\mathrm{DOP}}$ shows the filled square marking the $T_g = 273.15\ \mathrm{K}$ target at $w_{\mathrm{DOP}} = 0.335$.
#
# ### How to Read Figure 13.1
# - **Panel (a) Angell curves (Tier 1 Exact VFT–WLF Equivalence + Tier 3 Literature Constants):** Polymer trajectories evaluate exact VFT mappings Eq. (13.4) of Ferry (1980) Table 11-II WLF constants (`PIB`, `1,4-PI`, `PS`) alongside universal WLF constants $C_1^g = 17.44$ and $C_2^g = 51.6\ \mathrm{K}$; the dotted diagonal shows Arrhenius behavior with $T_0 = 0\ \mathrm{K}$.
# - **Panel (b) $T_g$ engineering trajectories (Tier 1 Fox/Gordon–Taylor Limit + Tier 2 Synthetic Calibration):** Open circles show PS/PPO blend midpoints calibrated via `minimize_scalar` to $k = 0.55$; open triangles show noisy synthetic PS oligomer standards inverted linearly in $1/M_n$ via `fit_flory_fox`; the crimson curve evaluates `fox_equation` for PVC/DOP plasticization with exact algebraic target inversion `plasticizer_fraction_for_tg`.
#
# ---
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# - **Why polyisobutylene (PIB) excels as a broad-temperature vibration damper:** Although PIB with $T_g \approx 205\ \mathrm{K}$ and cis-$1,4$-polyisoprene with $T_g \approx 200\ \mathrm{K}$ have nearly identical glass-transition temperatures, PIB's unusually large $C_2^g \approx 104\ \mathrm{K}$ yields a low fragility index $m \approx 33$, nearly half that of natural rubber at $m \approx 62$. Its relaxation spectrum shifts more gradually with temperature above $T_g$, keeping mechanical loss $\tan\delta$ high across a much broader operating temperature window.
# - **Why physical ageing proceeds far faster than equilibrium WLF extrapolation predicts:** Evaluating Eq. (13.3) at $T_a = T_g - 15\ \mathrm{K}$ predicts an equilibrium relaxation time exceeding $10^4\ \mathrm{years}$. Yet a freshly quenched glass begins densifying within minutes because its trapped volume lies *above* the equilibrium liquid line $f_{\mathrm{eq}}(T_a)$, giving mobile regions substantially larger actual free volume $f(t) > f_{\mathrm{eq}}(T_a)$ that only gradually self-retards as $\delta(t)$ decays (Struik 1978).
#
# > **Self-Check Question 1:** Two polystyrene batches share identical weight-average molar mass $M_w = 40\ \mathrm{kg/mol}$: Batch A is an anionic living standard with $\mathcal{D} = 1.04$, while Batch B is a broad radical grade with $\mathcal{D} = 2.50$. How do their zero-shear melt viscosities $\eta_0$ at fixed temperature compare with their glass-transition temperatures $T_g$?
# >
# > *Answer:* Batch B has $M_n = M_w / \mathcal{D} = 16\ \mathrm{kg/mol}$ compared with $M_n = 38.5\ \mathrm{kg/mol}$ for Batch A. By Flory–Fox Eq. (13.6) with $K = 10^5\ \mathrm{K\ g/mol}$, Batch B's $2.4\times$ higher chain-end concentration depresses its $T_g$ by $6.25\ \mathrm{K}$ versus $2.60\ \mathrm{K}$ for Batch A, making Batch B $3.65\ \mathrm{K}$ lower in $T_g$. Because WLF friction depends on $T - T_g$, Batch B sits $3.65\ \mathrm{K}$ further above its own $T_g$ at any fixed measurement temperature, lowering its monomeric friction $\zeta(T)$ even though both batches share similar $M_w$.
#
# > **Self-Check Question 2:** Why is observing a single, composition-dependent $T_g(w_1)$ between $T_{g,1}$ and $T_{g,2}$ a standard experimental test of polymer–polymer miscibility, and what DSC signature appears instead when $\chi N > 2$ drives macroscopic phase separation (Chapter 08)?
# >
# > *Answer:* Cooperative segmental motion at $T_g$ probes local composition over a correlation length of $2\ \text{to}\ 5\ \mathrm{nm}$. A molecularly mixed blend presents a single local environment and therefore exhibits one intermediate glass transition obeying Fox or Gordon–Taylor Eq. (13.7). Macroscopic phase separation at $\chi N \gg 2$ creates A-rich and B-rich domains much larger than $5\ \mathrm{nm}$, producing two separate DSC heat-capacity steps near the pure-component temperatures $T_{g,1}$ and $T_{g,2}$ shifted slightly inward only by partial co-solubility along the binodal.
#
# ---
#
# ## 6. Exercises
#
# 1. **Verify:** Generate synthetic dilatometric specific-volume curves $v(T)$ across $T \in [310, 440]\ \mathrm{K}$ for polystyrene cooled at $q_1 = 1\ \mathrm{K/min}$ with $T_{g,1} = 373.0\ \mathrm{K}$, $\alpha_g = 2.0 \times 10^{-4}\ \mathrm{K^{-1}}$, and $\alpha_{\ell} = 5.5 \times 10^{-4}\ \mathrm{K^{-1}}$, and flash-cooled at $q_2 = 1000\ \mathrm{K/min}$ using `tg_cooling_rate` with $E_a = 800\ \mathrm{kJ/mol}$. Verify that minimizing two-branch residual sum of squares with `thermal_expansion_tg` recovers both $T_g$ values and the theoretical logarithmic shift $\Delta T_g \approx 3(\ln 10)R T_g^2 / E_a$.
# 2. **Diagnose:** A transparent PMMA housing with $T_{g,\mathrm{PMMA}} = 378.0\ \mathrm{K}$ must maintain $T_g \ge 363.0\ \mathrm{K}$ — providing a $15\ \mathrm{K}$ margin above a $75\ ^{\circ}\mathrm{C}$ service environment — but incomplete polymerization leaves $w_{\mathrm{MMA}} = 0.04$, or $4\ \mathrm{wt}\%$ residual methyl methacrylate monomer of $T_{g,\mathrm{MMA}} = 167.0\ \mathrm{K}$, acting as an internal plasticizer. Critique a naive linear-average estimate $w_1 T_{g,1} + w_2 T_{g,2}$, compute the actual Fox $T_g$, and determine the maximum allowable residual monomer mass fraction via `plasticizer_fraction_for_tg`.
# 3. **Extend:** Model sub-$T_g$ physical ageing of polystyrene quenched to $T_a = T_g - 15\ \mathrm{K} = 358.0\ \mathrm{K}$ using $\delta_0 = (\alpha_{\ell} - \alpha_g)\Delta T_a$, $\tau_{\mathrm{eff}} = 3.0 \times 10^6\ \mathrm{s}$, and $\beta = 0.35$. Compare KWW volume recovery $\phi_{\mathrm{KWW}}(t) = \exp[-(t/\tau_{\mathrm{eff}})^{\beta}]$ against a single exponential $\phi_{\mathrm{Debye}}(t) = \exp(-t/\langle\tau\rangle)$ sharing the exact same mean relaxation time $\langle\tau\rangle = (\tau_{\mathrm{eff}}/\beta)\Gamma(1/\beta)$ from $10\ \mathrm{s}$ to $10\ \mathrm{years}$, quantifying both early-time densification at $1\ \mathrm{day}$ and persistent unrelaxed excess volume at $3\ \mathrm{years}$.
#
# [Executed worked solutions](../../solutions/part4_transitions_design/13_glass_transition_free_volume_and_ageing_solutions.ipynb) · [Notation](../../docs/notation.md)
