# %% [markdown]
# # 14 · Semicrystalline Polymers: Lamellar Thermodynamics, Avrami, and Lauritzen–Hoffman Kinetics
#
# **Track:** Part IV — Glass Transition, Semicrystalline Solids, Polyelectrolytes & Design · **Estimated Study Time:** 60–75 minutes
#
# **Companion Reference:** Strobl (2007), Ch. 4; Hiemenz and Lodge (2007), Ch. 13; Hoffman and Weeks (1962); Lauritzen and Hoffman (1973)
#
# **Prerequisites:** Chapters 01, 05, 13 (Stereoregularity, Flory–Huggins Mixing Thermodynamics, Glass-Transition Mobility)
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Stereoregular backbones such as linear polyethylene (PE), isotactic polypropylene (iPP), poly(ethylene oxide) (PEO), and poly(ethylene terephthalate) (PET) lower their free energy below the equilibrium melting temperature $T_m^0$ by packing stems into crystalline lattices. Yet topological chain connectivity and high entanglement viscosity prevent macroscopic extended-chain crystallization on laboratory timescales. Instead, chains fold back and forth into thin **plate-like lamellae** of thickness $l \sim 8\ \text{to}\ 25\ \mathrm{nm}$ separated by entangled amorphous interlayers of comparable thickness, which organize radially into space-filling **spherulites** measuring $1\ \text{to}\ 100\ \mathrm{\mu m}$ across.
#
# Consequently, every semicrystalline solid is an intimate two-phase composite exhibiting *both* an amorphous glass transition $T_g$ and a depressed, history-dependent lamellar melting point $T_m(l) < T_m^0$. Quantitative process and property prediction rests on four coupled pillars:
# 1. **Two-phase crystallinity metrology:** Reconciling volume-fraction crystallinity $\phi_c$, mass-fraction density crystallinity $X_{c,m}$, and calorimetric (DSC) fusion enthalpy $X_{c,\mathrm{DSC}}$.
# 2. **Poisson-impingement Avrami kinetics:** Connecting overall transformation $X(t) = 1 - \exp(-k t^n)$ to microscopic nucleation density $N_0$ and radial spherulite growth velocity $G(T)$.
# 3. **Gibbs–Thomson surface thermodynamics and Hoffman–Weeks extrapolation:** Quantifying fold-surface melting depression $T_m(l)$ and extrapolating $T_m(T_c)$ to $T_m = T_c$ to estimate the inaccessible extended-chain melting point $T_m^0$.
# 4. **Lauritzen–Hoffman kinetic competition:** Explaining why $G(T)$ vanishes both near $T_g$ (segmental transport arrest) and near $T_m^0$ (diverging secondary-nucleation barrier), creating a bell-shaped crystallization window midway between $T_g$ and $T_m^0$.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Reconcile mass-fraction and volume-fraction density crystallinities with DSC enthalpy, derive Avrami's law $1 - X(t) = \exp[-X_{\mathrm{ext}}(t)]$ from 3D Poisson impingement with $k = \frac{4\pi}{3}N_0 G^3$, derive the Gibbs–Thomson and Hoffman–Weeks equations, and formulate the Lauritzen–Hoffman bell-curve growth rate $G(T)$.
# - **Algorithmic:** Simulate 3D periodic Poisson spherulite impingement directly in NumPy to verify Avrami's analytical law, implement windowed double-log Avrami regression (`fit_avrami`), perform Hoffman–Weeks linear intersection (`fit_hoffman_weeks`), and extract secondary-nucleation constant $K_g$ and surface-energy product $\sigma\sigma_e$ via Lauritzen–Hoffman linearization.
# - **Verification:** Verify 3D stochastic Poisson impingement against analytical Avrami $n = 3$ kinetics and verify Lauritzen–Hoffman / Gibbs–Thomson round-trip identities (Tier 1), and test noisy Avrami window selection, Hoffman–Weeks extrapolation, and $K_g$ parameter recovery on synthetic iPP datasets (Tier 2).
#
# ---
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# ### 2.1 Two-Phase Crystallinity: Density Additivity vs Calorimetric Enthalpy
#
# Modeling a semicrystalline solid of bulk density $\rho$ as an ideal two-phase mixture of crystalline domains of density $\rho_c$ and mobile amorphous interlayers of density $\rho_a < \rho_c$, volume additivity per unit mass $1/\rho = X_{c,m}/\rho_c + (1 - X_{c,m})/\rho_a$ distinguishes **volume-fraction crystallinity** $\phi_c$ from **mass-fraction crystallinity** $X_{c,m}$, alongside calorimetric crystallinity $X_{c,\mathrm{DSC}}$ measured from net DSC melting enthalpy $\Delta H_m - \Delta H_{cc}$:
#
# $$\phi_c = \frac{\rho - \rho_a}{\rho_c - \rho_a}, \qquad X_{c,m} = \frac{\rho_c}{\rho}\left(\frac{\rho - \rho_a}{\rho_c - \rho_a}\right) = \frac{\rho_c}{\rho}\phi_c, \qquad X_{c,\mathrm{DSC}} = \frac{\Delta H_m - \Delta H_{cc}}{\Delta H_m^0(1 - w_{\mathrm{filler}})}. \tag{14.1}$$
#
# Because $\rho_c > \rho > \rho_a$ for $0 < \phi_c < 1$, mass-fraction crystallinity systematically exceeds volume-fraction crystallinity: $X_{c,m} - \phi_c = \phi_c(1 - \phi_c)(\rho_c - \rho_a)/\rho > 0$. Furthermore, strained chain folds at lamellar basal surfaces lower experimental fusion enthalpy below the bulk crystal value $\Delta H_m^0$, typically placing $X_{c,\mathrm{DSC}}$ slightly below $X_{c,m}$.
#
# ### 2.2 Poisson Impingement and the Avrami Equation
#
# Consider isothermal crystallization at temperature $T_c$ where relative transformed fraction $X(t) \in [0, 1]$ measures crystallized volume divided by ultimate crystallizable volume. If growing spherulites passed through one another without stopping ("phantom" domains), they would occupy an **extended volume fraction** $X_{\mathrm{ext}}(t)$:
# - **Athermal (predetermined) 3D nucleation:** $N_0$ active heterogeneities per unit volume initiate spherical growth simultaneously at $t = 0$ with constant radial speed $G(T_c)$, giving $X_{\mathrm{ext}}(t) = \frac{4\pi}{3}N_0 G^3 t^3$ and exponent $n = 3$.
# - **Sporadic (homogeneous thermal) 3D nucleation:** Nuclei appear at constant rate $\dot{N}$ per unit volume, giving $X_{\mathrm{ext}}(t) = \int_0^t \dot{N}\frac{4\pi}{3}G^3(t - \tau)^3\ d\tau = \frac{\pi}{3}\dot{N} G^3 t^4$ and exponent $n = 4$.
#
# When nuclei are distributed according to a spatially homogeneous Poisson point process, the number of phantom spheres covering an arbitrary point $\mathbf{x}$ at time $t$ is Poisson-distributed with mean $X_{\mathrm{ext}}(t)$. The probability that $\mathbf{x}$ remains untransformed (zero covering spheres) is therefore $\exp[-X_{\mathrm{ext}}(t)]$, yielding the **Avrami (Kolmogorov–Johnson–Mehl–Avrami) equation**:
#
# $$X(t) = 1 - \exp\left(-k t^n\right), \qquad t_{1/2} = \left(\frac{\ln 2}{k}\right)^{1/n}, \qquad \ln\left[-\ln\left(1 - X(t)\right)\right] = \ln k + n\ln t. \tag{14.2}$$
#
# ### 2.3 Gibbs–Thomson Lamellar Melting and Hoffman–Weeks Extrapolation
#
# Relative to the melt, an infinitely thick crystal releases volumetric enthalpy $\Delta h_f$ and entropy $\Delta s_f = \Delta h_f / T_m^0$, so its bulk free energy of fusion per unit volume vanishes linearly near $T_m^0$ as $\Delta g_f(T) = \Delta h_f(1 - T/T_m^0)$. A thin lamella of lateral area $A_{\ell}$ and thickness $l \ll \sqrt{A_{\ell}}$ pays fold-surface free-energy penalty $2\sigma_e A_{\ell}$ across its two basal faces. Setting net free energy of fusion $A_{\ell}[l\Delta h_f(1 - T_m/T_m^0) - 2\sigma_e] = 0$ yields the **Gibbs–Thomson equation** and the minimum kinetically stable thickness $l^{\ast}(\Delta T)$ at undercooling $\Delta T = T_m^0 - T_c$:
#
# $$T_m(l) = T_m^0\left(1 - \frac{2\sigma_e}{\Delta h_f\ l}\right), \qquad l^{\ast}(\Delta T) = \frac{2\sigma_e T_m^0}{\Delta h_f\ \Delta T} + \delta l. \tag{14.3}$$
#
# Neglecting the small kinetic excess $\delta l \sim 1\ \mathrm{nm}$ compared with $l_0 \approx 2\sigma_e T_m^0 / (\Delta h_f\Delta T)$ and supposing lamellae thicken isothermally by factor $\gamma = l / l_0 > 1$ before melting, substituting $l = \gamma \cdot 2\sigma_e T_m^0 / [\Delta h_f(T_m^0 - T_c)]$ into Eq. (14.3) cancels $2\sigma_e / \Delta h_f$ identically to yield the **Hoffman–Weeks linear relation**:
#
# $$T_m(T_c) = T_m^0\left(1 - \frac{1}{\gamma}\right) + \frac{T_c}{\gamma}, \qquad T_m(T_c) = T_c \iff T_m = T_c = T_m^0. \tag{14.4}$$
#
# ### 2.4 Lauritzen–Hoffman Secondary-Nucleation Growth Theory
#
# Radial spherulite growth requires stems from the entangled melt to diffuse across the crystal–liquid interface and nucleate new secondary layers of thickness $b_0$ on an existing lamellar growth front. **Lauritzen–Hoffman (LH) theory** expresses linear growth velocity $G(T)$ for $T_{\infty} < T < T_m^0$ as the product of a VFT segmental-transport factor anchored at $T_{\infty} = T_g - 30\ \mathrm{K}$ and a secondary-nucleation Boltzmann factor:
#
# $$G(T) = G_0 \exp\left[-\frac{U^{\ast}}{R(T - T_{\infty})}\right]\exp\left[-\frac{K_g}{T\ \Delta T\ f}\right], \qquad \Delta T = T_m^0 - T, \qquad f = \frac{2T}{T + T_m^0}, \tag{14.5}$$
#
# $$K_g = \frac{j\ b_0\ \sigma\ \sigma_e\ T_m^0}{\Delta h_f\ k_B}, \qquad j = \begin{cases} 4, & \text{Regimes I and III}, \\ 2, & \text{Regime II}, \end{cases} \tag{14.6}$$
#
# where $U^{\ast} \approx 6280\ \mathrm{J\ mol^{-1}}$ is the universal segmental transport barrier, $f$ corrects $\Delta h_f$ for temperature dependence at deep undercoolings, $\sigma$ is lateral stem surface free energy, $\sigma_e$ is basal fold-surface free energy, and $j = 2$ in Regime II reflects multiple surface nucleation competing equally with lateral substrate spreading. Moving transport to the left-hand side linearizes Eq. (14.5) into the **LH plot**:
#
# $$\ln G(T) + \frac{U^{\ast}}{R(T - T_{\infty})} = \ln G_0 - K_g\left(\frac{1}{T\ \Delta T\ f}\right). \tag{14.7}$$
#
# ### 2.5 Notation & SI Units Table
#
# | Symbol | Physical Meaning | SI / Package Unit |
# |---|---|---|
# | $\rho$, $\rho_c$, $\rho_a$ | Bulk sample, pure crystal, and pure amorphous densities | $\mathrm{g\ cm^{-3}}$ |
# | $\phi_c$, $X_{c,m}$, $X_{c,\mathrm{DSC}}$ | Volume-fraction, mass-fraction density, and DSC crystallinities | Dimensionless |
# | $X(t)$, $k$, $n$, $t_{1/2}$ | Relative Avrami transformed fraction, rate constant, exponent, and half-time | Dimensionless, $\mathrm{s^{-n}}$, Dimensionless, $\mathrm{s}$ |
# | $N_0$, $G(T)$ | Athermal nucleus number density and radial spherulite growth velocity | $\mathrm{m^{-3}}$, $\mathrm{m\ s^{-1}}$ |
# | $T_m^0$, $T_m(l)$, $T_c$, $\Delta T$ | Equilibrium melting point, lamellar melting point, crystallization $T$, and $T_m^0 - T$ | $\mathrm{K}$ |
# | $l$, $\sigma$, $\sigma_e$, $\Delta h_f$ | Lamellar stem thickness, lateral and fold surface energies, and volumetric fusion enthalpy | $\mathrm{nm}$, $\mathrm{J\ m^{-2}}$, $\mathrm{J\ m^{-2}}$, $\mathrm{J\ m^{-3}}$ |
# | $\gamma$, $U^{\ast}$, $T_{\infty}$, $K_g$ | Thickening ratio, LH transport barrier, mobility floor $T_g - 30\ \mathrm{K}$, and nucleation constant | Dimensionless, $\mathrm{J\ mol^{-1}}$, $\mathrm{K}$, $\mathrm{K^2}$ |
#
# ---
#
# ## 3. Inside the Algorithm
#
# We execute and verify three transparent numerical experiments against `polyphys.crystallization`:
# 1. **Tier 1 — 3D Periodic Poisson-Impingement Simulation vs Analytical Avrami Law:** Place $N_{\mathrm{nuc}} = 180$ random athermal nuclei inside a unit periodic cube $[0, 1)^3$ with $N_0 = 180$ and $G = 1$, compute minimum periodic Euclidean distance $r_{\min}(\mathbf{x})$ across a $24^3 = 13{,}824$-node lattice averaged over $12$ independent realizations, and verify convergence to `Avrami(k=avrami_rate_constant_spherulites(G, N_0), n=3.0)` across $X \in [0, 1]$.
# 2. **Tier 2 — Windowed Double-Log Avrami Fit under Secondary Crystallization:** Generate isothermal DSC data for isotactic polypropylene (iPP) at $T_c = 130\ ^{\circ}\mathrm{C}$ combining $93\%$ primary Avrami growth at $n = 3.0$ and $t_{1/2} = 210\ \mathrm{s}$ with $7\%$ slow secondary lamellar infilling at $\tau_{\mathrm{sec}} = 1600\ \mathrm{s}$ and $0.8\%$ noise, verifying `fit_avrami` parameter recovery inside $0.03 < X < 0.80$.
# 3. **Tier 1 & Tier 2 — Hoffman–Weeks Extrapolation and Lauritzen–Hoffman Bell-Curve Inversion:** Recover $(T_m^0, \gamma)$ from six noisy iPP DSC melting points via `fit_hoffman_weeks`, invert $(G_0, K_g)$ and fold surface energy $\sigma_e$ from noisy optical-microscopy growth rates via Eq. (14.7) and `nucleation_constant` in Regime II where $j = 2$, and locate the maximum crystallization rate temperature $T_{\max}$ between $T_g$ and $T_m^0$ via `minimize_scalar`.
#
# > **Numerical Watch-Outs:**
# > - **Restrict double-log Avrami fits to $0.03 < X < 0.80$:** For $X \to 0$, baseline integration noise is amplified by $\ln(-\ln(1 - X)) \approx \ln X \to -\infty$; for $X > 0.80$, slow secondary crystallization inside intraspherulitic amorphous stacks flattens $X(t)$ and biases the fitted exponent $n$ downward.
# > - **Unit consistency in Gibbs–Thomson and $K_g$:** `polyphys.crystallization` accepts lamellar thickness $l$ and stem width $b_0$ in $\mathrm{nm}$ and converts internally by $10^{-9}\ \mathrm{m/nm}$, while $\sigma, \sigma_e$ are in $\mathrm{J\ m^{-2}}$ and $\Delta h_f$ is in $\mathrm{J\ m^{-3}}$.
# > - **Hoffman–Weeks lever-arm amplification:** Because $T_m^0 = i_{\mathrm{HW}} / (1 - s_{\mathrm{HW}})$ divides by $1 - 1/\gamma$, small errors in fitted slope $s_{\mathrm{HW}} = 1/\gamma$ over a narrow $25\ \mathrm{K}$ $T_c$ window amplify when extrapolating $45\ \mathrm{K}$ upward to $T_m = T_c$.

# %%
import math
from polyphys.constants import K_B, R_GAS
from polyphys.crystallization import (
    Avrami,
    avrami_from_half_time,
    avrami_rate_constant_spherulites,
    crystallinity_from_density,
    crystallinity_from_dsc,
    fit_avrami,
    fit_hoffman_weeks,
    hoffman_weeks,
    lauritzen_hoffman_growth,
    nucleation_constant,
    volume_crystallinity_from_density,
)
from polyphys.solvers import linear_fit, minimize_scalar

# 0. Quick Tier 1 two-phase density vs volume crystallinity check on HDPE
xc_mass_pe = crystallinity_from_density(0.952, 1.000, 0.853)
xc_vol_pe = volume_crystallinity_from_density(0.952, 1.000, 0.853)
xc_dsc_pe = crystallinity_from_dsc(193.0, 293.0)
assert xc_mass_pe > xc_vol_pe > xc_dsc_pe

# 1. Tier 1: 3D periodic Poisson-impingement simulation vs analytical Avrami (n = 3, k = 4*pi/3 * N0 * G^3)
rng14 = np.random.default_rng(202614)
n_nuc, g_sim = 180, 1.0
k_av_exact = avrami_rate_constant_spherulites(g_sim, float(n_nuc))
av_sim_exact = Avrami(k=k_av_exact, n=3.0)

grid_1d = (np.arange(24) + 0.5) / 24.0
gx, gy, gz = np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij")
pts_3d = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])  # (13824, 3)

t_mc = np.linspace(0.015, 0.165, 13)
x_mc_accum = np.zeros_like(t_mc)
n_trials = 12
for _ in range(n_trials):
    nuclei = rng14.random((n_nuc, 3))
    # Minimum periodic squared distance from all lattice points to the 180 nuclei
    min_r2 = np.full(pts_3d.shape[0], np.inf)
    for chunk_start in range(0, n_nuc, 45):
        sub_nuc = nuclei[chunk_start : chunk_start + 45]
        diff = np.abs(pts_3d[:, None, :] - sub_nuc[None, :, :])
        diff = np.minimum(diff, 1.0 - diff)
        r2_chunk = np.sum(diff**2, axis=2)
        min_r2 = np.minimum(min_r2, np.min(r2_chunk, axis=1))
    r_min_pts = np.sqrt(min_r2)
    x_mc_accum += np.array([np.mean(r_min_pts <= g_sim * tv) for tv in t_mc])

x_mc_mean = x_mc_accum / n_trials
x_av_theory = np.array([av_sim_exact.fraction(float(tv)) for tv in t_mc])
mc_l_inf_err = float(np.max(np.abs(x_mc_mean - x_av_theory)))
assert mc_l_inf_err < 7e-3

# 2. Tier 2: Windowed double-log Avrami fit on synthetic iPP DSC data with secondary tail
av_true_130 = avrami_from_half_time(210.0, 3.0)
t_dsc = np.linspace(25.0, 580.0, 24)
x_dsc_raw = 0.93 * np.array([av_true_130.fraction(float(t)) for t in t_dsc]) + 0.07 * (1.0 - np.exp(-t_dsc / 1600.0))
x_dsc_obs = np.clip(x_dsc_raw * (1.0 + 0.008 * rng14.standard_normal(t_dsc.size)), 1e-4, 0.999)

win_mask = (x_dsc_obs > 0.03) & (x_dsc_obs < 0.80)
fit_win = fit_avrami(t_dsc[win_mask].tolist(), x_dsc_obs[win_mask].tolist())
fit_full = fit_avrami(t_dsc.tolist(), x_dsc_obs.tolist())
assert abs(fit_win.n - 3.0) < 0.16 and fit_full.n < fit_win.n - 0.25

# 3. Tier 1 & Tier 2: Hoffman-Weeks extrapolation and Lauritzen-Hoffman bell-curve inversion for iPP
tm0_true, tg_ipp, gamma_true = 460.0, 263.0, 2.0
u_star, b0_ipp, dh_v_ipp, sigma_lat = 6280.0, 0.626, 1.96e8, 0.0115
t_inf_ipp = tg_ipp - 30.0

tc_hw = np.array([388.15, 393.15, 398.15, 403.15, 408.15, 413.15])
tm_hw_obs = np.array([hoffman_weeks(float(tc), tm0_true, gamma_true) for tc in tc_hw]) + rng14.normal(0.0, 0.25, tc_hw.size)
tm0_hw_fit, gamma_hw_fit = fit_hoffman_weeks(tc_hw.tolist(), tm_hw_obs.tolist())
assert abs(tm0_hw_fit - tm0_true) < 3.5 and abs(gamma_hw_fit - gamma_true) < 0.15

kg_true = 3.0e5  # K^2 (Regime II, j = 2)
# Scale G0 so G(130 degC = 403.15 K) = 2.0 um/min = (2.0 / 60) * 1e-6 m/s
g0_true = (2.0e-6 / 60.0) / lauritzen_hoffman_growth(403.15, tm0_true, tg_ipp, 1.0, kg_true, u_star)
tc_lh = np.array([391.15, 396.15, 401.15, 406.15, 411.15, 416.15, 421.15])
g_lh_obs = np.array([lauritzen_hoffman_growth(float(t), tm0_true, tg_ipp, g0_true, kg_true, u_star) for t in tc_lh]) * (
    1.0 + 0.03 * rng14.standard_normal(tc_lh.size)
)

f_lh = 2.0 * tc_lh / (tc_lh + tm0_true)
x_lh = 1.0 / (tc_lh * (tm0_true - tc_lh) * f_lh)
y_lh = np.log(g_lh_obs) + u_star / (R_GAS * (tc_lh - t_inf_ipp))
slope_lh, intercept_lh, r2_lh = linear_fit(x_lh.tolist(), y_lh.tolist())
kg_fit = -slope_lh
g0_fit = math.exp(intercept_lh)
assert abs(kg_fit - kg_true) / kg_true < 0.05 and r2_lh > 0.995

sigma_e_fit = (kg_fit * dh_v_ipp * K_B) / (2.0 * b0_ipp * 1e-9 * sigma_lat * tm0_true)
kg_roundtrip = nucleation_constant("II", sigma_lat, sigma_e_fit, b0_ipp, dh_v_ipp, tm0_true)
assert np.isclose(kg_roundtrip, kg_fit, rtol=1e-13)

t_peak_lh = minimize_scalar(
    lambda T: -lauritzen_hoffman_growth(T, tm0_true, tg_ipp, g0_fit, kg_fit, u_star),
    tg_ipp + 10.0,
    tm0_true - 10.0,
    tol=1e-10,
)
g_peak_um_min = lauritzen_hoffman_growth(t_peak_lh, tm0_true, tg_ipp, g0_fit, kg_fit, u_star) * 6.0e7
assert 345.0 < t_peak_lh < 370.0

print(
    f"[Tier 1 Poisson Impingement] 3D periodic lattice vs exact Avrami (n=3) L_inf error = {mc_l_inf_err:.4f}\n"
    f"[Tier 2 Avrami Windowing] 3%<X<80% fit n = {fit_win.n:.2f} (t_1/2 = {fit_win.half_time:.1f} s) vs "
    f"biased full-range n = {fit_full.n:.2f}\n"
    f"[Tier 2 Hoffman-Weeks] Tm0 = {tm0_hw_fit:.1f} K (true {tm0_true:.1f} K), gamma = {gamma_hw_fit:.2f} (true {gamma_true:.2f})\n"
    f"[Tier 2 Lauritzen-Hoffman] K_g = {kg_fit:.3e} K^2 (R^2 = {r2_lh:.4f}), sigma_e = {sigma_e_fit:.3f} J/m^2 | "
    f"peak G_max = {g_peak_um_min:.1f} um/min at T_max = {t_peak_lh:.1f} K ({t_peak_lh - 273.15:.1f} degC)"
)

# %% [markdown]
# ---
#
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 14.1 pairs isothermal Avrami transformation kinetics with the non-monotonic Lauritzen–Hoffman crystallization window. Panel (a) plots Avrami transformation isotherms across three crystallization temperatures alongside the 3D Poisson-impingement verification markers mapped onto the $125\ ^{\circ}\mathrm{C}$ half-time scale, while the inset displays the linearized double-log Avrami diagnostic $\ln[-\ln(1 - X)]$ versus $\ln t$ showing how secondary crystallization bends points above $X = 0.80$ away from the $n = 3$ primary slope. Panel (b) plots the Lauritzen–Hoffman spherulite growth bell curve $G(T)$ spanning $T_{\infty} = T_g - 30\ \mathrm{K}$ to $T_m^0$, with the inset illustrating Hoffman–Weeks extrapolation of $T_m(T_c)$ to the $T_m = T_c$ equilibrium line.

# %%
fig, axes = figure(1, 2)

t_iso_grid = np.geomspace(0.5, 9500.0, 280)
av_125 = avrami_from_half_time(68.0, 3.0)
av_135 = avrami_from_half_time(680.0, 3.0)

# Map dimensionless 3D Poisson simulation times onto the 125 degC half-time scale for direct Tier 1 overlay
t_scale_125 = av_125.half_time / av_sim_exact.half_time
axes[0].semilogx(
    t_iso_grid,
    [av_125.fraction(float(t)) for t in t_iso_grid],
    "-",
    color=COLORS["cobalt"],
    lw=1.7,
    label=r"$125\ ^\circ$C ($n=3$)",
)
axes[0].semilogx(
    t_mc * t_scale_125,
    x_mc_mean,
    "o",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.2,
    ms=4.3,
    label="3D Poisson MC",
)
axes[0].semilogx(
    t_iso_grid,
    [fit_win.fraction(float(t)) for t in t_iso_grid],
    "--",
    color=COLORS["cerulean"],
    lw=1.6,
    label=r"$130\ ^\circ$C fit",
)
axes[0].semilogx(t_dsc[::2], x_dsc_obs[::2], "s", color=COLORS["cerulean"], ms=3.6)
axes[0].semilogx(
    t_iso_grid,
    [av_135.fraction(float(t)) for t in t_iso_grid],
    "-.",
    color=COLORS["crimson"],
    lw=1.6,
    label=r"$135\ ^\circ$C ($n=3$)",
)
axes[0].set(
    xlabel=r"crystallization time $t$ (s)",
    ylabel=r"relative crystallinity $X(t)$",
    xlim=(0.5, 9500.0),
    ylim=(-0.04, 1.06),
)
axes[0].legend(loc="lower left", bbox_to_anchor=(0.01, 0.06), fontsize=6.4)
panel_label(axes[0], "(a)", x=0.04, y=0.94)

# Inset in upper-left empty zone of Panel (a): double-log Avrami linearization
ax_in_a = axes[0].inset_axes([0.16, 0.52, 0.27, 0.32])
ln_t_obs = np.log(t_dsc)
av_y_obs = np.log(-np.log(1.0 - x_dsc_obs))
ax_in_a.plot(ln_t_obs[win_mask], av_y_obs[win_mask], "o", color=COLORS["cobalt"], ms=2.6)
ax_in_a.plot(ln_t_obs[~win_mask], av_y_obs[~win_mask], "x", color=COLORS["crimson"], ms=3.0, mew=0.9)
ln_t_line = np.linspace(3.1, 6.4, 50)
ax_in_a.plot(ln_t_line, math.log(fit_win.k) + fit_win.n * ln_t_line, "-", color=COLORS["cobalt"], lw=1.1)
ax_in_a.set_yticks([-4, 0])
ax_in_a.tick_params(labelsize=6.0)
ax_in_a.set_xlabel(r"$\ln t$", fontsize=6.3, labelpad=1.0)
ax_in_a.set_ylabel(r"$\ln[-\ln(1-X)]$", fontsize=6.1, labelpad=1.5)

# Panel (b): Lauritzen-Hoffman bell curve G(T) between T_g and T_m^0 + Hoffman-Weeks inset
t_bell = np.linspace(t_inf_ipp + 12.0, tm0_true - 3.0, 260)
g_bell_fit = np.array([lauritzen_hoffman_growth(float(t), tm0_true, tg_ipp, g0_fit, kg_fit, u_star) for t in t_bell]) * 6.0e7
g_bell_true = np.array([lauritzen_hoffman_growth(float(t), tm0_true, tg_ipp, g0_true, kg_true, u_star) for t in t_bell]) * 6.0e7

axes[1].axvline(tg_ipp - 273.15, color=COLORS["plum"], ls=":", lw=1.0, label=r"$T_g = -10\ ^\circ$C")
axes[1].axvline(tm0_true - 273.15, color=COLORS["carmine"], ls=":", lw=1.0, label=r"$T_m^0 = 187\ ^\circ$C")
axes[1].plot(t_bell - 273.15, g_bell_true, "--", color=COLORS["cerulean"], lw=1.3, label="true LH")
axes[1].plot(t_bell - 273.15, g_bell_fit, "-", color=COLORS["cobalt"], lw=1.7, label="LH fit")
axes[1].plot(
    tc_lh - 273.15,
    g_lh_obs * 6.0e7,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label="high-$T_c$ data",
)
axes[1].set(
    xlabel=r"temperature $T$ ($^\circ$C)",
    ylabel=r"growth rate $G(T)$ ($\mu$m min$^{-1}$)",
    xlim=(-25.0, 202.0),
    ylim=(-2.0, 74.0),
)
axes[1].legend(loc="upper left", bbox_to_anchor=(0.04, 0.97), fontsize=6.2)
panel_label(axes[1], "(b)", x=0.88, y=0.20)

# Inset in upper-right empty tail zone of Panel (b): Hoffman-Weeks T_m vs T_c intersection
ax_in_b = axes[1].inset_axes([0.62, 0.50, 0.34, 0.37])
tc_ext_c = np.linspace(110.0, 195.0, 60)
ax_in_b.plot(tc_ext_c, tc_ext_c, ":", color="#555555", lw=0.9)
ax_in_b.plot(
    tc_ext_c,
    [hoffman_weeks(tc + 273.15, tm0_hw_fit, gamma_hw_fit) - 273.15 for tc in tc_ext_c],
    "-",
    color=COLORS["cobalt"],
    lw=1.1,
)
ax_in_b.plot(tc_hw - 273.15, tm_hw_obs - 273.15, "o", color=COLORS["crimson"], mfc="white", mew=1.0, ms=3.2)
ax_in_b.plot([tm0_hw_fit - 273.15], [tm0_hw_fit - 273.15], "s", color=COLORS["carmine"], ms=3.6)
ax_in_b.set(xlim=(110.0, 196.0), ylim=(140.0, 196.0))
ax_in_b.tick_params(labelsize=6.0)
ax_in_b.set_xlabel(r"$T_c$ ($^\circ$C)", fontsize=6.3, labelpad=1.0)
ax_in_b.set_ylabel(r"$T_m$ ($^\circ$C)", fontsize=6.3, labelpad=1.0)

show_figure(fig, "14_crystallization_avrami_and_lh")

# %% [markdown]
# **Figure 14.1.** (a) Isothermal Avrami crystallization curves $X(t)$ for isotactic polypropylene at $125$, $130$, and $135\ ^{\circ}\mathrm{C}$, overlaying the 12-realization 3D periodic Poisson-impingement Monte Carlo average (open circles) directly on the analytical $n = 3$ curve; the inset shows the double-logarithmic Avrami plot at $130\ ^{\circ}\mathrm{C}$ where secondary crystallization deflects tail points with $X \ge 0.80$ (crimson crosses) below the primary linear slope. (b) Bell-shaped Lauritzen–Hoffman spherulite growth velocity $G(T)$ bounded between $T_g = -10\ ^{\circ}\mathrm{C}$ and $T_m^0 = 187\ ^{\circ}\mathrm{C}$ and peaking near $84\ ^{\circ}\mathrm{C}$, reconstructed from high-$T_c$ optical growth data (open crimson circles); the inset shows Hoffman–Weeks extrapolation of $T_m(T_c)$ crossing $T_m = T_c$ at $T_m^0$.
#
# ### How to Read Figure 14.1
# - **Panel (a) $125\ ^{\circ}\mathrm{C}$ curve and open circles (Tier 1 — Independent Stochastic-Geometric Verification):** Open circles compute transformed volume fraction directly from minimum periodic Euclidean distances to $180$ Poisson-distributed nuclei on a $24^3$ 3D lattice, matching analytical Eq. (14.2) with $k = \frac{4\pi}{3}N_0 G^3$ to $L_{\infty}$ error $< 7 \times 10^{-3}$.
# - **Panel (a) $130\ ^{\circ}\mathrm{C}$ markers and inset (Tier 2 — Synthetic Inverse Window Audit):** Filled squares and inset circles/crosses come from synthetic primary-plus-secondary crystallization data, demonstrating why `fit_avrami` must be restricted to $0.03 < X < 0.80$.
# - **Panel (b) bell curve and Hoffman–Weeks inset (Tier 2 — Synthetic Parameter Recovery):** Open circles represent noisy high-$T_c$ growth-rate and melting-point observations spanning $118\ \text{to}\ 148\ ^{\circ}\mathrm{C}$; solid cobalt curves show the linearized LH and HW recoveries of $K_g$, $G_0$, and $T_m^0$ extrapolated across the full crystallization window.
#
# ---
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# - **Why PET water bottles are optically transparent whereas slow-cooled PET blocks are opaque white:** Poly(ethylene terephthalate) has $T_g \approx 348\ \mathrm{K}$ at $75\ ^{\circ}\mathrm{C}$ and $T_m^0 \approx 553\ \mathrm{K}$ at $280\ ^{\circ}\mathrm{C}$, with peak Lauritzen–Hoffman growth velocity around $175\ ^{\circ}\mathrm{C}$ of only a few micrometers per minute — two orders of magnitude slower than polyethylene. Rapid chill-roll or blow-mold quenching sweeps the melt across the entire LH bell curve in seconds — before nuclei can grow past visible-light wavelengths around $400\ \mathrm{nm}$ — locking PET into a transparent amorphous glass. Linear polyethylene with $T_g \approx 150\ \mathrm{K}$ and peak $G > 10^3\ \mathrm{\mu m/min}$ cannot be quenched to an amorphous glass at ordinary processing cooling rates.
# - **Why non-integer Avrami exponents in the range $2.3 \le n \le 3.6$ are routine experimentally:** Real melts rarely obey pure athermal $n = 3$ or pure homogeneous sporadic $n = 4$ nucleation simultaneously everywhere; mixed heterogeneous nucleation barriers, transient thermal lag right after cooling to $T_c$, sheaf-like early lamellar branching prior to full spherical symmetry, and intraspherulitic secondary infilling all shift the empirical slope $d\ln[-\ln(1 - X)]/d\ln t$ away from exact integers.
#
# > **Self-Check Question 1:** At fixed crystallization temperature $T_c$ slightly below $T_m^0$, adding $0.2\ \mathrm{wt}\%$ of a commercial nucleating agent increases athermal nucleus density $N_0$ by a factor of $1000$ without altering segmental mobility or lamellar growth speed $G(T_c)$. By what factor does the crystallization half-time $t_{1/2}$ decrease, and how does final spherulite diameter change?
# >
# > *Answer:* For 3D athermal spherulites with $n = 3$, $k = \frac{4\pi}{3}N_0 G^3 \propto N_0$, so $t_{1/2} = (\ln 2 / k)^{1/3} \propto N_0^{-1/3}$: increasing $N_0$ by $10^3$ shortens molding cycle half-time by a factor of $10$ and reduces mean impinged spherulite diameter $d_{\mathrm{sph}} \sim N_0^{-1/3}$ by the same factor of $10$, often improving optical clarity and impact toughness.
#
# > **Self-Check Question 2:** Why does annealing a semicrystalline polymer for several hours at a temperature $T_{\mathrm{ann}}$ between its original $T_c$ and $T_m$ raise its subsequent DSC melting peak?
# >
# > *Answer:* At $T_{\mathrm{ann}} > T_c$, chain sliding inside crystalline stems — especially in $\alpha$-mobile crystals such as PE and iPP — allows thin lamellae of initial thickness $l_0$ to thicken toward larger $l > l_0$ so as to reduce total basal fold-surface area $2\sigma_e / l$. By Gibbs–Thomson Eq. (14.3), increasing $l$ directly reduces melting-point depression $2\sigma_e T_m^0 / (\Delta h_f l)$, shifting $T_m(l)$ upward.
#
# ---
#
# ## 6. Exercises
#
# 1. **Verify:** Prove algebraically and verify numerically across $\rho \in [0.86, 0.99]\ \mathrm{g\ cm^{-3}}$ for polyethylene with $\rho_a = 0.853$ and $\rho_c = 1.000\ \mathrm{g\ cm^{-3}}$ that `crystallinity_from_density` and `volume_crystallinity_from_density` satisfy $X_{c,m} - \phi_c = \phi_c(1 - \phi_c)(\rho_c - \rho_a)/\rho \ge 0$ identically. Then verify `lamellar_thickness_from_tm(gibbs_thomson(l, ...)) == l` to machine precision across $l \in [6, 40]\ \mathrm{nm}$ and recover $(T_m^0, \sigma_e)$ via `fit_gibbs_thomson`.
# 2. **Diagnose:** Quantify the extrapolation sensitivity of Hoffman–Weeks Eq. (14.4): holding the data centroid $(\bar{T}_c, \bar{T}_m)$ fixed on the iPP dataset over $T_c \in [115, 140]\ ^{\circ}\mathrm{C}$, perturb the fitted slope $s = 1/\gamma$ by $\pm 0.05$ and compute the resulting shift in extrapolated $T_m^0 = (\bar{T}_m - s\bar{T}_c)/(1 - s)$, explaining geometrically why a small slope uncertainty produces a multi-kelvin $T_m^0$ shift.
# 3. **Extend:** Compare equilibrium thermodynamic melting-point depression of linear polyethylene with $T_m^0 = 418.7\ \mathrm{K}$, $\Delta H_u = 8200\ \mathrm{J/mol}$ per $\mathrm{C_2H_4}$ repeat unit, and $V_u = 32.9\ \mathrm{cm^3/mol}$ across two distinct molecular mechanisms: (a) swelling by a small-molecule solvent via `melting_point_depression_diluent` with $V_1 = 105\ \mathrm{cm^3/mol}$, comparing an athermal good solvent of $\chi = 0.0$ against a marginal solvent of $\chi = 0.45$ over $\phi_1 \in [0, 0.60]$, and (b) statistical incorporation of non-crystallizable short-chain branches via `melting_point_depression_copolymer` — such as 1-octene comonomer in LLDPE — over comonomer mole fraction $1 - X_A \in [0, 0.16]$.
#
# [Executed worked solutions](../../solutions/part4_transitions_design/14_semicrystalline_polymers_and_kinetics_solutions.ipynb) · [Notation](../../docs/notation.md)
