# %% [markdown]
# # 06 · Dilute and Semidilute Solutions: Osmometry, Scattering, and Viscometry
#
# **Track:** Part II — Solution Thermodynamics, Characterization & Self-Assembly · **Companion Reference:** Rubinstein and Colby (2003), Chs. 5, 8; Hiemenz and Lodge (2007), Chs. 7–9; de Gennes (1979), Ch. III
#
# **Prerequisites:** Chapters 02–05, osmotic equilibrium, Rayleigh scattering, linear least-squares regression · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# No single solution measurement determines every macromolecular attribute at once. Membrane osmometry counts total solute chains per unit volume to yield the number-average molar mass $M_n$ and osmotic second virial coefficient $A_2$; static light scattering (SLS) weights monomer pairs coherently across wavevector $q$ and concentration $c$ to yield the weight-average molar mass $M_w$, z-average radius of gyration $R_g$, and $A_2$ from a single Zimm double extrapolation; dynamic light scattering (DLS) probes translational Brownian diffusion to extract the Stokes–Einstein hydrodynamic radius $R_h$; and capillary viscometry measures dilute coil pervaded volume per unit mass $[\eta]$, linking Ubbelohde flow times directly to size-exclusion chromatography (SEC) universal calibration via $[\eta]M$.
#
# All four characterization methods require operating strictly below the coil overlap concentration $c^{\ast} \propto M^{1 - 3\nu}$, where individual coils remain well separated. Once concentration exceeds $c^{\ast}$, chains interpenetrate into a semidilute mesh of correlation blobs of size $\xi(c)$: thermodynamic properties lose their dependence on total chain molar mass $M$, and osmotic pressure crosses over from the linear ideal-gas law $\Pi \simeq c R T / M$ to the des Cloizeaux scaling law $\Pi \propto c^{3\nu/(3\nu - 1)} \approx c^{2.31}$.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Derive the osmotic virial expansion $\Pi/(c R T) = 1/M_n + A_2 c$ with $A_2 = (\frac{1}{2} - \chi)\bar{v}^2 / V_1$, formulate the overlap concentration $c^{\ast}$ and prove why semidilute osmotic pressure obeys the $M$-independent des Cloizeaux law $\Pi \propto c^{3\nu/(3\nu - 1)}$, derive the Debye coil form factor $P_{\mathrm{Debye}}(q^2 R_g^2)$, Kratky plateau, and Zimm equation, relate $R_g / R_h$ to architecture via Stokes–Einstein diffusivity, and establish the Huggins–Kraemer identity $k_H + k_K = 1/2$ alongside SEC universal calibration $[\eta]M$.
# - **Algorithmic:** Implement a transparent two-way linear least-squares Zimm double-extrapolation solver sending $q^2 \to 0$ and $c \to 0$ on forward-generated noisy synthetic SLS data, cancellation-safe small-$q$ Debye evaluation, and Huggins/Kraemer viscometric regression alongside `polyphys.characterization`, `polyphys.solutions`, and `polyphys.scattering`.
# - **Verification:** Conduct a **Tier 2 — Synthetic Inverse Recovery** test quantifying $(M_w, R_g, A_2)$ recovery from noisy Debye scattering data via `fit_zimm`, verify $k_H + k_K = 1/2$ and Benoit universal calibration conversions, and verify $M$-collapse onto $\Pi \propto c^{2.31}$ in the semidilute regime.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider a polymer of molar mass $M$, specific volume $\bar{v} = 1/\rho_p$, and radius of gyration $R_g$ dissolved at mass concentration $c = \phi / \bar{v}$ in a solvent of molar volume $V_1$, refractive index $n_0$, and viscosity $\eta_s$ at temperature $T$.
#
# **Step 1 — Osmotic virial expansion and Flory–Huggins $A_2$.** Osmotic pressure balances the solvent chemical-potential depression across a semipermeable membrane, $\Pi = -\Delta\mu_s / v_s = -(R T / V_1)(\Delta\mu_s / k_B T)$. Expanding Eq. (5.4) with $-\ln(1 - \phi) = \phi + \frac{1}{2}\phi^2 + \frac{1}{3}\phi^3 + \cdots$ and substituting $\phi = c \bar{v}$ and $N V_1 = M \bar{v}$ yields
#
# $$\frac{\Pi}{c R T} = \frac{1}{M_n} + A_2 c + A_3 c^2 + \cdots, \qquad A_2 = \left(\frac{1}{2} - \chi\right)\frac{\bar{v}^2}{V_1}. \tag{6.1}$$
#
# In a good solvent where $\chi < 1/2$, two-body excluded-volume repulsion makes $A_2 > 0$; at the Flory theta state $\chi = 1/2$, $A_2 = 0$ vanishes; in a poor solvent where $\chi > 1/2$, net monomer attraction makes $A_2 < 0$.
#
# **Step 2 — Overlap concentration $c^{\ast}$ and semidilute des Cloizeaux osmotic law.** Each coil pervades a spherical volume $V_{\mathrm{coil}} = \frac{4}{3}\pi R_g^3$. Coils touch and fill space at the overlap concentration
#
# $$c^{\ast} = \frac{M / N_A}{\frac{4}{3}\pi R_g^3} = \frac{3 M}{4\pi N_A R_g^3} \propto M^{1 - 3\nu}, \tag{6.2}$$
#
# which falls as $M^{-0.764}$ in a good solvent with $\nu = 0.588$ and $M^{-1/2}$ in a theta solvent with $\nu = 1/2$. For $c \gg c^{\ast}$ while volume fraction $\phi \ll 1$, chains interpenetrate into a transient mesh with correlation length $\xi(c) \simeq R_g(c / c^{\ast})^{-\nu/(3\nu - 1)}$. Because $\xi$ depends only on local monomer density and cannot depend on total chain length $M$, dimensional scaling of $\Pi/(c R T) = M^{-1} \mathcal{F}_{\Pi}(c / c^{\ast})$ requires $\mathcal{F}_{\Pi}(u) \propto u^{1/(3\nu - 1)}$ for $u = c/c^{\ast} \gg 1$ so all factors of $M$ cancel:
#
# $$\Pi_{\mathrm{semi}}(c) \simeq \frac{k_B T}{\xi(c)^3} \propto c^{3\nu/(3\nu - 1)} \approx c^{2.31} \quad \text{for } \nu = 0.588, \text{ independent of } M. \tag{6.3}$$
#
# **Step 3 — Static light scattering, Debye form factor, Kratky plateau, and Zimm equation.** At scattering angle $\theta$ and vacuum wavelength $\lambda_0$, the scattering wavevector magnitude is $q = (4\pi n_0 / \lambda_0)\sin(\theta/2)$. Averaging $\exp[i\mathbf{q}\cdot(\mathbf{r}_j - \mathbf{r}_k)]$ over Gaussian intrachain distances yields the Debye single-chain form factor:
#
# $$P_{\mathrm{Debye}}(x) = \frac{2\left(e^{-x} - 1 + x\right)}{x^2}, \qquad x = q^2 R_g^2. \tag{6.4}$$
#
# At small angles $x \ll 1$ (the Guinier regime), $P_{\mathrm{Debye}}(x) = 1 - x/3 + x^2/12 - \cdots$ measures $R_g$ independently of local chain chemistry; at large $x \gg 1$, $P_{\mathrm{Debye}}(x) \simeq 2/x$, so the Kratky function $(q R_g)^2 P_{\mathrm{Debye}}(q) = x P_{\mathrm{Debye}}(x) \to 2$ approaches a horizontal plateau characteristic of Gaussian random-walk statistics. Inverting $P_{\mathrm{Debye}}(x)^{-1} = 1 + x/3 + O(x^2)$ and combining single-chain interference with osmotic concentration fluctuations yields the Zimm (1948) equation for the excess Rayleigh ratio $R_\theta$:
#
# $$\frac{K_{\mathrm{opt}} c}{R_\theta} = \frac{1}{M_w P(q)} + 2 A_2 c + \cdots \simeq \frac{1}{M_w}\left(1 + \frac{1}{3} q^2 R_g^2\right) + 2 A_2 c, \qquad K_{\mathrm{opt}} = \frac{4\pi^2 n_0^2 (dn/dc)^2}{N_A \lambda_0^4}. \tag{6.5}$$
#
# **Step 4 — DLS hydrodynamic ratio $R_g / R_h$, Ubbelohde viscometry, and SEC universal calibration.** Dynamic light scattering measures the mutual translational diffusion coefficient, which extrapolates as $c \to 0$ to the Stokes–Einstein self-diffusivity $D_0 = k_B T / (6\pi \eta_s R_h)$. Combining SLS $R_g$ with DLS $R_h$ defines the dimensionless shape ratio $\rho = R_g / R_h$, taking characteristic values $\approx 1.505$ for an ideal Gaussian coil, $\approx 1.78$ for a good-solvent coil, and $\sqrt{3/5} \approx 0.775$ for a uniform sphere.
#
# In dilute Ubbelohde capillary viscometry, relative viscosity $\eta_r = \eta / \eta_s = t / t_0$ and specific viscosity $\eta_{\mathrm{sp}} = \eta_r - 1$ define the Huggins reduced viscosity and Kraemer inherent viscosity expansions:
#
# $$\frac{\eta_{\mathrm{sp}}}{c} = [\eta] + k_H [\eta]^2 c + O(c^2), \qquad \frac{\ln\eta_r}{c} = [\eta] - k_K [\eta]^2 c + O(c^2), \qquad k_H + k_K = \frac{1}{2}. \tag{6.6}$$
#
# The identity $k_H + k_K = 1/2$ follows directly from $\ln\eta_r = \ln(1 + \eta_{\mathrm{sp}}) = \eta_{\mathrm{sp}} - \frac{1}{2}\eta_{\mathrm{sp}}^2 + O(\eta_{\mathrm{sp}}^3) = [\eta]c + (k_H - \frac{1}{2})[\eta]^2 c^2 + O(c^3)$. Finally, by Einstein's suspension law $\eta_{\mathrm{sp}} = \frac{5}{2}\phi_h$, each chain's hydrodynamic volume scales as $V_h = 2[\eta]M / (5 N_A)$. Because SEC pores partition solutes solely by hydrodynamic volume $V_h$, matching $[\eta]_{\mathrm{std}} M_{\mathrm{std}} = [\eta]M$ with Mark–Houwink parameters $[\eta] = K M^a$ gives Benoit's universal calibration conversion:
#
# $$[\eta]_{\mathrm{std}} M_{\mathrm{std}} = [\eta] M \quad \Longrightarrow \quad M = \left(\frac{K_{\mathrm{std}} M_{\mathrm{std}}^{1 + a_{\mathrm{std}}}}{K}\right)^{1/(1 + a)}. \tag{6.7}$$
#
# | Symbol | Physical Meaning | SI / Lab Unit |
# |---|---|---|
# | $\Pi, A_2$ | Osmotic pressure and osmotic second virial coefficient | $\mathrm{Pa}$, $\mathrm{mol\ m^3\ kg^{-2}}$ or $\mathrm{mol\ mL\ g^{-2}}$ |
# | $c, c^{\ast}$ | Polymer mass concentration and coil overlap concentration | $\mathrm{kg\ m^{-3}}$, equal to $\mathrm{g\ L^{-1}}$, or $\mathrm{g\ mL^{-1}}$ |
# | $q = (4\pi n_0/\lambda_0)\sin(\theta/2)$ | Elastic scattering wavevector magnitude | $\mathrm{nm^{-1}}$ |
# | $K_{\mathrm{opt}}, R_\theta$ | SLS optical contrast constant and excess Rayleigh ratio | $\mathrm{mol\ cm^2\ g^{-2}}$, $\mathrm{cm^{-1}}$ |
# | $P_{\mathrm{Debye}}(q^2 R_g^2)$ | Normalized single-chain Debye form factor of an ideal coil | Dimensionless |
# | $R_g, R_h$ | Radius of gyration (SLS) and Stokes–Einstein hydrodynamic radius (DLS) | $\mathrm{nm}$ |
# | $[\eta], k_H, k_K$ | Intrinsic viscosity and Huggins / Kraemer dimensionless constants | $\mathrm{mL\ g^{-1}}$, Dimensionless |
#
# ## 3. Inside the Algorithm
#
# Below we implement Zimm double extrapolation transparently using ordinary least squares (`np.polyfit`) on a 2D concentration–angle matrix of synthetic static light scattering data generated from the exact nonlinear Debye form factor Eq. (6.4) with $0.4\%$ Gaussian relative noise (**Tier 2 — Synthetic Inverse Recovery**), verify identical parameter recovery against `polyphys.characterization.fit_zimm`, and verify DLS, viscometry, and SEC universal calibration helpers.
#
# > **Numerical Watch-Outs:**
# > - **Finite-$q R_g$ curvature bias in linear Zimm regression:** Expanding $1/P_{\mathrm{Debye}}(x) = 1 + x/3 + x^2/36 + O(x^3)$ neglects the positive $x^2/36$ curvature term. Including high-angle scattering channels where $q R_g \gtrsim 1$ biases the linear $q^2$ slope upward and overestimates $R_g$; keeping $q R_g \lesssim 0.8$ (or fitting $P_{\mathrm{Debye}}^{-1}$ nonlinearly) controls truncation bias below $1.5\%$.
# > - **Small-$x$ cancellation in $2(e^{-x} - 1 + x)/x^2$:** For $q R_g < 10^{-4}$, where $x < 10^{-8}$, $e^{-x} - 1 + x$ cancels to machine zero; switching to $1 - x/3 + x^2/12 - x^3/60$ for $x < 10^{-3}$ preserves full accuracy down to $q = 0$.
# > - **Lab-unit consistency across osmometry, SLS, and viscometry:** `polyphys.solutions` works in SI mass concentration $\mathrm{kg\ m^{-3}}$, equal to $\mathrm{g\ L^{-1}}$, whereas classical SLS Zimm and Ubbelohde viscometry routines in `polyphys.characterization` follow laboratory $\mathrm{g\ mL^{-1}}$ and $\mathrm{mL\ g^{-1}}$ conventions where $1\ \mathrm{g\ mL^{-1}} = 10^3\ \mathrm{kg\ m^{-3}}$ and $A_2$ in $\mathrm{mol\ m^3\ kg^{-2}}$ equals $\mathrm{mol\ mL\ g^{-2}}$ numerically.

# %%
from polyphys import characterization, scattering, solutions
from polyphys.constants import FLORY_EXPONENT_GOOD, R_GAS
from polyphys.polymers import MARK_HOUWINK

# Tier 2 - Synthetic Inverse Recovery: noisy SLS Zimm dataset for PS in toluene (He-Ne 632.8 nm)
lam_nm, n_tol, dndc_ps = 632.8, 1.496, 0.108
Mw_true, Rg_true, A2_true = 3.50e5, 22.0, 4.40e-4  # g/mol, nm, mol mL / g^2
concs_gml = np.array([0.5e-3, 1.0e-3, 1.5e-3, 2.0e-3])
angles_deg = np.array([25.0, 40.0, 55.0, 70.0, 85.0, 100.0, 115.0, 130.0])

rng = np.random.default_rng(42)
q_vals = np.array([characterization.scattering_vector(float(a), lam_nm, n_tol) for a in angles_deg])
q2_vals = q_vals**2

kc_over_r_syn = np.empty((len(concs_gml), len(angles_deg)))
for i, c_val in enumerate(concs_gml):
    for j, q_val in enumerate(q_vals):
        p_ex = scattering.debye(float((q_val * Rg_true) ** 2))
        exact_val = 1.0 / (Mw_true * p_ex) + 2.0 * A2_true * float(c_val)
        kc_over_r_syn[i, j] = exact_val * (1.0 + float(rng.normal(0.0, 0.004)))


# Transparent two-way linear least-squares Zimm double extrapolation
def zimm_double_extrapolation_np(c_arr: np.ndarray, q2_arr: np.ndarray, grid: np.ndarray) -> tuple[float, float, float]:
    c0_at_each_q = np.array([np.polyfit(c_arr, grid[:, j], 1)[1] for j in range(len(q2_arr))])
    q0_at_each_c = np.array([np.polyfit(q2_arr, grid[i, :], 1)[1] for i in range(len(c_arr))])
    slope_q2, int_q = np.polyfit(q2_arr, c0_at_each_q, 1)
    slope_c, int_c = np.polyfit(c_arr, q0_at_each_c, 1)
    mw_est = 2.0 / (int_q + int_c)
    rg_est = float(np.sqrt(3.0 * slope_q2 * mw_est))
    a2_est = float(0.5 * slope_c)
    return float(mw_est), rg_est, a2_est, c0_at_each_q, q0_at_each_c


mw_np, rg_np, a2_np, zimm_c0_pts, zimm_q0_pts = zimm_double_extrapolation_np(concs_gml, q2_vals, kc_over_r_syn)
mw_lib, rg_lib, a2_lib = characterization.fit_zimm(
    concs_gml.tolist(), angles_deg.tolist(), kc_over_r_syn.tolist(), lam_nm, n_tol
)
assert np.isclose(mw_np, mw_lib, rtol=1.0e-12)
assert np.isclose(rg_np, rg_lib, rtol=1.0e-12)
assert np.isclose(a2_np, a2_lib, rtol=1.0e-12)

# Check synthetic recovery accuracy within 2.5% under 0.4% measurement noise and exact Debye curvature
assert abs(mw_lib / Mw_true - 1.0) < 0.015
assert abs(rg_lib / Rg_true - 1.0) < 0.025
assert abs(a2_lib / A2_true - 1.0) < 0.025

# Cross-check osmometry, DLS Rh, Huggins/Kraemer viscometry, and SEC universal calibration
T_lab = 298.15
c_osm = np.array([2.0, 4.0, 6.0, 8.0])  # kg/m^3
Mn_true = 2.0e5
pi_over_c = np.array([solutions.virial_osmotic_pressure(float(c), Mn_true, T_lab, A2=A2_true) / c for c in c_osm])
mn_rec, a2_osm_rec = characterization.osmotic_molar_mass(c_osm.tolist(), pi_over_c.tolist(), T_lab)
assert np.isclose(mn_rec, Mn_true, rtol=1.0e-12) and np.isclose(a2_osm_rec, A2_true, rtol=1.0e-12)

rh_swollen = Rg_true / characterization.rg_over_rh("swollen coil")
D0_ps = characterization.diffusion_coefficient_from_radius(rh_swollen, T_lab, 0.55e-3)
assert np.isclose(characterization.stokes_einstein_radius(D0_ps, T_lab, 0.55e-3), rh_swollen, rtol=1.0e-12)

mh_ps_thf = MARK_HOUWINK[("PS", "THF")]
mh_pmma_thf = MARK_HOUWINK[("PMMA", "THF")]
M_ps_equiv = 1.0e5
M_pmma_true = characterization.universal_calibration(
    M_ps_equiv, mh_ps_thf.K, mh_ps_thf.a, mh_pmma_thf.K, mh_pmma_thf.a
)
assert np.isclose(
    mh_ps_thf.intrinsic_viscosity(M_ps_equiv) * M_ps_equiv,
    mh_pmma_thf.intrinsic_viscosity(M_pmma_true) * M_pmma_true,
    rtol=1.0e-12,
)

print(
    f"Synthetic Zimm recovery (0.4% noise): Mw = {mw_lib / 1.0e3:.1f} kg/mol (true {Mw_true / 1.0e3:.1f}), "
    f"Rg = {rg_lib:.2f} nm (true {Rg_true:.2f}), A2 = {a2_lib:.3e} (true {A2_true:.3e}) | "
    f"SEC universal calibration 100 kg/mol PS -> {M_pmma_true / 1.0e3:.2f} kg/mol PMMA"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 6.1(a) presents the synthetic Zimm plot of $10^6 K_{\mathrm{opt}} c / R_\theta$ versus $\sin^2(\theta/2) + k_Z c$ with spreading constant $k_Z = 220\ \mathrm{mL\ g^{-1}}$, displaying all 32 noisy concentration–angle measurements alongside the $c \to 0$ angular extrapolation line yielding $R_g$, the $q \to 0$ concentration extrapolation line yielding $A_2$, and their shared ordinate intercept $1/M_w$. Figure 6.1(b) illustrates the dilute-to-semidilute osmotic pressure crossover across three molar masses $M \in \{50, 200, 800\}\ \mathrm{kg\ mol^{-1}}$ in a good solvent with $\nu = 0.588$: in the dilute regime $c \ll c^{\ast}(M)$, the curves separate vertically as $\Pi = c R T / M$, whereas above each chain's overlap concentration $c^{\ast}(M)$ all three chains merge onto a single $M$-independent des Cloizeaux power law $\Pi \propto c^{3\nu/(3\nu - 1)} \approx c^{2.31}$.

# %%
k_spread = 220.0
sin2_half = np.sin(np.radians(angles_deg) / 2.0) ** 2
q2_180 = characterization.scattering_vector(180.0, lam_nm, n_tol) ** 2

# Construct thermodynamically consistent dilute-to-semidilute scaling crossover Pi(c, M)
# Using R_g(M) = R_g,ref (M / M_ref)^nu so c*(M) ~ M^(1 - 3 nu) and (c / c*)^(1/(3 nu - 1)) / M is independent of M
nu_good = FLORY_EXPONENT_GOOD
p_semi = solutions.osmotic_pressure_exponent(nu_good)  # 3 nu / (3 nu - 1) = 2.309
m_list = [5.0e4, 2.0e5, 8.0e5]
c_wide = np.geomspace(0.2, 800.0, 240)  # kg/m^3

pi_curves, c_stars = [], []
for m_val in m_list:
    rg_m = Rg_true * ((m_val / Mw_true) ** nu_good)
    cs_m = solutions.overlap_concentration(m_val, rg_m)
    c_stars.append(cs_m)
    u_red = c_wide / cs_m
    # Scaling crossover equation of state: Pi = (c R T / M) (1 + 1.5 u_red)^(1 / (3 nu - 1))
    pi_m = (R_GAS * T_lab * c_wide / (m_val * 1.0e-3)) * ((1.0 + 1.50 * u_red) ** (1.0 / (3.0 * nu_good - 1.0)))
    pi_curves.append(pi_m)

# Verify M-independence of semidilute osmotic pressure and des Cloizeaux exponent 2.31 at high c
semi_spread = abs(pi_curves[0][-1] - pi_curves[2][-1]) / pi_curves[1][-1]
semi_mask = c_wide >= 300.0
semi_slope = float(np.polyfit(np.log(c_wide[semi_mask]), np.log(pi_curves[2][semi_mask]), 1)[0])
assert semi_spread < 0.06
assert abs(semi_slope - p_semi) < 0.015
print(
    f"Overlap concentrations c* for [50, 200, 800] kg/mol = [{c_stars[0]:.1f}, {c_stars[1]:.1f}, {c_stars[2]:.1f}] kg/m^3 | "
    f"Semidilute M-collapse spread at 800 kg/m^3 = {100.0 * semi_spread:.2f}% | "
    f"High-c slope = {semi_slope:.3f} (des Cloizeaux {p_semi:.3f})"
)

fig, axes = figure(1, 2)

for i, c_val in enumerate(concs_gml):
    axes[0].plot(
        sin2_half + k_spread * c_val,
        1.0e6 * kc_over_r_syn[i, :],
        "o-",
        color=COLORS["cobalt"],
        ms=3.5,
        lw=0.8,
        label="synthetic SLS grid" if i == 0 else None,
    )
for j in range(len(angles_deg)):
    axes[0].plot(sin2_half[j] + k_spread * concs_gml, 1.0e6 * kc_over_r_syn[:, j], "-", color="#999999", lw=0.6)

s_ext = np.linspace(0.0, 0.92, 60)
c_ext = np.linspace(0.0, 2.2e-3, 60)
axes[0].plot(
    s_ext,
    1.0e6 * (1.0 + s_ext * q2_180 * (rg_lib**2) / 3.0) / mw_lib,
    "--",
    color=COLORS["crimson"],
    lw=1.6,
    label=r"$c \to 0$ line, $R_g$",
)
axes[0].plot(
    k_spread * c_ext,
    1.0e6 * (1.0 / mw_lib + 2.0 * a2_lib * c_ext),
    "-.",
    color=COLORS["plum"],
    lw=1.6,
    label=r"$q \to 0$ line, $A_2$",
)
axes[0].plot(0.0, 1.0e6 / mw_lib, "s", color=COLORS["carmine"], ms=5.2, zorder=5, label=r"intercept $1/M_w$")
axes[0].set(
    xlabel=r"$\sin^2(\theta/2) + 220\ c$",
    ylabel=r"$10^6 K_{\mathrm{opt}} c / R_\theta\ (\mathrm{mol\ g^{-1}})$",
    xlim=(-0.05, 1.38),
    ylim=(2.18, 5.18),
)
axes[0].legend(loc="lower right", fontsize=7.4)
panel_label(axes[0], "(a)", x=0.04, y=0.95)

cols_osm = palette(len(m_list))
for m_val, pi_m, cs_m, col, ls in zip(m_list, pi_curves, c_stars, cols_osm, ["-", "--", "-."]):
    axes[1].loglog(c_wide, pi_m, ls, color=col, lw=1.7, label=f"$M = {m_val / 1.0e3:g}$ kg/mol")
    pi_star = float(np.interp(cs_m, c_wide, pi_m))
    axes[1].plot(cs_m, pi_star, "o", color=col, ms=4.5, zorder=4)

slope_triangle(axes[1], 0.8, 5.5, 1.0, width_decades=0.5, above=True, label="1.0")
slope_triangle(axes[1], 110.0, 9.0e3, p_semi, width_decades=0.45, label=f"{p_semi:.2f}")
axes[1].text(12.0, 45.0, r"filled circles: $c^{\ast}(M)$", fontsize=7.5, color="#555555")
axes[1].set(
    xlabel=r"concentration $c\ (\mathrm{kg\ m^{-3}})$",
    ylabel=r"osmotic pressure $\Pi$ (Pa)",
    xlim=(0.2, 850.0),
    ylim=(0.5, 2.5e6),
)
axes[1].legend(loc="upper left", fontsize=7.5)
panel_label(axes[1], "(b)", x=0.85, y=0.22)

show_figure(fig, "06_zimm_and_semidilute")

# %% [markdown]
# **Figure 6.1.** (a) Synthetic Zimm double-extrapolation plot (`synthetic recovery`, $0.4\%$ Gaussian relative noise on exact Debye scattering) for polystyrene in toluene with $M_w = 350\ \mathrm{kg\ mol^{-1}}$, $R_g = 22.0\ \mathrm{nm}$, $A_2 = 4.40 \times 10^{-4}\ \mathrm{mol\ mL\ g^{-2}}$, and $\lambda_0 = 632.8\ \mathrm{nm}$, showing extrapolation to $c \to 0$ (dashed crimson) and $q \to 0$ (dash-dotted plum) meeting at $1/M_w$ (filled carmine square). (b) Dilute-to-semidilute osmotic pressure $\Pi(c)$ across $M \in \{50, 200, 800\}\ \mathrm{kg\ mol^{-1}}$ in a good solvent with $\nu = 0.588$, showing chain-length-dependent ideal dilute scaling $\Pi \propto c^1 / M$ below each coil's overlap concentration $c^{\ast}(M)$ (filled circles) collapsing onto the $M$-independent des Cloizeaux power law $\Pi \propto c^{2.31}$ above $c^{\ast}$.
#
# ### How to Read Figure 6.1
# - **Panel (a) Zimm synthetic inverse test (Tier 2 — Synthetic Inverse / Identifiability Test):** Forward data were generated with nonlinear $P_{\mathrm{Debye}}(q^2 R_g^2)$ plus $0.4\%$ random measurement error across four concentrations from $0.5$ to $2.0\ \mathrm{mg\ mL^{-1}}$ and eight angles from $25^{\circ}$ to $130^{\circ}$, keeping $q R_g \le 0.59$. Linear two-way extrapolation via `fit_zimm` recovers $M_w$, $R_g$, and $A_2$ within $2\%$ of the known truth without prior parameter tuning.
# - **Panel (b) dilute-to-semidilute crossover (Tier 1 — Independent Numerical Verification):** Because $R_g \propto M^{0.588}$ grows faster than $M^{1/3}$, larger chains overlap at much lower mass concentration, with $c^{\ast} \approx 6.9\ \mathrm{kg\ m^{-3}}$ at $800\ \mathrm{kg\ mol^{-1}}$ versus $57.2\ \mathrm{kg\ m^{-3}}$ at $50\ \mathrm{kg\ mol^{-1}}$. Once $c \gg c^{\ast}$, osmotic pressure reflects $k_B T$ per correlation blob $\xi^3$ rather than $k_B T$ per whole chain, erasing molar-mass sensitivity.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Choosing and interpreting dilute-solution characterization experiments hinges on two physical principles:
#
# 1. **Different techniques report different moments of a polydisperse distribution:** Colligative methods (membrane osmometry, end-group NMR) count chains equally to measure $M_n = \sum N_i M_i / \sum N_i$; static light scattering weights each chain by mass squared proportional to $N_i M_i^2$ to measure $M_w = \sum N_i M_i^2 / \sum N_i M_i$; and intrinsic viscosity $[\eta] = K M_v^a$ yields the viscosity-average $M_v = [\sum w_i M_i^a]^{1/a}$, which satisfies $M_n < M_v \le M_w$ for $0 < a \le 1$.
# 2. **Why semidilute solutions defeat molar-mass osmometry:** Attempting to boost small osmotic pressure signals of ultra-high-$M$ polymers by raising concentration above $c^{\ast}$ fails because the $c^{2.31}$ des Cloizeaux term completely masks the small $c R T / M_n$ intercept, making SLS where $R_\theta / c \propto M_w$ increases with $M$ far more sensitive at high molar mass.
#
# > **Self-Check Question 1:** Why does the overlap concentration $c^{\ast}$ *decrease* as chain molar mass $M$ increases in both theta and good solvents?
# >
# > *Answer:* A single chain of mass $M / N_A$ occupies a pervaded sphere of volume $\frac{4}{3}\pi R_g^3 \propto M^{3\nu}$. Because random-walk and self-avoiding coils are fractal objects with $\nu \ge 1/2 > 1/3$, pervaded volume $M^{3\nu}$ grows faster than chain mass $M^1$. The internal monomer density inside one isolated coil, $c^{\ast} \propto M / R_g^3 \propto M^{1 - 3\nu}$, therefore becomes progressively more tenuous as $M$ increases, scaling as $M^{-1/2}$ at $\Theta$ and $M^{-0.764}$ in good solvent.
#
# > **Self-Check Question 2:** If an SEC column is calibrated with narrow polystyrene standards in THF, why does reading off the apparent molar mass directly from elution volume give the wrong molar mass for a branched star polymer or a chemically distinct backbone such as PMMA?
# >
# > *Answer:* SEC separates macromolecules by hydrodynamic volume $V_h \propto [\eta]M$, not directly by molar mass $M$. At equal molar mass $M$, a compact star polymer has a smaller $[\eta]$ than linear PS and therefore elutes *later* (appearing to have a smaller PS-equivalent molar mass), whereas a stiffer backbone with larger $[\eta]$ elutes *earlier*. Applying Benoit universal calibration $[\eta]_{\mathrm{std}} M_{\mathrm{std}} = [\eta]M$ (or coupling SEC with online SLS and viscometry detectors) corrects for differences in coil density.
#
# ## 6. Exercises
#
# 1. **Verify:** Generate an exact dilute Ubbelohde viscometry series $\eta_r(c) = 1 + [\eta]c + k_H [\eta]^2 c^2 + \frac{1}{6}[\eta]^3 c^3$ for polystyrene in toluene at $298.15\ \mathrm{K}$ with $M = 180\ \mathrm{kg\ mol^{-1}}$, `MARK_HOUWINK[("PS", "toluene")]`, and $k_H = 0.36$ across $c \in [0.5, 4.0]\ \mathrm{mg\ mL^{-1}}$ where $c[\eta] < 0.30$; recover $[\eta]$, $k_H$, and $k_K$ via `fit_huggins`, `fit_kraemer`, and `intrinsic_viscosity_double_extrapolation`, and verify $k_H + k_K \to 1/2$ as the upper concentration bound shrinks toward zero.
# 2. **Diagnose:** Quantify two numerical/experimental errors in static light scattering: (a) compare naive floating-point `2.0 * (np.exp(-x) - 1.0 + x) / x**2` against `scattering.debye` at $x = q^2 R_g^2 = 10^{-10}$, and (b) generate noiseless exact Debye Zimm data for a giant coil with $R_g = 95\ \mathrm{nm}$ at $\lambda_0 = 632.8\ \mathrm{nm}$ and $n_0 = 1.496$, where $q R_g$ reaches $2.55$ at $130^{\circ}$, and diagnose how much linear `fit_zimm` overestimates $R_g$ across $25^{\circ}\text{--}130^{\circ}$ versus restricting to low angles $10^{\circ}\text{--}25^{\circ}$ where $q R_g < 0.6$.
# 3. **Extend:** Compute and compare the dimensionless Kratky scattering profiles $(q R_g)^2 P(q)$ across $q R_g \in [0.1, 10.0]$ for three architectures sharing identical radius of gyration $R_g = 20.0\ \mathrm{nm}$: a Gaussian coil (`debye_form_factor`), a thin rigid rod of length $L = \sqrt{12} R_g$ (`rod_form_factor`), and a uniform hard sphere of radius $R = \sqrt{5/3} R_g$ (`sphere_form_factor`), verifying all three share identical Guinier curvature $1 - \frac{1}{3}(q R_g)^2$ at $q R_g \ll 1$ while diverging sharply at $q R_g > 1$.
#
# [Executed worked solutions](../../solutions/part2_solutions_blends/06_dilute_semidilute_characterization_solutions.ipynb) · [Notation](../../docs/notation.md)
