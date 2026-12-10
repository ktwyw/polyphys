# %% [markdown]
# # 14 · Worked Solutions: Semicrystalline Polymers, Avrami, and Lauritzen–Hoffman Kinetics
#
# **Companion lesson:** [14_semicrystalline_polymers_and_kinetics.ipynb](../../notebooks/part4_transitions_design/14_semicrystalline_polymers_and_kinetics.ipynb)
#
# ---
#
# ## 1. Verify: Mass vs volume crystallinity identity and Gibbs–Thomson round-trip inversion
#
# **Mathematical Strategy:** Substituting $\rho = \rho_a + \phi_c(\rho_c - \rho_a)$ into $X_{c,m} = (\rho_c/\rho)\phi_c$ yields
#
# $$X_{c,m} - \phi_c = \phi_c\left(\frac{\rho_c - \rho}{\rho}\right) = \phi_c\frac{\rho_c - [\rho_a + \phi_c(\rho_c - \rho_a)]}{\rho} = \frac{\phi_c(1 - \phi_c)(\rho_c - \rho_a)}{\rho} \ge 0.$$
#
# Similarly, `gibbs_thomson` evaluates $T_m(l) = T_m^0[1 - 2\sigma_e / (\Delta h_f l \times 10^{-9})]$, which is linear in $1/l$ with intercept $T_m^0$ and negative slope $-2\sigma_e T_m^0 \times 10^9 / \Delta h_f$, so `lamellar_thickness_from_tm` and `fit_gibbs_thomson` invert $(T_m^0, \sigma_e)$ exactly on noiseless points.

# %%
from polyphys.crystallization import (
    crystallinity_from_density,
    fit_gibbs_thomson,
    gibbs_thomson,
    lamellar_thickness_from_tm,
    long_period,
    volume_crystallinity_from_density,
)

rho_a_pe, rho_c_pe = 0.853, 1.000
rhos_test = np.linspace(0.860, 0.990, 27)
for r_val in rhos_test:
    xm = crystallinity_from_density(float(r_val), rho_c_pe, rho_a_pe)
    xv = volume_crystallinity_from_density(float(r_val), rho_c_pe, rho_a_pe)
    diff_exact = xv * (1.0 - xv) * (rho_c_pe - rho_a_pe) / float(r_val)
    assert np.isclose(xm - xv, diff_exact, rtol=1e-14)
    assert xm > xv

tm0_pe, sig_e_pe, dh_v_pe = 418.7, 0.090, 2.93e8
l_grid_nm = np.linspace(6.0, 40.0, 18)
tms_pe = [gibbs_thomson(float(lv), tm0_pe, sig_e_pe, dh_v_pe) for lv in l_grid_nm]
for lv, tmv in zip(l_grid_nm, tms_pe):
    l_back = lamellar_thickness_from_tm(tmv, tm0_pe, sig_e_pe, dh_v_pe)
    assert np.isclose(l_back, float(lv), rtol=1e-13)

tm0_rec, slope_knm = fit_gibbs_thomson(l_grid_nm.tolist(), tms_pe)
sig_e_rec = slope_knm * 1e-9 * dh_v_pe / (2.0 * tm0_rec)
assert np.isclose(tm0_rec, tm0_pe, rtol=1e-14)
assert np.isclose(sig_e_rec, sig_e_pe, rtol=1e-14)

l_130 = lamellar_thickness_from_tm(403.15, tm0_pe, sig_e_pe, dh_v_pe)
saxs_L = long_period(l_130, 0.65)
print(
    f"Max (X_c,mass - phi_c) across PE densities = {max(crystallinity_from_density(float(r), rho_c_pe, rho_a_pe) - volume_crystallinity_from_density(float(r), rho_c_pe, rho_a_pe) for r in rhos_test):.4f}\n"
    f"Gibbs-Thomson recovery: Tm0 = {tm0_rec:.2f} K, sigma_e = {sig_e_rec:.4f} J/m^2 | "
    f"PE melting at 130 degC -> l = {l_130:.2f} nm, SAXS long period (phi_c=0.65) = {saxs_L:.2f} nm"
)

# %% [markdown]
# ## 2. Diagnose: Lever-arm sensitivity of Hoffman–Weeks $T_m^0$ extrapolation
#
# **Mathematical Strategy:** Any ordinary-least-squares line $T_m(T_c) = \bar{T}_m + s(T_c - \bar{T}_c)$ passes through the sample centroid $(\bar{T}_c, \bar{T}_m)$. Solving $T_m^0 = \bar{T}_m + s(T_m^0 - \bar{T}_c)$ for the intersection with $T_m = T_c$ yields
#
# $$T_m^0(s) = \bar{T}_c + \frac{\bar{T}_m - \bar{T}_c}{1 - s}, \qquad \frac{dT_m^0}{ds} = \frac{\bar{T}_m - \bar{T}_c}{(1 - s)^2} = \frac{T_m^0 - \bar{T}_c}{1 - s}.$$
#
# For isotactic polypropylene crystallized around $\bar{T}_c \approx 400.65\ \mathrm{K}$ with $T_m^0 \approx 460\ \mathrm{K}$ and thickening factor $\gamma \approx 2.0$ corresponding to $s = 0.50$, the extrapolation lever arm is $T_m^0 - \bar{T}_c \approx 59.4\ \mathrm{K}$ and $1/(1 - s) = 2.0$, giving sensitivity $dT_m^0 / ds \approx 119\ \mathrm{K}$ per unit slope change — so a small $\pm 0.05$ slope perturbation moves $T_m^0$ by $\approx \pm 6\ \mathrm{K}$.

# %%
from polyphys.crystallization import fit_hoffman_weeks, hoffman_weeks

rng_s14 = np.random.default_rng(1402)
tc_ipp = np.array([388.15, 393.15, 398.15, 403.15, 408.15, 413.15])
tm_ipp = np.array([hoffman_weeks(float(tc), 460.0, 2.0) for tc in tc_ipp]) + rng_s14.normal(0.0, 0.25, tc_ipp.size)
tm0_fit, gamma_fit = fit_hoffman_weeks(tc_ipp.tolist(), tm_ipp.tolist())
s_hat = 1.0 / gamma_fit
tc_bar, tm_bar = float(np.mean(tc_ipp)), float(np.mean(tm_ipp))

tm0_minus = (tm_bar - (s_hat - 0.05) * tc_bar) / (1.0 - (s_hat - 0.05))
tm0_plus = (tm_bar - (s_hat + 0.05) * tc_bar) / (1.0 - (s_hat + 0.05))
span_tm0 = tm0_plus - tm0_minus
deriv_analytic = (tm_bar - tc_bar) / ((1.0 - s_hat) ** 2)

assert 10.0 < span_tm0 < 15.0
assert abs(span_tm0 - 0.10 * deriv_analytic) < 0.3

print(
    f"Hoffman-Weeks baseline: s = {s_hat:.3f} (gamma = {gamma_fit:.2f}), Tm0 = {tm0_fit:.2f} K\n"
    f"Perturbing slope by +-0.05 around centroid ({tc_bar:.1f} K, {tm_bar:.1f} K): "
    f"Tm0(s-0.05) = {tm0_minus:.2f} K, Tm0(s+0.05) = {tm0_plus:.2f} K (total swing = {span_tm0:.2f} K)"
)

# %% [markdown]
# ## 3. Extend: Flory melting-point depression — solvent quality vs comonomer exclusion
#
# **Mathematical Strategy:** Equalizing chemical potential of crystallizable repeat units between a pure crystal (which excludes both solvent and bulky branches) and a liquid mixture yields Flory's two melting-depression laws:
# - **Polymer–diluent mixture:** $\frac{1}{T_m} - \frac{1}{T_m^0} = \frac{R V_u}{\Delta H_u V_1}(\phi_1 - \chi\phi_1^2)$. Better solvents with smaller $\chi$ lower melt chemical potential more strongly, producing steeper melting depression than marginal solvents such as $\chi = 0.45$.
# - **Random copolymer with excluded comonomer fraction $1 - X_A$:** $\frac{1}{T_m} - \frac{1}{T_m^0} = -\frac{R}{\Delta H_u}\ln X_A \approx \frac{R}{\Delta H_u}(1 - X_A)$ at small defect levels. Because comonomer defects interrupt contiguous crystallizable stem sequences directly on the backbone without requiring large molar-volume dilution factor $V_u / V_1 \approx 0.31$, $10\ \mathrm{mol}\%$ excluded branches depresses $T_m$ far more strongly than $10\ \mathrm{vol}\%$ solvent.

# %%
from polyphys.crystallization import melting_point_depression_copolymer, melting_point_depression_diluent

dh_u_pe, v_u_pe, v_1_solv = 8200.0, 32.9, 105.0
phi1_grid = np.linspace(0.0, 0.60, 121)
tm_dil_good = np.array([
    melting_point_depression_diluent(tm0_pe, float(p1), 0.0, dh_u_pe, v_u_pe, v_1_solv) for p1 in phi1_grid
])
tm_dil_marg = np.array([
    melting_point_depression_diluent(tm0_pe, float(p1), 0.45, dh_u_pe, v_u_pe, v_1_solv) for p1 in phi1_grid
])

defect_grid = np.linspace(0.0, 0.16, 81)
tm_copoly = np.array([
    melting_point_depression_copolymer(tm0_pe, float(1.0 - x_def), dh_u_pe) for x_def in defect_grid
])

# At 0.12 dilution / defect fraction, verify ordering: copolymer < good solvent (chi=0) < marginal solvent (chi=0.45) < Tm0
tm_c_12 = melting_point_depression_copolymer(tm0_pe, 0.88, dh_u_pe)
tm_g_12 = melting_point_depression_diluent(tm0_pe, 0.12, 0.0, dh_u_pe, v_u_pe, v_1_solv)
tm_m_12 = melting_point_depression_diluent(tm0_pe, 0.12, 0.45, dh_u_pe, v_u_pe, v_1_solv)
assert tm_c_12 < tm_g_12 < tm_m_12 < tm0_pe

print(
    f"PE melting point from Tm0 = {tm0_pe:.1f} K at 12% perturbation:\n"
    f"  marginal diluent (chi=0.45, phi_1=0.12): Tm = {tm_m_12:.2f} K (depression {tm0_pe - tm_m_12:.2f} K)\n"
    f"  athermal diluent (chi=0.00, phi_1=0.12): Tm = {tm_g_12:.2f} K (depression {tm0_pe - tm_g_12:.2f} K)\n"
    f"  excluded comonomer (1 - X_A = 0.12):     Tm = {tm_c_12:.2f} K (depression {tm0_pe - tm_c_12:.2f} K)"
)

fig, axes = figure(1, 2)

l_dense = np.linspace(5.5, 42.0, 180)
tm_gt_dense = np.array([gibbs_thomson(float(lv), tm0_pe, sig_e_pe, dh_v_pe) for lv in l_dense])
axes[0].axhline(tm0_pe - 273.15, color="#555555", ls=":", lw=1.0, label=r"$T_m^0 = 145.6\ ^\circ$C")
axes[0].plot(l_dense, tm_gt_dense - 273.15, "-", color=COLORS["cobalt"], lw=1.8, label=r"$T_m(l)$ Gibbs-Thomson")
axes[0].plot(
    l_grid_nm[::2],
    np.array(tms_pe[::2]) - 273.15,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label="inverted points",
)
axes[0].set(
    xlabel=r"lamellar thickness $l$ (nm)",
    ylabel=r"melting temperature $T_m$ ($^\circ$C)",
    xlim=(4.0, 43.0),
    ylim=(95.0, 155.0),
)
axes[0].legend(loc="lower right", fontsize=6.9)
panel_label(axes[0], "(a)", x=0.05, y=0.84)

axes[1].plot(
    phi1_grid * 100.0,
    tm_dil_marg - 273.15,
    "--",
    color=COLORS["cerulean"],
    lw=1.6,
    label=r"diluent ($\chi=0.45$, $\phi_1$)",
)
axes[1].plot(
    phi1_grid * 100.0,
    tm_dil_good - 273.15,
    "-",
    color=COLORS["cobalt"],
    lw=1.7,
    label=r"diluent ($\chi=0.0$, $\phi_1$)",
)
axes[1].plot(
    defect_grid * 100.0,
    tm_copoly - 273.15,
    "-.",
    color=COLORS["crimson"],
    lw=1.8,
    label=r"copolymer ($1 - X_A$)",
)
axes[1].set(
    xlabel=r"diluent $\phi_1$ or comonomer $(1 - X_A)$ (%)",
    ylabel=r"equilibrium $T_m$ ($^\circ$C)",
    xlim=(0.0, 61.0),
    ylim=(105.0, 148.0),
)
axes[1].legend(loc="lower left", fontsize=6.8)
panel_label(axes[1], "(b)", x=0.86, y=0.94)

show_figure(fig, "sol14_gibbs_thomson_and_diluent")

# %% [markdown]
# **Figure S14.1.** (a) Gibbs–Thomson melting-point depression $T_m(l)$ of linear polyethylene lamellae approaching $T_m^0 = 145.6\ ^{\circ}\mathrm{C}$ at large stem thickness $l$, verified by exact thickness inversion. (b) Equilibrium Flory melting-point depression of polyethylene contrasting excluded backbone comonomer defects of mole fraction $1 - X_A$ — steepest initial drop — against swelling by an athermal good solvent with $\chi = 0.0$ and a marginal solvent with $\chi = 0.45$.
