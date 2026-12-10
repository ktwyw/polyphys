# %% [markdown]
# # 11 · Worked Solutions: Entangled Polymer Melts and Doi–Edwards Reptation
#
# **Companion lesson:** [11_entanglements_and_tube_reptation.ipynb](../../notebooks/part3_networks_dynamics/11_entanglements_and_tube_reptation.ipynb)
#
# ---
#
# ## 1. Verify: Quadrature Verification of $\eta_0 = \frac{\pi^2}{12}G_N^0\tau_{\mathrm{rep}}$ and $G_N^0 J_e^0 = \frac{6}{5}$
#
# **Mathematical Strategy:** Integrating $G(t) = G_N^0 \frac{8}{\pi^2}\sum_{p\ \mathrm{odd}} p^{-2} e^{-p^2 t / \tau_{\mathrm{rep}}}$ term by term gives $\int_0^{\infty} G(t)\ dt = G_N^0\tau_{\mathrm{rep}}\frac{8}{\pi^2}\sum_{p\ \mathrm{odd}} p^{-4} = \frac{\pi^2}{12}G_N^0\tau_{\mathrm{rep}}$ and $\int_0^{\infty} t G(t)\ dt = G_N^0\tau_{\mathrm{rep}}^2\frac{8}{\pi^2}\sum_{p\ \mathrm{odd}} p^{-6} = \frac{\pi^4}{120}G_N^0\tau_{\mathrm{rep}}^2$, whose ratio $G_N^0 \left(\int_0^{\infty} t G(t)\ dt\right) / \left(\int_0^{\infty} G(t)\ dt\right)^2 = \frac{\pi^4 / 120}{(\pi^2 / 12)^2} = \frac{144}{120} = \frac{6}{5}$ is invariant to $G_N^0$ and $\tau_{\mathrm{rep}}$.

# %%
from polyphys import POLYMERS, dynamics

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

ps = POLYMERS["PS"]
melt_ref = dynamics.EntangledMelt(ps, molar_mass=2.5e5, temperature=413.15, zeta=1.0e-6)
gn_ps = melt_ref.plateau_modulus
tau_d = melt_ref.tau_rep

t_quad = np.concatenate([[0.0], np.geomspace(1.0e-7 * tau_d, 28.0 * tau_d, 4500)])
g_quad = np.array([gn_ps if tv == 0.0 else dynamics.reptation_modulus(float(tv), gn_ps, tau_d, n_modes=400) for tv in t_quad])

eta0_quad = float(_trapezoid(g_quad, t_quad))
je0_quad = float(_trapezoid(t_quad * g_quad, t_quad) / (eta0_quad**2))
eta0_exact = dynamics.reptation_viscosity(gn_ps, tau_d)
gn_je0_prod = gn_ps * je0_quad

assert np.isclose(eta0_quad, eta0_exact, rtol=1.0e-4)
assert np.isclose(gn_je0_prod, 1.2, rtol=1.0e-4)
print(
    f"PS 250 kg/mol quadrature verification:\n"
    f"  eta_0 (quadrature) = {eta0_quad:.5e} Pa s vs (pi^2/12)*G_N^0*tau_rep = {eta0_exact:.5e} Pa s "
    f"(rel err = {abs(eta0_quad / eta0_exact - 1.0):.2e})\n"
    f"  G_N^0 * J_e^0 (quadrature) = {gn_je0_prod:.6f} vs exact 6/5 = 1.200000"
)

# %% [markdown]
# ## 2. Diagnose: Fetters $4/5$ versus Ferry $1$ Convention Bias and Packing-Length Ratio $a / p$
#
# **Mathematical Strategy:** When an experimental plateau modulus $G_N^0 = \frac{4}{5}\rho R T / M_e$ is inverted using Ferry's prefactor $1$ (`factor=1.0`), the inferred entanglement mass is $M_e^{\mathrm{Ferry}} = \rho R T / G_N^0 = \frac{5}{4}M_e = 1.25 M_e$. Because $N_e = M_e / M_K$, this $25\%$ overestimate of $M_e$ multiplies inferred $Z = M / M_e$ and $\tau_{\mathrm{rep}} = 3\tau_0 N^3 / N_e$ by $4/5 = 0.80$ (a $20\%$ underestimate). Meanwhile, Fetters et al. (1994) demonstrated that across flexible linear melts, the tube diameter $a = b\sqrt{N_e}$ is proportional to the geometric packing length $p = v_K / b^2$, so $a / p$ clusters around $\sim 18$ across diverse chemistries.

# %%
T_comp = 413.15
abbr_list = []
me_fetters_list = []
gn_fetters_list = []
gn_ferry_list = []
a_over_p_list = []

for abbr, poly in POLYMERS.items():
    if poly.entanglement_mass is None:
        continue
    gn_fet = dynamics.plateau_modulus(poly.density, poly.entanglement_mass, T_comp, factor=0.8)
    gn_fer = dynamics.plateau_modulus(poly.density, poly.entanglement_mass, T_comp, factor=1.0)
    me_inv_fet = dynamics.entanglement_mass_from_plateau(poly.density, gn_fet, T_comp, factor=0.8)
    me_inv_fer = dynamics.entanglement_mass_from_plateau(poly.density, gn_fet, T_comp, factor=1.0)
    assert np.isclose(me_inv_fet, poly.entanglement_mass, rtol=1.0e-12)
    assert np.isclose(me_inv_fer / poly.entanglement_mass, 1.25, rtol=1.0e-12)

    # Check impact on Z and tau_rep at fixed M = 2.0e5 g/mol
    z_true = 2.0e5 / me_inv_fet
    z_ferry_err = 2.0e5 / me_inv_fer
    tau_true = dynamics.reptation_time(1.0e-9, poly.kuhn_segments(2.0e5), me_inv_fet / poly.kuhn_mass)
    tau_ferry_err = dynamics.reptation_time(1.0e-9, poly.kuhn_segments(2.0e5), me_inv_fer / poly.kuhn_mass)
    assert np.isclose(z_ferry_err / z_true, 0.80, rtol=1.0e-12)
    assert np.isclose(tau_ferry_err / tau_true, 0.80, rtol=1.0e-12)

    abbr_list.append(abbr)
    me_fetters_list.append(poly.entanglement_mass / 1.0e3)
    gn_fetters_list.append(gn_fet / 1.0e6)
    gn_ferry_list.append(gn_fer / 1.0e6)
    a_over_p_list.append(poly.tube_diameter / poly.packing_length)

a_over_p_arr = np.array(a_over_p_list)
assert len(abbr_list) == 9
assert 14.0 < float(a_over_p_arr.min()) and float(a_over_p_arr.max()) < 25.0
print(
    f"Database survey across {len(abbr_list)} entangled polymers at T = {T_comp:.2f} K ({', '.join(abbr_list)}):\n"
    f"  Ferry inversion bias confirmed: M_e_Ferry / M_e_Fetters = 1.2500, tau_rep_Ferry / tau_rep_Fetters = 0.8000\n"
    f"  Universal packing ratio a / p: mean = {a_over_p_arr.mean():.2f}, range = [{a_over_p_arr.min():.2f}, {a_over_p_arr.max():.2f}]"
)

# %% [markdown]
# ## 3. Extend: Four-Regime Entangled Monomer Subdiffusion Hierarchy $(t^{1/2} \to t^{1/4} \to t^{1/2} \to t^1)$
#
# **Mathematical Strategy:** For an entangled chain with $N_e = 25$ and $Z = 20$ $(N = 500)$, tracking a central monomer across $\tau_0 < \tau_e = N_e^2\tau_0 < \tau_R = Z^2\tau_e < \tau_{\mathrm{rep}} = 3 Z^3\tau_e$ produces four continuous power-law regimes normalized by tube diameter squared $a^2 = N_e b^2$ (Rubinstein and Colby 2003, §9.3):
# 1. **3D Rouse subdiffusion $(\tau_0 \le t < \tau_e)$:** Unaware of tube walls, $g_1(t) / a^2 = (t / \tau_e)^{1/2}$.
# 2. **1D Rouse subdiffusion along a random-walk tube $(\tau_e \le t < \tau_R)$:** Curvilinear MSD grows as $\langle\Delta s^2(t)\rangle \sim a^2 (t / \tau_e)^{1/2}$, which maps onto a 3D Gaussian primitive path of step length $a$ as $g_1(t) \sim a\langle\Delta s^2(t)\rangle^{1/2} \implies g_1(t) / a^2 = (t / \tau_e)^{1/4}$.
# 3. **1D Fickian tube diffusion along a random-walk tube $(\tau_R \le t < \tau_{\mathrm{rep}})$:** At $t = \tau_R = Z^2\tau_e$, $g_1(\tau_R) / a^2 = Z^{1/2}$; thereafter curvilinear motion is Fickian $(\langle\Delta s^2\rangle \propto D_c t)$, so 3D displacement grows as $g_1(t) / a^2 = Z^{1/2}(t / \tau_R)^{1/2}$.
# 4. **3D Fickian reptation $(t \ge \tau_{\mathrm{rep}} = 3 Z\tau_R)$:** At $t = \tau_{\mathrm{rep}}$, $g_1(\tau_{\mathrm{rep}}) / a^2 = \sqrt{3}\ Z$, corresponding to one coil size $R_0^2 \sim Z a^2$; thereafter the chain translates freely in 3D as $g_1(t) / a^2 = \sqrt{3}\ Z(t / \tau_{\mathrm{rep}})^1$.

# %%
Ne_4, Z_4 = 25.0, 20.0
tau_e_n = 1.0
tau_0_n = tau_e_n / (Ne_4**2)
tau_R_n = (Z_4**2) * tau_e_n
tau_rep_n = 3.0 * (Z_4**3) * tau_e_n

t_4reg = np.geomspace(tau_0_n, 15.0 * tau_rep_n, 500)
g1_schematic = np.empty_like(t_4reg)

m1 = t_4reg < tau_e_n
m2 = (t_4reg >= tau_e_n) & (t_4reg < tau_R_n)
m3 = (t_4reg >= tau_R_n) & (t_4reg < tau_rep_n)
m4 = t_4reg >= tau_rep_n

g1_schematic[m1] = (t_4reg[m1] / tau_e_n) ** 0.5
g1_schematic[m2] = (t_4reg[m2] / tau_e_n) ** 0.25
g1_schematic[m3] = (Z_4**0.5) * ((t_4reg[m3] / tau_R_n) ** 0.5)
g1_schematic[m4] = np.sqrt(3.0) * Z_4 * (t_4reg[m4] / tau_rep_n)

# Verify exact continuity at all three regime boundaries and exact exponents in each interior window
assert np.isclose((tau_e_n / tau_e_n) ** 0.5, (tau_e_n / tau_e_n) ** 0.25, rtol=1.0e-14)
assert np.isclose((tau_R_n / tau_e_n) ** 0.25, Z_4**0.5, rtol=1.0e-14)
assert np.isclose((Z_4**0.5) * ((tau_rep_n / tau_R_n) ** 0.5), np.sqrt(3.0) * Z_4, rtol=1.0e-14)

for mask_w, exp_expected in ((m1, 0.5), (m2, 0.25), (m3, 0.5), (m4, 1.0)):
    sl = float(np.polyfit(np.log(t_4reg[mask_w]), np.log(g1_schematic[mask_w]), 1)[0])
    assert np.isclose(sl, exp_expected, rtol=1.0e-12)

fig, axes = figure(1, 2)

axes[0].loglog(t_4reg / tau_e_n, g1_schematic, "-", color=COLORS["crimson"], lw=1.9, label="4-regime scaling schematic")
for t_mark, lbl_txt, y_txt in (
    (1.0, r"$\tau_e$", 0.16),
    (tau_R_n / tau_e_n, r"$\tau_R$", 0.16),
    (tau_rep_n / tau_e_n, r"$\tau_{\mathrm{rep}}$", 0.16),
):
    axes[0].axvline(t_mark, color="#777777", ls=":", lw=0.9)
    axes[0].text(t_mark * 1.18, y_txt, lbl_txt, fontsize=7.3, color="#444444")

slope_triangle(axes[0], 7.0e-3, 0.12, 0.5, width_decades=0.75, above=True, label=r"$t^{1/2}$")
slope_triangle(axes[0], 8.0, 2.3, 0.25, width_decades=0.90, above=True, label=r"$t^{1/4}$")
slope_triangle(axes[0], 1.1e3, 4.8, 0.5, width_decades=0.75, above=False, label=r"$t^{1/2}$")
slope_triangle(axes[0], 4.5e4, 38.0, 1.0, width_decades=0.65, above=False, label=r"$t^1$")
axes[0].set(
    xlabel=r"normalized time $t / \tau_e$",
    ylabel=r"MSD $g_1(t) / a^2$ (schematic)",
    xlim=(tau_0_n / tau_e_n, 15.0 * tau_rep_n / tau_e_n),
    ylim=(3.0e-2, 8.0e2),
)
axes[0].legend(loc="upper left", fontsize=6.8)
panel_label(axes[0], "(a)", x=0.04, y=0.82)

order_idx = np.argsort(me_fetters_list)
me_sorted = np.array(me_fetters_list)[order_idx]
gn_fet_sorted = np.array(gn_fetters_list)[order_idx]
gn_fer_sorted = np.array(gn_ferry_list)[order_idx]
abbr_sorted = [abbr_list[i] for i in order_idx]

axes[1].loglog(me_sorted, gn_fet_sorted, "o-", color=COLORS["cobalt"], mfc="white", mew=1.25, ms=4.8, lw=1.5, label=r"Fetters $\frac{4}{5}\rho R T / M_e$")
axes[1].loglog(me_sorted, gn_fer_sorted, "s--", color=COLORS["crimson"], mfc="white", mew=1.15, ms=4.2, lw=1.35, label=r"Ferry $\rho R T / M_e$")
for idx_lbl, dx_pt, dy_pt in ((0, 0, -11), (1, -6, -11), (4, -4, -11), (8, -6, -11)):
    axes[1].annotate(
        abbr_sorted[idx_lbl],
        xy=(me_sorted[idx_lbl], gn_fet_sorted[idx_lbl]),
        xytext=(dx_pt, dy_pt),
        textcoords="offset points",
        ha="center",
        fontsize=6.8,
        color=COLORS["indigo"],
    )
axes[1].set(
    xlabel=r"entanglement molar mass $M_e$ (kg/mol)",
    ylabel=r"plateau modulus $G_N^0$ (MPa)",
    xlim=(0.55, 22.0),
    ylim=(0.09, 11.0),
)
axes[1].legend(loc="upper right", fontsize=6.9)
panel_label(axes[1], "(b)", x=0.04, y=0.20)

show_figure(fig, "sol11_four_regimes_and_fetters")

# %% [markdown]
# **Figure S11.1.** (a) Continuous four-regime entangled monomer MSD scaling curve $g_1(t) / a^2$ (**Tier 4 — Kinematic / Asymptotic Schematic**) for $N_e = 25$ and $Z = 20$ across $\tau_0 \to \tau_e \to \tau_R \to \tau_{\mathrm{rep}}$, highlighting the tube-confinement slowdown to $t^{1/4}$ between $\tau_e$ and $\tau_R$. (b) Plateau modulus $G_N^0$ versus database entanglement molar mass $M_e$ across all nine entangled melts in `polyphys.POLYMERS` at $T = 413.15\ \mathrm{K}$, contrasting the Fetters $4/5$ convention against Ferry's prefactor-$1$ convention (**Tier 1 — Independent Numerical Verification** of exact algebraic scaling on **Tier 3** tabulated database parameters).
