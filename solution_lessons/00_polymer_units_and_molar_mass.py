# %% [markdown]
# # 00 · Worked Solutions: Polymer Quantities, Units, and Molar-Mass Distributions
#
# **Companion lesson:** [00_polymer_units_and_molar_mass.ipynb](../../notebooks/part1_chains_elasticity/00_polymer_units_and_molar_mass.ipynb)
#
# Each worked solution states the mathematical strategy, performs explicit boundary unit conversions, cross-checks from-scratch NumPy expressions against `polyphys`, and visualizes bimodal blending and SEC chromatogram quadrature.
#
# ## 1. Verify: Coherent unit conversions and the Mark-Houwink $M_v$ hierarchy
#
# **Mathematical Strategy:** Convert $M_n = 80.0\ \mathrm{kDa}$ to $8.0 \times 10^4\ \mathrm{g/mol}$ at the input boundary. For the continuous Schulz-Zimm density $w(M) = (k/M_n)^{k+1} M^k e^{-k M / M_n} / \Gamma(k + 1)$ with $k = 2$, direct integration of $\int_0^{\infty} M^a w(M)\ dM$ yields the exact analytical viscosity average
#
# $$M_v^{\mathrm{exact}}(a) = \frac{M_n}{k}\left[\frac{\Gamma(k + 1 + a)}{\Gamma(k + 1)}\right]^{1/a}, \qquad M_v^{\mathrm{exact}}(1) = M_n \frac{k + 1}{k} = M_w.$$
#
# We verify `schulz_zimm` quadrature against this gamma-function formula for PS in cyclohexane with $a = 0.50$ and toluene with $a = 0.725$, and convert $[\eta] = K M_v^a$ from $\mathrm{mL/g}$ to $\mathrm{m^3/kg}$.

# %%
import math
from polyphys import molar_mass, polymers, units

mn_kda = 80.0
k_sz = 2.0
mn_g_mol = units.convert(mn_kda, "kDa", "g/mol")
dist_sz = molar_mass.schulz_zimm(Mn=mn_g_mol, k=k_sz, n_points=1400)

mh_theta = polymers.MARK_HOUWINK[("PS", "cyclohexane")]
mh_good = polymers.MARK_HOUWINK[("PS", "toluene")]


def mv_schulz_zimm_exact(mn_val: float, k_val: float, a_val: float) -> float:
    return (mn_val / k_val) * (math.gamma(k_val + 1.0 + a_val) / math.gamma(k_val + 1.0)) ** (1.0 / a_val)


mv_theta_num = dist_sz.Mv(mh_theta.a)
mv_good_num = dist_sz.Mv(mh_good.a)
mv_one_num = dist_sz.Mv(1.0)

mv_theta_exact = mv_schulz_zimm_exact(mn_g_mol, k_sz, mh_theta.a)
mv_good_exact = mv_schulz_zimm_exact(mn_g_mol, k_sz, mh_good.a)
mw_exact = mn_g_mol * (1.0 + 1.0 / k_sz)

eta_theta_ml_g = mh_theta.intrinsic_viscosity(mv_theta_num)
eta_good_ml_g = mh_good.intrinsic_viscosity(mv_good_num)
eta_theta_si = units.convert(eta_theta_ml_g, "mL/g", "m3/kg")
eta_good_si = units.convert(eta_good_ml_g, "mL/g", "m3/kg")

assert np.isclose(mn_g_mol, 8.0e4)
assert np.isclose(mv_theta_num, mv_theta_exact, rtol=1.0e-4)
assert np.isclose(mv_good_num, mv_good_exact, rtol=1.0e-4)
assert np.isclose(mv_one_num, dist_sz.Mw, rtol=1.0e-13)
assert np.isclose(dist_sz.Mw, mw_exact, rtol=1.0e-4)
assert dist_sz.Mn < mv_theta_num < mv_good_num < dist_sz.Mw < dist_sz.Mz
assert np.isclose(eta_theta_si, eta_theta_ml_g * 1.0e-3)
assert np.isclose(eta_good_si, eta_good_ml_g * 1.0e-3)

print(
    f"Schulz-Zimm (Mn = {dist_sz.Mn:,.0f} g/mol, k = {k_sz:.1f}):\n"
    f"  Mv(a=0.50, theta) = {mv_theta_num:,.1f} g/mol (exact {mv_theta_exact:,.1f}) | [eta] = {eta_theta_si:.5f} m^3/kg\n"
    f"  Mv(a=0.725, good) = {mv_good_num:,.1f} g/mol (exact {mv_good_exact:,.1f}) | [eta] = {eta_good_si:.5f} m^3/kg\n"
    f"  Mv(a=1.00) = Mw   = {mv_one_num:,.1f} g/mol (exact {mw_exact:,.1f})"
)

# %% [markdown]
# ## 2. Diagnose: Bimodal blend dispersity maximum and oligomeric sensitivity
#
# **Mathematical Strategy:** For a binary mixture of monodisperse fractions $M_1$ and $M_2$ with weight fractions $w_1 = 1 - w_2$ and $w_2 \in [0, 1]$, Eq. (0.2) gives $M_w(w_2) = (1 - w_2) M_1 + w_2 M_2$ and $M_n(w_2) = [(1 - w_2)/M_1 + w_2 / M_2]^{-1}$, so
#
# $$\mathcal{D}(w_2) = \left[(1 - w_2) M_1 + w_2 M_2\right]\left[\frac{1 - w_2}{M_1} + \frac{w_2}{M_2}\right] = 1 + w_2(1 - w_2)\frac{(M_2 - M_1)^2}{M_1 M_2}.$$
#
# Because $w_2(1 - w_2)$ achieves its unique maximum $1/4$ at $w_2 = 0.5$, the peak dispersity is $\mathcal{D}_{\max} = 1 + (M_2 - M_1)^2 / (4 M_1 M_2) = (M_1 + M_2)^2 / (4 M_1 M_2)$. At $w_2 = 0.95$, corresponding to $5\ \mathrm{wt\%}$ oligomer $M_1 = 10\ \mathrm{kg/mol}$ in $M_2 = 200\ \mathrm{kg/mol}$, $M_w$ decreases by only $4.75\%$, whereas $M_n$ drops by $48.7\%$.

# %%
m1_val, m2_val = 1.0e4, 2.0e5
w2_grid = np.linspace(0.0, 1.0, 201)
mw_bimodal = (1.0 - w2_grid) * m1_val + w2_grid * m2_val
mn_bimodal = 1.0 / ((1.0 - w2_grid) / m1_val + w2_grid / m2_val)
disp_bimodal = mw_bimodal / mn_bimodal

d_max_exact = (m1_val + m2_val) ** 2 / (4.0 * m1_val * m2_val)
d1_mono = molar_mass.Distribution([m1_val], [1.0])
d2_mono = molar_mass.Distribution([m2_val], [1.0])
blend_equal = d1_mono.mixed_with(d2_mono, weight_ratio=1.0)
blend_95 = d1_mono.mixed_with(d2_mono, weight_ratio=0.95 / 0.05)

mn_drop_pct = 100.0 * (m2_val - blend_95.Mn) / m2_val
mw_drop_pct = 100.0 * (m2_val - blend_95.Mw) / m2_val

assert np.isclose(np.max(disp_bimodal), d_max_exact, rtol=1.0e-14)
assert np.isclose(blend_equal.dispersity, d_max_exact, rtol=1.0e-14)
assert np.isclose(d_max_exact, 5.5125)
assert np.isclose(blend_95.Mn, 2.0e5 / 1.95, rtol=1.0e-14)
assert np.isclose(blend_95.Mw, 1.905e5, rtol=1.0e-14)

print(
    f"Bimodal 50/50 peak dispersity D_max = {blend_equal.dispersity:.4f} (exact {d_max_exact:.4f})\n"
    f"5 wt% oligomer (10 kg/mol in 200 kg/mol): Mn = {blend_95.Mn:,.0f} g/mol (-{mn_drop_pct:.1f}%), "
    f"Mw = {blend_95.Mw:,.0f} g/mol (-{mw_drop_pct:.2f}%), D = {blend_95.dispersity:.3f}"
)

# %% [markdown]
# ## 3. Extend: Bimodal SEC trace quadrature convergence and moment-order shift
#
# **Mathematical Strategy:** Define a bimodal SEC refractive-index signal $h(V_e) = 0.70 \exp[-(V_e - 14.6)^2 / (2 \cdot 0.38^2)] + 0.30 \exp[-(V_e - 17.2)^2 / (2 \cdot 0.42^2)]$ over $V_e \in [12.0, 20.0]\ \mathrm{mL}$ under calibration $\log_{10} M(V_e) = 11.20 - 0.40 V_e$. Because each component is Gaussian in $V_e$, the exact continuous limit is a linear superposition of two log-normal weight distributions whose moments follow analytically from Eq. (0.9) weighted by the area of each Gaussian peak, proportional to $c_j \sigma_{V,j}$. We test grid refinement across $N_{\mathrm{slice}} \in \{16, 32, 64, 128, 256, 1024\}$ and plot both the Exercise 2 bimodal dispersity curve and the Exercise 3 bimodal SEC trace.

# %%
cal_A_sol, cal_B_sol = 11.20, 0.40
c_a, v_a, sv_a = 0.70, 14.6, 0.38
c_b, v_b, sv_b = 0.30, 17.2, 0.42

# Exact continuous moments of the two-Gaussian SEC trace on (-inf, inf)
area_a = c_a * sv_a
area_b = c_b * sv_b
wf_a = area_a / (area_a + area_b)
wf_b = area_b / (area_a + area_b)

mp_a = 10.0 ** (cal_A_sol - cal_B_sol * v_a)
mp_b = 10.0 ** (cal_A_sol - cal_B_sol * v_b)
sig_a = cal_B_sol * math.log(10.0) * sv_a
sig_b = cal_B_sol * math.log(10.0) * sv_b

inv_mn_exact = wf_a * math.exp(0.5 * sig_a**2) / mp_a + wf_b * math.exp(0.5 * sig_b**2) / mp_b
mn_bi_exact = 1.0 / inv_mn_exact
mw_bi_exact = wf_a * mp_a * math.exp(0.5 * sig_a**2) + wf_b * mp_b * math.exp(0.5 * sig_b**2)
m2_bi_exact = wf_a * (mp_a**2) * math.exp(2.0 * sig_a**2) + wf_b * (mp_b**2) * math.exp(2.0 * sig_b**2)
mz_bi_exact = m2_bi_exact / mw_bi_exact


def eval_bimodal_sec(n_slices: int):
    ve = np.linspace(12.0, 20.0, n_slices)
    h = c_a * np.exp(-0.5 * ((ve - v_a) / sv_a) ** 2) + c_b * np.exp(-0.5 * ((ve - v_b) / sv_b) ** 2)
    m_cal = 10.0 ** (cal_A_sol - cal_B_sol * ve)
    d_ok = molar_mass.from_gpc_trace(m_cal, h)
    d_wrong = molar_mass.Distribution(m_cal, number_fractions=h)
    return ve, h, m_cal, d_ok, d_wrong


slice_counts = [16, 32, 64, 128, 256, 1024]
err_mw_list = []
for ns in slice_counts:
    _, _, _, d_ok, _ = eval_bimodal_sec(ns)
    rel_err = abs(d_ok.Mw - mw_bi_exact) / mw_bi_exact
    err_mw_list.append(rel_err)
    print(f"N_slice = {ns:4d} | Mn = {d_ok.Mn:9,.1f} | Mw = {d_ok.Mw:10,.1f} | Mz = {d_ok.Mz:10,.1f} | rel Mw err = {rel_err:.2e}")

ve_fine, h_fine, m_fine, d_fine, d_wrong_fine = eval_bimodal_sec(1024)
mv_fine = d_fine.Mv(0.725)

assert abs(d_fine.Mn - mn_bi_exact) / mn_bi_exact < 1.0e-5
assert abs(d_fine.Mw - mw_bi_exact) / mw_bi_exact < 1.0e-5
assert abs(d_fine.Mz - mz_bi_exact) / mz_bi_exact < 1.0e-4
assert np.isclose(d_wrong_fine.Mn, d_fine.Mw, rtol=1.0e-12)
assert np.isclose(d_wrong_fine.Mw, d_fine.Mz, rtol=1.0e-12)

print(
    f"Misassigned RI-as-number shift: wrong 'Mn' = {d_wrong_fine.Mn:,.1f} g/mol (equals true Mw = {d_fine.Mw:,.1f} g/mol)"
)

fig, axes = figure(1, 2)

axes[0].plot(w2_grid, disp_bimodal, "-", color=COLORS["cobalt"], label=r"blend dispersity $\mathcal{D}(w_2)$")
axes[0].plot(
    [0.5, 0.95],
    [blend_equal.dispersity, blend_95.dispersity],
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.4,
    ms=5.5,
    label="50/50 max & 95/5 states",
)
axes[0].set(
    xlabel=r"high-mass weight fraction $w_2$",
    ylabel=r"dispersity $\mathcal{D} = M_w / M_n$",
    xlim=(0.0, 1.0),
    ylim=(0.8, 6.2),
)
axes[0].legend(loc="lower center", bbox_to_anchor=(0.50, 0.06), fontsize=7.5)
panel_label(axes[0], "(a)")

axes[1].semilogx(m_fine, h_fine, "-", color=COLORS["cobalt"], label=r"bimodal SEC RI signal $h(M)$")
moment_marks = [
    (d_fine.Mn, r"$M_n$", COLORS["plum"], "-."),
    (mv_fine, r"$M_v$", COLORS["cerulean"], ":"),
    (d_fine.Mw, r"$M_w$", COLORS["crimson"], "--"),
    (d_fine.Mz, r"$M_z$", COLORS["carmine"], "-"),
]
for m_val, lbl, col, ls_style in moment_marks:
    axes[1].axvline(m_val, color=col, ls=ls_style, lw=1.25, label=lbl)
axes[1].set(
    xlabel=r"calibrated molar mass $M$ (g/mol)",
    ylabel=r"normalized RI signal $h$",
    xlim=(1.5e3, 1.6e6),
    ylim=(0.0, 0.85),
)
axes[1].legend(loc="upper left", fontsize=7.4)
panel_label(axes[1], "(b)", x=0.90, y=0.95)

show_figure(fig, "sol00_bimodal_and_sec")

# %% [markdown]
# **Figure S0.1.** (a) Bimodal blend dispersity $\mathcal{D}(w_2)$ for $M_1 = 10\ \mathrm{kg/mol}$ and $M_2 = 200\ \mathrm{kg/mol}$, peaking at $\mathcal{D}_{\max} = 5.5125$ when $w_2 = 0.50$ and remaining elevated at $\mathcal{D} = 1.857$ even when $w_2 = 0.95$. (b) Synthetic bimodal SEC chromatogram transformed to logarithmic molar mass $M$, showing the strict ordering $M_n < M_v < M_w < M_z$ across the oligomeric and high-mass modes.
