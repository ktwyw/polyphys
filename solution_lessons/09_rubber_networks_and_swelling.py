# %% [markdown]
# # 09 · Worked Solutions: Rubber Networks, Finite Extensibility, and Gel Swelling
#
# **Companion lesson:** [09_rubber_networks_and_swelling.ipynb](../../notebooks/part3_networks_dynamics/09_rubber_networks_and_swelling.ipynb)
#
# ---
#
# ## 1. Verify: Small-Strain Tangent Moduli and $O(N^{-1})$ Asymptotic Convergence of Finite Extensibility
#
# **Mathematical Strategy:** Differentiating $\sigma_{\mathrm{eng}}(\lambda)$ at $\lambda = 1$ gives $d(\lambda - \lambda^{-2})/d\lambda\rvert_1 = 1 + 2 = 3$ (uniaxial), $d(\lambda - \lambda^{-3})/d\lambda\rvert_1 = 1 + 3 = 4$ (pure shear), and $d(\lambda - \lambda^{-5})/d\lambda\rvert_1 = 1 + 5 = 6$ (equibiaxial). Substituting the Taylor inversion $\mathcal{L}^{-1}(u) = 3 u + \frac{9}{5}u^3 + \frac{297}{175}u^5 + O(u^7)$ into Eq. (9.6) yields
#
# $$\sigma_{\mathrm{eng,FJC}}(\lambda) = \frac{G\sqrt{N}}{3}\left[\left(\frac{3\lambda}{\sqrt{N}} + \frac{9\lambda^3}{5 N^{3/2}}\right) - \lambda^{-3/2}\left(\frac{3}{\sqrt{N\lambda}} + \frac{9}{5 N^{3/2}\lambda^{3/2}}\right) + O(N^{-5/2})\right] = G\left(\lambda - \lambda^{-2}\right) + \frac{3 G}{5 N}\left(\lambda^3 - \lambda^{-3}\right) + O(N^{-2}).$$

# %%
from polyphys import rubber, single_chain

G_test = 0.50e6
eps = 1.0e-5
slope_uni = (rubber.uniaxial_stress(1.0 + eps, G_test) - rubber.uniaxial_stress(1.0 - eps, G_test)) / (2.0 * eps * G_test)
slope_ps = (((1.0 + eps) - (1.0 + eps) ** -3) - ((1.0 - eps) - (1.0 - eps) ** -3)) / (2.0 * eps)
slope_bi = (rubber.equibiaxial_stress(1.0 + eps, G_test) - rubber.equibiaxial_stress(1.0 - eps, G_test)) / (
    2.0 * eps * G_test
)
assert np.allclose([slope_uni, slope_ps, slope_bi], [3.0, 4.0, 6.0], rtol=1.0e-9)

lam_probe = 2.0
N_ladder = np.array([50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0])
nh_val = rubber.uniaxial_stress(lam_probe, G_test)
fjc_vals = np.array([rubber.finite_extensibility_stress(lam_probe, G_test, float(nv)) for nv in N_ladder])
diff_n = fjc_vals - nh_val
lead_coeff_exact = (3.0 * G_test / 5.0) * (lam_probe**3 - lam_probe**-3)
scaled_diff = N_ladder * diff_n

# Verify first-order scaling O(N^-1) and convergence of N * (sigma_FJC - sigma_NH) -> (3G/5)(lam^3 - lam^-3)
obs_order = float(np.log2(diff_n[-2] / diff_n[-1]))
assert abs(obs_order - 1.0) < 5.0e-3
assert np.isclose(scaled_diff[-1], lead_coeff_exact, rtol=3.0e-3)
print(
    f"Small-strain tangent slopes / G: uniaxial = {slope_uni:.6f}, pure shear = {slope_ps:.6f}, equibiaxial = {slope_bi:.6f}\n"
    f"Large-N finite-extensibility remainder at lambda = 2.0: observed order = {obs_order:.4f}, "
    f"N*Delta_sigma(N=3200)/G = {scaled_diff[-1] / G_test:.5f} vs exact (3/5)*(8 - 1/8) = {0.6 * (8.0 - 0.125):.5f}"
)

# %% [markdown]
# ## 2. Diagnose: Mooney Reduced-Stress Recovery and Cohen Padé Inverse-Langevin Error
#
# **Mathematical Strategy:** On a Mooney plot of $\sigma^{\ast}(\lambda) = \sigma_{\mathrm{eng}}/(\lambda - \lambda^{-2})$ versus $x = 1/\lambda \in (0, 1)$, neo-Hookean response is flat $(\sigma^{\ast} = G)$, Mooney–Rivlin response is affine $(\sigma^{\ast} = 2 C_1 + 2 C_2 x)$, and finite extensibility turns sharply upward as $x \to 1/\sqrt{N}^+$. Replacing exact bisection of $\mathcal{L}^{-1}(u)$ with Cohen's Padé rational approximant $u(3 - u^2)/(1 - u^2)$ preserves both the $3 u$ Gaussian slope and the $(1 - u)^{-1}$ pole order, incurring at most $\approx 4.9\%$ relative error near $u \approx 0.8$.

# %%
N_mr = 40.0
lam_max_mr = rubber.maximum_stretch(N_mr)
c1_true, c2_true = 0.18e6, 0.07e6
G_mr = 2.0 * (c1_true + c2_true)

lam_fit_pts = np.linspace(1.15, 2.80, 18)
sig_mr_synth = np.array([rubber.mooney_rivlin_stress(float(lv), c1_true, c2_true) for lv in lam_fit_pts])
c1_rec, c2_rec = rubber.fit_mooney_rivlin(lam_fit_pts.tolist(), sig_mr_synth.tolist())
assert np.allclose([c1_rec, c2_rec], [c1_true, c2_true], rtol=1.0e-12)

lam_sweep = np.linspace(1.04, 0.96 * lam_max_mr, 220)
inv_lam = 1.0 / lam_sweep
red_nh = np.full_like(lam_sweep, G_mr) / 1.0e6
red_mr = np.array(
    [rubber.mooney_reduced_stress(float(lv), rubber.mooney_rivlin_stress(float(lv), c1_true, c2_true)) for lv in lam_sweep]
) / 1.0e6
red_fjc_exact = np.array(
    [rubber.mooney_reduced_stress(float(lv), rubber.finite_extensibility_stress(float(lv), G_mr, N_mr)) for lv in lam_sweep]
) / 1.0e6


def three_chain_cohen(lv: float, G_mod: float, N_seg: float) -> float:
    rt_n = np.sqrt(N_seg)
    u1 = lv / rt_n
    u2 = 1.0 / (rt_n * np.sqrt(lv))
    return (G_mod * rt_n / 3.0) * (
        single_chain.inverse_langevin_cohen(u1) - single_chain.inverse_langevin_cohen(u2) / (lv**1.5)
    )


red_fjc_cohen = np.array(
    [rubber.mooney_reduced_stress(float(lv), three_chain_cohen(float(lv), G_mr, N_mr)) for lv in lam_sweep]
) / 1.0e6
max_rel_cohen = float(np.max(np.abs(red_fjc_cohen / red_fjc_exact - 1.0)))
assert 0.03 < max_rel_cohen < 0.055
print(
    f"Synthetic Mooney-Rivlin recovery: C1 = {c1_rec / 1e6:.4f} MPa (true {c1_true / 1e6:.4f}), "
    f"C2 = {c2_rec / 1e6:.4f} MPa (true {c2_true / 1e6:.4f})\n"
    f"Cohen Pade 3-chain max relative discrepancy across lambda in [1.04, 0.96*sqrt(N)]: {max_rel_cohen * 100:.2f}%"
)

# %% [markdown]
# ## 3. Extend: Spherical Balloon Inflation Limit-Point Instability and Finite-Extensibility Restiffening
#
# **Mathematical Strategy:** For a spherical membrane of unstretched radius $r_0$ and thickness $t_0 \ll r_0$, inflating to $r = \lambda r_0$ encloses volume $V_{\mathrm{gas}} = \frac{4}{3}\pi r_0^3\lambda^3$ and stores membrane energy $4\pi r_0^2 t_0 W_{\mathrm{bi}}(\lambda)$ with $dW_{\mathrm{bi}}/d\lambda = 2\sigma_{\mathrm{eng,bi}}(\lambda)$. Virtual work $P\ dV_{\mathrm{gas}} = 4\pi r_0^2 t_0\ dW_{\mathrm{bi}}$ gives dimensionless gauge pressure
#
# $$\tilde{P}(\lambda) = \frac{P(\lambda) r_0}{2 G t_0} = \frac{\sigma_{\mathrm{eng,bi}}(\lambda)}{G\lambda^2}.$$
#
# For a neo-Hookean shell, $\tilde{P}_{\mathrm{NH}}(\lambda) = \lambda^{-1} - \lambda^{-7}$, whose derivative $-\lambda^{-2} + 7\lambda^{-8}$ vanishes at $\lambda_{\mathrm{peak}} = 7^{1/6} \approx 1.38309$ with peak $\tilde{P}_{\max} = \frac{6}{7} 7^{-1/6} \approx 0.61979$. Replacing neo-Hookean biaxial stress with the three-chain equibiaxial Langevin stress $\sigma_{\mathrm{eng,bi,FJC}}(\lambda) = \frac{G\sqrt{N}}{3}\left[\mathcal{L}^{-1}(\lambda/\sqrt{N}) - \lambda^{-3}\mathcal{L}^{-1}(1/(\sqrt{N}\lambda^2))\right]$ arrests membrane thinning and produces a second ascending branch as $\lambda \to \sqrt{N}^-$.

# %%
def balloon_p_dimless_nh(lam_arr: np.ndarray) -> np.ndarray:
    return (1.0 / lam_arr) - (lam_arr**-7)


def balloon_p_dimless_fjc(lam_val: float, N_seg: float) -> float:
    rt_n = float(np.sqrt(N_seg))
    u1 = lam_val / rt_n
    u2 = 1.0 / (rt_n * (lam_val**2))
    sig_over_g = (rt_n / 3.0) * (single_chain.inverse_langevin(u1) - single_chain.inverse_langevin(u2) / (lam_val**3))
    return sig_over_g / (lam_val**2)


lam_peak_exact = 7.0 ** (1.0 / 6.0)
p_peak_exact = (6.0 / 7.0) * (7.0 ** (-1.0 / 6.0))
lam_bal_nh = np.linspace(1.0, 7.2, 400)
p_nh = balloon_p_dimless_nh(lam_bal_nh)
idx_max = int(np.argmax(p_nh))
assert abs(lam_bal_nh[idx_max] - lam_peak_exact) < 0.02
assert np.isclose(balloon_p_dimless_nh(np.array([lam_peak_exact]))[0], p_peak_exact, rtol=1.0e-14)

lam_25 = np.linspace(1.0, 0.96 * 5.0, 220)
p_25 = np.array([balloon_p_dimless_fjc(float(lv), 25.0) for lv in lam_25])
lam_49 = np.linspace(1.0, 0.96 * 7.0, 240)
p_49 = np.array([balloon_p_dimless_fjc(float(lv), 49.0) for lv in lam_49])

# Verify N-shaped non-monotonic curve for N = 49 (local maximum followed by local minimum and upturn)
dp_49 = np.diff(p_49)
sign_flips_49 = int(np.sum(np.diff(np.sign(dp_49)) != 0))
assert sign_flips_49 == 2 and p_49[-1] > p_peak_exact
print(
    f"Neo-Hookean balloon peak: lambda_peak = 7^(1/6) = {lam_peak_exact:.5f}, P_tilde_max = {p_peak_exact:.5f}\n"
    f"3-chain FJC balloon (N = 49, lam_max = 7): {sign_flips_49} stationary extrema (N-shaped inflation curve)"
)

fig, axes = figure(1, 2)

axes[0].plot(inv_lam, red_fjc_exact, "-", color=COLORS["crimson"], lw=1.8, label=r"3-chain Langevin, $N = 40$")
axes[0].plot(inv_lam, red_fjc_cohen, ":", color=COLORS["coral"], lw=1.6, label="3-chain Cohen Pade")
axes[0].plot(inv_lam, red_mr, "--", color=COLORS["cobalt"], lw=1.7, label="Mooney-Rivlin linear law")
axes[0].plot(
    1.0 / lam_fit_pts[::3],
    (sig_mr_synth[::3] / (lam_fit_pts[::3] - lam_fit_pts[::3] ** -2)) / 1.0e6,
    "o",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label="synthetic fit data",
)
axes[0].plot(inv_lam, red_nh, "-.", color="#666666", lw=1.3, label=r"neo-Hookean $\sigma^{\ast} = G$")
axes[0].set(
    xlabel=r"reciprocal stretch $1 / \lambda$",
    ylabel=r"Mooney reduced stress $\sigma^{\ast}$ (MPa)",
    xlim=(0.14, 1.0),
    ylim=(0.30, 1.65),
)
axes[0].legend(loc="upper right", fontsize=6.8)
panel_label(axes[0], "(a)", x=0.16, y=0.94)

axes[1].plot(lam_bal_nh, p_nh, "--", color="#555555", lw=1.5, label="neo-Hookean")
axes[1].plot(lam_25, p_25, "-", color=COLORS["cobalt"], lw=1.75, label=r"3-chain FJC, $N = 25$")
axes[1].plot(lam_49, p_49, "-", color=COLORS["crimson"], lw=1.8, label=r"3-chain FJC, $N = 49$")
axes[1].plot(lam_peak_exact, p_peak_exact, "o", color=COLORS["indigo"], ms=5.0, zorder=4)
axes[1].annotate(
    r"peak $\lambda = 7^{1/6}$",
    xy=(lam_peak_exact, p_peak_exact),
    xytext=(2.20, 0.65),
    fontsize=7.4,
    color=COLORS["indigo"],
    arrowprops={"arrowstyle": "->", "color": COLORS["indigo"], "lw": 0.85},
)
axes[1].set(
    xlabel=r"radial balloon stretch $\lambda = r / r_0$",
    ylabel=r"dimensionless pressure $P r_0 / (2 G t_0)$",
    xlim=(1.0, 7.2),
    ylim=(0.0, 1.25),
)
axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 0.86), fontsize=6.4)
panel_label(axes[1], "(b)", x=0.04, y=0.95)

show_figure(fig, "sol09_mooney_and_balloon")

# %% [markdown]
# **Figure S9.1.** (a) Mooney reduced-stress plot $\sigma^{\ast}(\lambda) = \sigma_{\mathrm{eng}}/(\lambda - \lambda^{-2})$ against $1/\lambda$, contrasting horizontal neo-Hookean response, synthetic Mooney–Rivlin linear parameter recovery (**Tier 2 — Synthetic Inverse / Identifiability Test**), and the high-stretch upturn of exact versus Cohen-Padé three-chain finite extensibility at $N = 40$ (**Tier 1 — Independent Numerical Verification**). (b) Dimensionless spherical balloon inflation pressure $P r_0 / (2 G t_0)$ versus $\lambda = r / r_0$, showing the neo-Hookean limit-point instability at $\lambda_{\mathrm{peak}} = 7^{1/6} \approx 1.383$ and the $N$-shaped finite-extensibility restiffening branches for $N \in \{25, 49\}$.
