# %% [markdown]
# # 08 · Worked Solutions: Block Copolymer Microphase Separation and Leibler RPA
#
# **Companion lesson:** [08_block_copolymers_and_leibler_rpa.ipynb](../../notebooks/part2_solutions_blends/08_block_copolymers_and_leibler_rpa.ipynb)
#
# ---
#
# ## 1. Verify: Inverse-Peak SAXS Scaling $N / S(q^{\ast})$ and Asymptotic Limits of $F(x, f)$
#
# **Mathematical Strategy:** At the fixed wavevector $q^{\ast}(f) = \sqrt{x^{\ast}(f)} / R_g$ minimizing $F(x, f)$, Eq. (8.7) defines $F(x^{\ast}(f), f) = 2(\chi N)_s(f)$, so Eq. (8.4) simplifies directly to $N / S(q^{\ast}) = 2[(\chi N)_s(f) - \chi N]$, which is linear in $\chi N$ with slope $-2$ and horizontal intercept $(\chi N)_s(f)$ for every composition $f \in (0, 1)$. Meanwhile, Eqs. (8.5) and (8.6) require $x F(x, f) \to 3 / [2 f^2(1 - f)^2]$ as $x \to 0^+$ and $F(x, f) / x \to 1 / [2 f(1 - f)]$ as $x \to \infty$.

# %%
from polyphys import blends
from polyphys._solvers import linear_fit, minimize_scalar

N_ex, b_ex = 200.0, 0.65
rg_ex = b_ex * np.sqrt(N_ex / 6.0)
chi_n_scan = np.linspace(1.0, 10.2, 19)

saxs_curves = {}
for f_val in (0.50, 0.35):
    cn_s = blends.leibler_spinodal(f_val)
    q_star = np.sqrt(blends.leibler_peak_position(f_val)) / rg_ex
    inv_s = np.array(
        [1.0 / blends.diblock_structure_factor(q_star, f_val, N_ex, cn / N_ex, b_ex) for cn in chi_n_scan]
    )
    slope, intercept, r2 = linear_fit(chi_n_scan.tolist(), inv_s.tolist())
    cn_intercept = -intercept / slope
    assert np.isclose(slope, -2.0, rtol=1.0e-10)
    assert np.isclose(cn_intercept, cn_s, rtol=1.0e-10)
    assert r2 > 1.0 - 1.0e-15
    saxs_curves[f_val] = (cn_s, inv_s)

    # Verify small-x and large-x asymptotes of F(x, f)
    x_small = 1.0e-6
    x_large = 1.0e5
    lim_small_exact = 3.0 / (2.0 * (f_val**2) * ((1.0 - f_val) ** 2))
    lim_large_exact = 1.0 / (2.0 * f_val * (1.0 - f_val))
    assert np.isclose(x_small * blends.leibler_F(x_small, f_val), lim_small_exact, rtol=2.0e-4)
    assert np.isclose(blends.leibler_F(x_large, f_val) / x_large, lim_large_exact, rtol=2.0e-4)

print(
    f"SAXS linear law N/S(q*) = 2[(chi N)_s - chi N] verified:\n"
    f"  f = 0.50 -> zero crossing = {saxs_curves[0.50][0]:.5f}, x*F(0+) = {1e-6 * blends.leibler_F(1e-6, 0.5):.4f} (exact 24.0000)\n"
    f"  f = 0.35 -> zero crossing = {saxs_curves[0.35][0]:.5f}, x*F(0+) = {1e-6 * blends.leibler_F(1e-6, 0.35):.4f} "
    f"(exact {3.0 / (2.0 * 0.35**2 * 0.65**2):.4f})"
)

# %% [markdown]
# ## 2. Diagnose: Floating-Point Cancellation in Unguarded $g_1(f, x)$ Near the Correlation Hole
#
# **Mathematical Strategy:** In IEEE-754 float64 arithmetic with $\varepsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$, evaluating $f x + e^{-f x} - 1$ directly when $y = f x \ll 1$ computes a residual of magnitude $\frac{1}{2}y^2$ from numbers of order unity, leaving relative error $\sim \varepsilon_{\mathrm{mach}} / y^2$ in $g_1(f, x)$. Even worse, the denominator of $F(x, f)$ subtracts $g_A g_B$ and $\frac{1}{4}(g_1 - g_A - g_B)^2$ whose leading $O(1)$ terms cancel analytically to leave $\frac{2}{3}f^2(1 - f)^2 x$; rounding errors of size $\varepsilon_{\mathrm{mach}} / x^2$ in $g_1$ therefore corrupt the $O(x)$ denominator with noise of relative magnitude $\varepsilon_{\mathrm{mach}} / x^3$, causing $> 1\%$ breakdown near $x \sim (\varepsilon_{\mathrm{mach}} / 0.01)^{1/3} \approx 3 \times 10^{-5}$.

# %%
def leibler_F_naive(x_arr: np.ndarray, f: float = 0.5) -> np.ndarray:
    """Deliberately unguarded float64 implementation of Eq. (8.4) without a small-x Taylor series."""
    def g_naive(fv):
        return 2.0 * (fv * x_arr + np.exp(-fv * x_arr) - 1.0) / (x_arr**2)

    gf, ga, gb = g_naive(1.0), g_naive(f), g_naive(1.0 - f)
    denom = ga * gb - 0.25 * (gf - ga - gb) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(denom > 0.0, gf / denom, np.nan)


x_probe = np.geomspace(1.0e-8, 1.0e-1, 141)
xf_guarded = np.array([xv * blends.leibler_F(float(xv), 0.5) for xv in x_probe])
xf_naive = x_probe * leibler_F_naive(x_probe, 0.5)
rel_err_naive = np.abs(xf_naive - xf_guarded) / xf_guarded

# Locate largest x where naive evaluation exceeds 1% relative error (or becomes NaN)
bad_mask = np.isnan(rel_err_naive) | (rel_err_naive > 0.01)
x_breakdown = float(x_probe[bad_mask].max())
assert 1.0e-5 < x_breakdown < 2.0e-4
assert np.all(np.abs(xf_guarded[:20] - 24.0) < 1.0e-3)
print(
    f"Naive float64 F(x, 0.5) exceeds 1% relative error below x = {x_breakdown:.3e} "
    f"(q R_g = {np.sqrt(x_breakdown):.3e});\n"
    f"Guarded series holds x*F(1e-8, 0.5) = {xf_guarded[0]:.8f} vs exact 24.00000000"
)

# %% [markdown]
# ## 3. Extend: Semenov Strong-Segregation Minimization versus Weak-Segregation Period Scaling
#
# **Mathematical Strategy:** Minimizing Semenov's lamellar free energy per chain Eq. (8.9),
#
# $$\frac{F_{\mathrm{lam}}(d)}{k_B T} = \frac{2 N b}{d}\sqrt{\frac{\chi}{6}} + \frac{\pi^2 d^2}{32 N b^2},$$
#
# by setting $\partial(F_{\mathrm{lam}}/k_B T)/\partial d = -\frac{2 N b}{d^2}\sqrt{\chi/6} + \frac{\pi^2 d}{16 N b^2} = 0$ yields $d^3 = \frac{32}{\pi^2\sqrt{6}} b^3 N^2 \chi^{1/2}$, or $d_{\mathrm{strong}} = c_{\mathrm{Sem}} b N^{2/3}\chi^{1/6}$ with exact prefactor $c_{\mathrm{Sem}} = (32/\pi^2)^{1/3} 6^{-1/6} \approx 1.097973$. Equating $d_{\mathrm{strong}}(N)$ to $d_{\mathrm{weak}}(N) = [2\pi / \sqrt{6 x^{\ast}(1/2)}] b N^{1/2}$ shows that the strong-segregation formula already exceeds $d_{\mathrm{weak}}$ for $\chi N > [2\pi / (\sqrt{6 x^{\ast}} c_{\mathrm{Sem}})]^6 \approx 3.00$ — hence throughout the entire ordered regime $\chi N > 10.495$.

# %%
chi_ss, b_ss = 0.10, 0.65
c_semenov_exact = ((32.0 / (np.pi**2)) ** (1.0 / 3.0)) * (6.0 ** (-1.0 / 6.0))
assert np.isclose(c_semenov_exact, 1.097972, rtol=1.0e-5)

N_grid = np.geomspace(100.0, 10000.0, 29)
d_num = np.array(
    [
        minimize_scalar(
            lambda dv, nv=float(nv): 2.0 * nv * b_ss * np.sqrt(chi_ss / 6.0) / dv + (np.pi**2) * (dv**2) / (32.0 * nv * (b_ss**2)),
            1.0,
            1200.0,
            tol=1.0e-11,
        )
        for nv in N_grid
    ]
)
d_analytic = np.array([blends.lamellar_period(float(nv), chi_ss, b_ss, prefactor=c_semenov_exact) for nv in N_grid])
d_weak = np.array([blends.weak_segregation_period(float(nv), b_ss, 0.5) for nv in N_grid])

assert np.allclose(d_num, d_analytic, rtol=1.0e-6)
assert np.all(d_num > d_weak)

slope_ss, _, _ = linear_fit(np.log(N_grid).tolist(), np.log(d_num).tolist())
slope_ws, _, _ = linear_fit(np.log(N_grid).tolist(), np.log(d_weak).tolist())
assert abs(slope_ss - 2.0 / 3.0) < 1.0e-9 and abs(slope_ws - 0.5) < 1.0e-12

x_star_half = blends.leibler_peak_position(0.5)
chi_n_cross = ((2.0 * np.pi) / (np.sqrt(6.0 * x_star_half) * c_semenov_exact)) ** 6
n_cross = chi_n_cross / chi_ss
print(
    f"Semenov prefactor c_Sem = {c_semenov_exact:.6f}; max rel diff (golden-section vs analytic) = "
    f"{np.max(np.abs(d_num / d_analytic - 1.0)):.2e}\n"
    f"Fitted exponents: d_strong ~ N^{slope_ss:.6f} (exact 2/3), d_weak ~ N^{slope_ws:.6f} (exact 1/2)\n"
    f"Scaling crossover d_strong = d_weak at chi*N = {chi_n_cross:.2f} -> N = {n_cross:.1f} for chi = {chi_ss:.2f}"
)

fig, axes = figure(1, 2)

cc_line = np.linspace(0.0, 22.0, 200)
for f_val, col, mstyle in ((0.50, COLORS["cobalt"], "o"), (0.35, COLORS["crimson"], "s")):
    cn_s, inv_s = saxs_curves[f_val]
    axes[0].plot(cc_line, np.maximum(0.0, 2.0 * (cn_s - cc_line)), "-", color=col, lw=1.6, label=rf"exact $f = {f_val:.2f}$")
    axes[0].plot(
        chi_n_scan[::2],
        inv_s[::2],
        mstyle,
        color=col,
        mfc="white",
        mew=1.2,
        ms=4.6,
        label=rf"RPA peak, $f = {f_val:.2f}$",
    )
axes[0].set(
    xlabel=r"segregation strength $\chi N$",
    ylabel=r"inverse peak intensity $N / S(q^{\ast})$",
    xlim=(0.0, 20.5),
    ylim=(0.0, 38.0),
)
axes[0].legend(loc="upper right", fontsize=7.0)
panel_label(axes[0], "(a)", x=0.04, y=0.94)

axes[1].loglog(N_grid, d_analytic, "-", color=COLORS["crimson"], lw=1.8, label=r"Semenov Eq. (8.10), $N^{2/3}$")
axes[1].loglog(
    N_grid[::4],
    d_num[::4],
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.2,
    ms=4.8,
    label=r"minimized $F_{\mathrm{lam}}(d)$",
)
axes[1].loglog(N_grid, d_weak, "--", color=COLORS["cobalt"], lw=1.6, label=r"weak-segregation $2\pi / q^{\ast}$, $N^{1/2}$")
slope_triangle(axes[1], 1600.0, 95.0, 2.0 / 3.0, width_decades=0.45, above=True, label=r"$N^{2/3}$")
slope_triangle(axes[1], 1200.0, 23.0, 0.5, width_decades=0.45, above=False, label=r"$N^{1/2}$")
axes[1].set(
    xlabel=r"chain polymerization index $N$",
    ylabel=r"lamellar domain period $d$ (nm)",
    xlim=(100.0, 10000.0),
    ylim=(8.0, 340.0),
)
axes[1].legend(loc="upper left", fontsize=6.8)
panel_label(axes[1], "(b)", x=0.86, y=0.14)

show_figure(fig, "sol08_domain_scaling_and_asymmetry")

# %% [markdown]
# **Figure S8.1.** (a) Linear mean-field inverse-peak intensity $N / S(q^{\ast}) = 2[(\chi N)_s(f) - \chi N]$ for symmetric $f = 0.50$ with $(\chi N)_s = 10.495$ and asymmetric $f = 0.35$ with $(\chi N)_s = 12.562$ diblock melts (**Tier 1 — Independent Numerical Verification**). (b) Symmetric lamellar domain period $d(N)$ at $\chi = 0.10$ and $b = 0.65\ \mathrm{nm}$ comparing golden-section minimization of Eq. (8.9) (open circles) against Semenov's analytical $N^{2/3}$ strong-segregation law Eq. (8.10) (solid crimson) and the weak-segregation $N^{1/2}$ law Eq. (8.8) (dashed cobalt).
