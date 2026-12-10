# %% [markdown]
# # 01 · Worked Solutions: Step-Growth, Chain-Growth, Copolymer Drift, and Gelation
#
# **Companion lesson:** [01_polymerization_kinetics_and_gelation.ipynb](../../notebooks/part1_chains_elasticity/01_polymerization_kinetics_and_gelation.ipynb)
#
# Each worked solution states the mathematical strategy, cross-checks analytical formulas against `polyphys.polymerization`, and visualizes the Flory-Stockmayer gelation boundary alongside Skeist ODE convergence and batch drift.
#
# ## 1. Verify: Chain-stopper ceiling and Mayo chain-transfer regression
#
# **Mathematical Strategy:** Apply Eq. (1.2) with $N_A = 2(1.000) = 2.000\ \mathrm{mol}$, $N_B = 2(1.000) = 2.000\ \mathrm{mol}$, and $N_{B'} = 0.015\ \mathrm{mol}$ to obtain $r_{\mathrm{eff}} = 2.000 / (2.000 + 0.030) = 200 / 203$. Evaluate Eq. (1.1) at $p = 0.995$ and $p = 1.000$. Then generate Mayo chain-transfer degrees of polymerization across $[S]/[M] \in [0.0, 2.0]$ via `polymerization.mayo` and verify by least-squares regression that $1/X_n = (1/X_{n,0} + C_M) + C_S([S]/[M])$ recovers both slope and intercept to machine precision.

# %%
import math
from polyphys import polymerization

n_aa, n_bb, n_stop = 1.000, 1.000, 0.015
r_eff_exact = (2.0 * n_aa) / (2.0 * n_bb + 2.0 * n_stop)
r_eff_pkg = polymerization.monofunctional_ratio(n_aa, n_bb, n_stop)

xn_995_exact = (1.0 + r_eff_exact) / (1.0 + r_eff_exact - 2.0 * r_eff_exact * 0.995)
xn_100_exact = (1.0 + r_eff_exact) / (1.0 - r_eff_exact)
xn_995_pkg = polymerization.carothers(0.995, r=r_eff_pkg)
xn_100_pkg = polymerization.step_growth_limit(r_eff_pkg)

s_over_m = np.linspace(0.0, 2.0, 11)
xn0_val, cm_val, cs_val = 4000.0, 6.0e-5, 1.2e-4
xn_mayo_arr = np.asarray(
    [polymerization.mayo(xn0_val, c_m=cm_val, c_s=cs_val, solvent_ratio=float(sr)) for sr in s_over_m]
)
slope_fit, intercept_fit = np.polyfit(s_over_m, 1.0 / xn_mayo_arr, 1)

assert np.isclose(r_eff_pkg, r_eff_exact, rtol=1.0e-14)
assert np.isclose(xn_995_pkg, xn_995_exact, rtol=1.0e-14)
assert np.isclose(xn_100_pkg, xn_100_exact, rtol=1.0e-14)
assert np.isclose(slope_fit, cs_val, rtol=1.0e-13)
assert np.isclose(intercept_fit, 1.0 / xn0_val + cm_val, rtol=1.0e-13)

print(
    f"Nylon stopper r_eff = {r_eff_pkg:.6f}: X_n(p=0.995) = {xn_995_pkg:.2f}, ceiling X_n(p=1) = {xn_100_pkg:.2f}\n"
    f"Mayo fit: C_S = {slope_fit:.3e} (exact {cs_val:.3e}), intercept = {intercept_fit:.3e} (exact {1.0 / xn0_val + cm_val:.3e})"
)

# %% [markdown]
# ## 2. Diagnose: Flory-Stockmayer gelation map and non-gelling stoichiometric threshold
#
# **Mathematical Strategy:** Setting $p_c \le 1$ in Eq. (1.4), $p_c = [r(1 + \rho(f - 2))]^{-1/2} \le 1$, yields the exact feasibility inequality $r[1 + \rho(f - 2)] \ge 1$, or equivalently
#
# $$\rho \ge \rho_{\min}(r) = \frac{1/r - 1}{f - 2}.$$
#
# For $f = 3$, $r = 1.00$ gels for every $\rho > 0$; $r = 0.85$ requires $\rho \ge 3 / 17 \approx 0.1765$; and $r = 0.65$ requires $\rho \ge 7 / 13 \approx 0.5385$. At every gelling state with $p_c < 1$, the generalized Carothers number average of linear-equivalent structural units remains bounded because the sol still contains numerous small oligomers.

# %%
f_branch = 3.0
rho_grid = np.linspace(0.05, 1.00, 191)
r_list = [1.00, 0.85, 0.65]
pc_curves = {}

for r_val in r_list:
    pc_arr = np.asarray([polymerization.gel_point(f=f_branch, r=r_val, rho=float(rv)) for rv in rho_grid])
    pc_curves[r_val] = pc_arr
    rho_min_exact = (1.0 / r_val - 1.0) / (f_branch - 2.0)
    if rho_min_exact >= 0.05:
        pc_at_boundary = polymerization.gel_point(f=f_branch, r=r_val, rho=rho_min_exact)
        assert np.isclose(pc_at_boundary, 1.0, rtol=1.0e-14)
    gelling_mask = pc_arr < 1.0 - 1.0e-9
    xn_gelling = [polymerization.carothers(float(pc_v), r=r_val) for pc_v in pc_arr[gelling_mask]]
    assert all(math.isfinite(xv) and xv > 1.0 for xv in xn_gelling)
    print(
        f"r = {r_val:.2f} | rho_min = {max(0.0, rho_min_exact):.4f} | "
        f"p_c(rho=1) = {pc_arr[-1]:.4f} | Carothers X_n at p_c(rho=1) = {polymerization.carothers(float(pc_arr[-1]), r=r_val):.2f}"
    )

# %% [markdown]
# ## 3. Extend: Skeist ODE convergence order — $O(\Delta u)$ versus $O(\Delta u^2)$ — and cumulative drift
#
# **Mathematical Strategy:** For styrene/MMA with $r_1 = 0.52$ and $r_2 = 0.46$ starting below the azeotrope at $f_{1,0} = 0.25$, $F_1(0.25) \approx 0.326 > f_{1,0}$, so monomer $1$ depletes faster and $f_1(p)$ drifts monotonically toward $0$ as $p \to 0.98$. We invert the exact Meyer-Lowry integral Eq. (1.9) via `polyphys._solvers.bisect` at $p_{\max} = 0.98$ to obtain the reference terminal feed $f_1^{\mathrm{exact}}(0.98)$ to $10^{-14}$, then measure terminal errors $\lvert f_{1,N} - f_1^{\mathrm{exact}} \rvert$ across $N_{\mathrm{step}} \in \{25, 50, 100, 200, 400, 800\}$ for forward Euler (`composition_drift`) and second-order midpoint (`skeist_midpoint`).

# %%
import math
from polyphys._solvers import bisect

r1_s, r2_s, f1_0_s, p_max_s = 0.52, 0.46, 0.25, 0.98


def mayo_lewis_scalar(f1_v: float, r1_v: float, r2_v: float) -> float:
    f2_v = 1.0 - f1_v
    return (r1_v * f1_v**2 + f1_v * f2_v) / (r1_v * f1_v**2 + 2.0 * f1_v * f2_v + r2_v * f2_v**2)


def meyer_lowry_residual(f1_v: float, target_p: float) -> float:
    alpha_ml = r2_s / (1.0 - r2_s)
    beta_ml = r1_s / (1.0 - r1_s)
    gamma_ml = (1.0 - r1_s * r2_s) / ((1.0 - r1_s) * (1.0 - r2_s))
    delta_ml = (1.0 - r2_s) / (2.0 - r1_s - r2_s)
    one_minus_p = (
        (f1_v / f1_0_s) ** alpha_ml
        * ((1.0 - f1_v) / (1.0 - f1_0_s)) ** beta_ml
        * ((f1_0_s - delta_ml) / (f1_v - delta_ml)) ** gamma_ml
    )
    return (1.0 - target_p) - one_minus_p


def skeist_rk2_run(n_steps: int):
    u_max = -math.log(1.0 - p_max_s)
    du = u_max / n_steps
    u_arr = np.linspace(0.0, u_max, n_steps + 1)
    p_arr = 1.0 - np.exp(-u_arr)
    f1_arr = np.empty(n_steps + 1, dtype=float)
    F1_arr = np.empty(n_steps + 1, dtype=float)
    f1 = f1_0_s
    for idx in range(n_steps + 1):
        F1 = mayo_lewis_scalar(f1, r1_s, r2_s)
        f1_arr[idx] = f1
        F1_arr[idx] = F1
        if idx < n_steps:
            f_mid = min(max(f1 + 0.5 * du * (f1 - F1), 0.0), 1.0)
            F_mid = mayo_lewis_scalar(f_mid, r1_s, r2_s)
            f1 = min(max(f1 + du * (f_mid - F_mid), 0.0), 1.0)
    return p_arr, f1_arr, F1_arr


f1_exact_end = bisect(lambda fv: meyer_lowry_residual(fv, p_max_s), 1.0e-9, f1_0_s)

step_grid = np.array([25, 50, 100, 200, 400, 800])
err_euler = []
err_rk2 = []
for ns in step_grid:
    euler_out = polymerization.composition_drift(f1_0_s, r1_s, r2_s, conversion=p_max_s, steps=int(ns))
    _, f1_rk2_ns, _ = skeist_rk2_run(int(ns))
    err_euler.append(abs(euler_out[-1][1] - f1_exact_end))
    err_rk2.append(abs(float(f1_rk2_ns[-1]) - f1_exact_end))

err_euler = np.asarray(err_euler)
err_rk2 = np.asarray(err_rk2)
order_euler = float(-np.polyfit(np.log(step_grid[-4:]), np.log(err_euler[-4:]), 1)[0])
order_rk2 = float(-np.polyfit(np.log(step_grid[-4:]), np.log(err_rk2[-4:]), 1)[0])

assert 0.95 < order_euler < 1.05
assert 1.95 < order_rk2 < 2.05
assert err_rk2[-1] < 1.0e-7

p_fine, f1_fine, F1_fine = skeist_rk2_run(1200)
F1_cum_fine = np.where(p_fine > 1.0e-12, (f1_0_s - (1.0 - p_fine) * f1_fine) / np.maximum(p_fine, 1.0e-12), F1_fine[0])
assert np.isclose(F1_cum_fine[-1], (f1_0_s - (1.0 - p_max_s) * f1_exact_end) / p_max_s, rtol=1.0e-6)

print(
    f"Exact terminal feed f1(p=0.98) = {f1_exact_end:.8f}\n"
    f"Observed convergence orders: forward Euler = {order_euler:.3f} (theory 1.0), midpoint RK2 = {order_rk2:.3f} (theory 2.0)"
)

p_bench_pts = np.array([0.15, 0.40, 0.65, 0.85, 0.95, 0.98])
f1_bench_pts = np.asarray([bisect(lambda fv, pv=pv: meyer_lowry_residual(fv, float(pv)), 1.0e-9, f1_0_s) for pv in p_bench_pts])

fig, axes = figure(1, 2)

axes[0].axhspan(1.0, 1.55, color=COLORS["peach"], alpha=0.55, label=r"non-gelling, $p_c > 1$")
axes[0].plot(rho_grid, pc_curves[1.00], "-", color=COLORS["cobalt"], label=r"$r = 1.00$")
axes[0].plot(rho_grid, pc_curves[0.85], "--", color=COLORS["cerulean"], label=r"$r = 0.85$")
axes[0].plot(rho_grid, pc_curves[0.65], "-.", color=COLORS["crimson"], label=r"$r = 0.65$")
axes[0].axhline(1.0, color="#666666", ls=":", lw=1.0)
axes[0].set(
    xlabel=r"brancher group fraction $\rho$",
    ylabel=r"critical gel conversion $p_c$",
    xlim=(0.05, 1.0),
    ylim=(0.62, 1.52),
)
axes[0].legend(loc="upper right", fontsize=7.3)
panel_label(axes[0], "(a)", x=0.04, y=0.22)

axes[1].plot(p_fine, f1_fine, "-", color=COLORS["cobalt"], label=r"remaining feed $f_1(p)$")
axes[1].plot(p_fine, F1_fine, "--", color=COLORS["crimson"], label=r"instantaneous $F_1(p)$")
axes[1].plot(p_fine, F1_cum_fine, "-.", color=COLORS["cerulean"], label=r"cumulative $\langle F_1 \rangle(p)$")
axes[1].plot(
    p_bench_pts,
    f1_bench_pts,
    "o",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.3,
    ms=4.8,
    label="Meyer-Lowry exact",
)
axes[1].set(
    xlabel=r"overall monomer conversion $p$",
    ylabel=r"monomer-1 mole fraction",
    xlim=(0.0, 1.0),
    ylim=(0.0, 0.42),
)
axes[1].legend(loc="lower left", fontsize=7.3)
panel_label(axes[1], "(b)")

show_figure(fig, "sol01_gelation_and_skeist")

# %% [markdown]
# **Figure S1.1.** (a) Flory-Stockmayer critical gel conversion $p_c(\rho)$ for trifunctional $A\text{--}A + B\text{--}B + B_3$ mixtures across $r \in \{1.00, 0.85, 0.65\}$; entering the shaded region $p_c > 1$ prevents network percolation even at full minority-group conversion. (b) Off-azeotropic batch copolymerization of styrene/MMA with $r_1 = 0.52$ and $r_2 = 0.46$ starting at $f_{1,0} = 0.25$: midpoint Skeist integration matches exact Meyer-Lowry roots (open circles) while cumulative copolymer composition $\langle F_1 \rangle(p)$ converges smoothly toward the initial feed $f_{1,0} = 0.25$ as $p \to 1$.
