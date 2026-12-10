# %% [markdown]
# # 10 · Worked Solutions: Unentangled Dynamics (Rouse, Brownian Simulation, and Zimm)
#
# **Companion lesson:** [10_rouse_zimm_and_brownian_dynamics.ipynb](../../notebooks/part3_networks_dynamics/10_rouse_zimm_and_brownian_dynamics.ipynb)
#
# ---
#
# ## 1. Verify: Discrete Connectivity Spectrum, Gyration Sum Rule, and Brillouin-Edge Dispersion
#
# **Mathematical Strategy:** For an $N$-bead free-end Rouse chain, the internal eigenvalues $\lambda_p = 4\sin^2(p\pi / (2 N))$ for $p = 1, \dots, N - 1$ determine both the long-time plateau of the internal monomer MSD in Eq. (10.6) via the finite trigonometric identity
#
# $$\frac{1}{N}\sum_{p=1}^{N-1} \frac{1}{4\sin^2(p\pi / (2 N))} = \frac{N^2 - 1}{6 N} = \frac{R_{g,\mathrm{disc}}^2}{b^2},$$
#
# and the discrete-to-continuum relaxation-time dispersion ratio
#
# $$\frac{\tau_{p,\mathrm{disc}}}{\tau_R / p^2} = \frac{(p\pi / (2 N))^2}{\sin^2(p\pi / (2 N))},$$
#
# which starts near unity at $p = 1$ and approaches $(\pi / 2)^2 = \pi^2 / 4 \approx 2.4674$ as $p / N \to 1$.

# %%
from polyphys import dynamics

N_spec = 32
a_mat = np.zeros((N_spec, N_spec), dtype=float)
idx = np.arange(N_spec)
a_mat[idx, idx] = 2.0
a_mat[0, 0] = a_mat[-1, -1] = 1.0
a_mat[idx[:-1], idx[1:]] = -1.0
a_mat[idx[1:], idx[:-1]] = -1.0

eigs_num = np.linalg.eigvalsh(a_mat)
p_all = np.arange(N_spec, dtype=float)
eigs_exact = 4.0 * (np.sin(p_all * np.pi / (2.0 * N_spec)) ** 2)
assert np.allclose(eigs_num, eigs_exact, atol=1.0e-13)

gyr_sum = float(np.sum(1.0 / eigs_num[1:]) / N_spec)
gyr_exact = (N_spec**2 - 1.0) / (6.0 * N_spec)
assert np.isclose(gyr_sum, gyr_exact, rtol=1.0e-12)

p_int = np.arange(1, N_spec, dtype=float)
u_ang = p_int * np.pi / (2.0 * N_spec)
tau_ratio = (u_ang / np.sin(u_ang)) ** 2
assert np.all(np.diff(tau_ratio) > 0.0)
assert tau_ratio[0] < 1.001 and np.isclose(tau_ratio[-1], (np.pi**2 / 4.0) * ((N_spec - 1) / N_spec) ** 2, rtol=3.0e-3)

print(
    f"N = {N_spec} connectivity spectrum verified to max error {np.max(np.abs(eigs_num - eigs_exact)):.2e}\n"
    f"  Gyration sum (1/N)*sum(1/lambda_p) = {gyr_sum:.6f} vs exact (N^2 - 1)/(6 N) = {gyr_exact:.6f}\n"
    f"  Discrete/continuum tau_p ratio: p = 1 -> {tau_ratio[0]:.5f}, p = N - 1 -> {tau_ratio[-1]:.4f} (continuum edge pi^2/4 = {np.pi**2 / 4.0:.4f})"
)

# %% [markdown]
# ## 2. Diagnose: Euler–Maruyama Discrete-Time Variance Inflation and Stiff-Mode Blowup
#
# **Mathematical Strategy:** Projecting the 3D Euler–Maruyama update Eq. (10.10) onto orthonormal eigenvector $Q_{ip}$ for mode $p \ge 1$ gives the exact autoregressive AR(1) update $\tilde{\mathbf{q}}_p^{(n+1)} = (1 - \Delta t / \tau_{p,\mathrm{disc}})\tilde{\mathbf{q}}_p^{(n)} + \sqrt{2 k_B T\Delta t / \zeta}\ \boldsymbol{\eta}_p^{(n)}$. Taking stationary variances on both sides requires $\lvert 1 - \Delta t / \tau_{p,\mathrm{disc}}\rvert < 1$, i.e. $0 < \Delta t < \Delta t_{\mathrm{crit}} = 2\tau_{N-1,\mathrm{disc}}$, and solves to
#
# $$\left\langle\lvert\tilde{\mathbf{q}}_p\rvert^2\right\rangle_{\Delta t} = \frac{2(3 k_B T\Delta t / \zeta)}{1 - (1 - \Delta t / \tau_{p,\mathrm{disc}})^2} = \frac{b^2 / \lambda_p}{1 - \Delta t / (2\tau_{p,\mathrm{disc}})}, \qquad \frac{\left\langle\lvert\tilde{\mathbf{q}}_p\rvert^2\right\rangle_{\Delta t}}{\left\langle\lvert\tilde{\mathbf{q}}_p\rvert^2\right\rangle_0} - 1 = \frac{\Delta t}{2\tau_{p,\mathrm{disc}} - \Delta t} = \frac{\Delta t}{2\tau_{p,\mathrm{disc}}} + O(\Delta t^2).$$

# %%
N_dt = 16
M_dt = 600
k_sp, zeta_red, kt_red = 3.0, 1.0, 1.0
lam_max_16 = 4.0 * (np.sin((N_dt - 1) * np.pi / (2.0 * N_dt)) ** 2)
tau_min_16 = zeta_red / (k_sp * lam_max_16)
dt_crit_16 = 2.0 * tau_min_16

q_top_vec = np.sqrt(2.0 / N_dt) * np.cos((N_dt - 1) * np.pi * (np.arange(N_dt) + 0.5) / N_dt)
var0_exact = 3.0 * kt_red / (k_sp * lam_max_16)

dt_values = np.array([0.005, 0.01, 0.02, 0.04, 0.08, 0.12])
var_ratio_sim = np.empty_like(dt_values)
var_ratio_exact = 1.0 / (1.0 - dt_values / dt_crit_16)

rng_dt = np.random.default_rng(1042)
for idx_dt, dt_val in enumerate(dt_values):
    # Initialize in exact discrete-time stationary state after 40*tau_min burn-in, then sample 180 steps
    n_burn = max(40, int(round(25.0 * tau_min_16 / dt_val)))
    n_samp = 220
    bonds = rng_dt.normal(scale=np.sqrt(kt_red / k_sp), size=(M_dt, N_dt - 1, 3))
    r = np.concatenate([np.zeros((M_dt, 1, 3)), np.cumsum(bonds, axis=1)], axis=1)
    f_buf = np.empty_like(r)
    n_buf = np.empty_like(r)
    s_pref = float(dt_val * k_sp / zeta_red)
    n_pref = float(np.sqrt(2.0 * kt_red * dt_val / zeta_red))
    acc_var = 0.0
    for s in range(n_burn + n_samp):
        d = r[:, 1:, :] - r[:, :-1, :]
        f_buf[:, 0, :] = d[:, 0, :]
        f_buf[:, 1:-1, :] = d[:, 1:, :] - d[:, :-1, :]
        f_buf[:, -1, :] = -d[:, -1, :]
        rng_dt.standard_normal(out=n_buf)
        r += s_pref * f_buf + n_pref * n_buf
        if s >= n_burn:
            q_proj = np.einsum("n,mnd->md", q_top_vec, r)
            acc_var += float((q_proj * q_proj).sum(axis=-1).mean())
    var_ratio_sim[idx_dt] = (acc_var / n_samp) / var0_exact

assert np.allclose(var_ratio_sim, var_ratio_exact, rtol=0.025)
rel_inflation_exact = var_ratio_exact - 1.0
order_dt = float(np.log2(rel_inflation_exact[1] / rel_inflation_exact[0]))
assert abs(order_dt - 1.0) < 0.05

print(
    f"Stiffest Rouse mode (N = {N_dt}, p = 15): tau_15 = {tau_min_16:.5f}, dt_crit = 2*tau_15 = {dt_crit_16:.5f}\n"
    f"  dt = 0.005 -> simulated variance ratio = {var_ratio_sim[0]:.4f} (exact {var_ratio_exact[0]:.4f})\n"
    f"  dt = 0.120 -> simulated variance ratio = {var_ratio_sim[-1]:.4f} (exact {var_ratio_exact[-1]:.4f})"
)

# %% [markdown]
# ## 3. Extend: Good-Solvent versus $\Theta$-Solvent Zimm High-Frequency Viscoelastic Scaling
#
# **Mathematical Strategy:** For mode spectrum $\tau_p = \tau_1 p^{-3\nu}$ in Eq. (10.9), substituting continuous variable $u = (\omega\tau_1 / 2)^{1/(3\nu)} / p$ transforms the sums over $1 \ll (\omega\tau_1)^{1/(3\nu)} \ll N$ into contour integrals $\int_0^{\infty} u^{3\nu - 1} / (1 + u^{6\nu})\ du$, yielding $G'(\omega) \propto \omega^{1/(3\nu)}$, $G''(\omega) \propto \omega^{1/(3\nu)}$, and loss tangent $G''(\omega) / G'(\omega) = \tan[\pi / (6\nu)]$:
# - **Rouse $(3\nu \to 2)$:** exponent $1/2 = 0.500$, $\tan(\pi / 4) = 1.000$.
# - **Zimm $\Theta$ solvent $(\nu = 0.500)$:** exponent $2/3 \approx 0.6667$, $\tan(\pi / 3) = \sqrt{3} \approx 1.7321$.
# - **Zimm good solvent $(\nu = 0.588)$:** exponent $1 / (3 \times 0.588) \approx 0.5669$, $\tan[\pi / (6 \times 0.588)] \approx 1.2358$.

# %%
n_big = 400000
p_big = np.arange(1, n_big + 1, dtype=float)
w_probe = np.array([800.0, 840.0])


def eval_moduli_pair(stress_times: np.ndarray, w_arr: np.ndarray):
    xw = w_arr[:, None] * stress_times[None, :]
    return ((xw**2) / (1.0 + xw**2)).sum(axis=1), (xw / (1.0 + xw**2)).sum(axis=1)


spectra = {
    "Rouse": (0.5 / (p_big**2), 0.5, 1.0),
    "Zimm_theta": (0.5 * (p_big ** (-1.5)), 2.0 / 3.0, float(np.sqrt(3.0))),
    "Zimm_good": (0.5 * (p_big ** (-3.0 * 0.588)), 1.0 / (3.0 * 0.588), float(np.tan(np.pi / (6.0 * 0.588)))),
}
# Cross-check scalar helper dynamics.zimm_mode_time against vectorized p^(-3*nu)
assert np.isclose(dynamics.zimm_mode_time(5, 1.0, nu=0.588), 5.0 ** (-3.0 * 0.588), rtol=1.0e-14)

for label, (t_sig, exp_th, tand_th) in spectra.items():
    gp_v, gpp_v = eval_moduli_pair(t_sig, w_probe)
    exp_num = float(np.log(gp_v[1] / gp_v[0]) / np.log(w_probe[1] / w_probe[0]))
    tand_num = float(gpp_v[0] / gp_v[0])
    assert abs(exp_num - exp_th) < 0.015
    assert abs(tand_num - tand_th) < 0.04
    print(f"{label:<11}: d ln G'/d ln w = {exp_num:.4f} (theory {exp_th:.4f}), G''/G' = {tand_num:.3f} (theory {tand_th:.3f})")

fig, axes = figure(1, 2)

tau_disc_norm = (1.0 / (4.0 * (np.sin(p_int * np.pi / (2.0 * N_spec)) ** 2))) / (1.0 / (4.0 * (np.sin(np.pi / (2.0 * N_spec)) ** 2)))
axes[0].loglog(p_int, 1.0 / (p_int**2), "--", color="#555555", lw=1.5, label=r"continuum $p^{-2}$")
axes[0].loglog(
    p_int,
    tau_disc_norm,
    "o-",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.15,
    ms=3.8,
    lw=1.4,
    label=r"discrete $\tau_{p,\mathrm{disc}} / \tau_{1,\mathrm{disc}}$",
)
axes[0].annotate(
    r"Brillouin edge $\to \pi^2 / 4$",
    xy=(N_spec - 1, tau_disc_norm[-1]),
    xytext=(3.2, 4.5e-3),
    fontsize=7.3,
    color=COLORS["indigo"],
    arrowprops={"arrowstyle": "->", "color": COLORS["indigo"], "lw": 0.85},
)
axes[0].set(
    xlabel=r"internal Rouse mode index $p$",
    ylabel=r"normalized mode time $\tau_p / \tau_1$",
    xlim=(0.9, N_spec * 1.15),
    ylim=(7.0e-4, 1.4),
)
axes[0].legend(loc="upper right", fontsize=6.9)
panel_label(axes[0], "(a)", x=0.04, y=0.22)

dt_dense = np.linspace(0.0, 0.94 * dt_crit_16, 220)
axes[1].plot(
    dt_dense,
    1.0 / (1.0 - dt_dense / dt_crit_16),
    "-",
    color=COLORS["crimson"],
    lw=1.8,
    label=r"exact $(1 - \Delta t / \Delta t_{\mathrm{crit}})^{-1}$",
)
axes[1].plot(
    dt_values,
    var_ratio_sim,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.25,
    ms=4.8,
    label=r"Euler-Maruyama BD, $p = 15$",
)
axes[1].axhline(1.0, color="#777777", ls="--", lw=1.0, label="exact Boltzmann equipartition")
axes[1].axvline(dt_crit_16, color=COLORS["indigo"], ls=":", lw=1.1)
axes[1].annotate(
    r"$\Delta t_{\mathrm{crit}} = 2\tau_{N-1}$",
    xy=(dt_crit_16, 6.2),
    xytext=(0.068, 7.6),
    fontsize=7.3,
    color=COLORS["indigo"],
    arrowprops={"arrowstyle": "->", "color": COLORS["indigo"], "lw": 0.85},
)
axes[1].set(
    xlabel=r"time step $\Delta t / (\zeta b^2 / k_B T)$",
    ylabel=r"variance ratio $\langle\tilde{q}_{15}^2\rangle_{\Delta t} / \langle\tilde{q}_{15}^2\rangle_0$",
    xlim=(0.0, dt_crit_16 * 1.08),
    ylim=(0.85, 10.5),
)
axes[1].legend(loc="upper left", fontsize=6.8)
panel_label(axes[1], "(b)", x=0.04, y=0.60)

show_figure(fig, "sol10_discrete_modes_and_dt")

# %% [markdown]
# **Figure S10.1.** (a) Normalized discrete Rouse mode relaxation times $\tau_{p,\mathrm{disc}} / \tau_{1,\mathrm{disc}}$ across $p \in \{1, \dots, 31\}$ for an $N = 32$ bead-spring chain compared against continuum scaling $p^{-2}$, showing high-mode slowing by up to $\pi^2 / 4 \approx 2.47$ near the Brillouin zone edge. (b) Stationary Euler–Maruyama variance inflation of the stiffest internal mode $p = 15$ for $N = 16$ across $\Delta t \in [0.005, 0.12]$, matching the exact discrete-time AR(1) formula $(1 - \Delta t / \Delta t_{\mathrm{crit}})^{-1}$ prior to numerical instability at $\Delta t_{\mathrm{crit}} = 2\tau_{15} \approx 0.1683$ (**Tier 1 — Independent Numerical Verification**).
