# %% [markdown]
# # 07 · Worked Solutions: Polymer Blends, Interfacial Profiles, and Spinodal Decomposition
#
# **Companion lesson:** [07_blends_interfaces_and_spinodal.ipynb](../../notebooks/part2_solutions_blends/07_blends_interfaces_and_spinodal.ipynb)
#
# ## 1. Verify: Broseta finite-$N$ interfacial convergence and RPA SANS spinodal extrapolation
#
# **Mathematical Strategy:** Expanding Eq. (7.5) for $\chi N \gg 2\ln 2$ via $(1 - \epsilon)^{-1/2} = 1 + \frac{1}{2}\epsilon + O(\epsilon^2)$ with $\epsilon = 2\ln 2 / (\chi N)$ yields $w(N) / w_\infty - 1 = \ln 2 / (\chi N) + O((\chi N)^{-2})$, demonstrating first-order $O(N^{-1})$ convergence to the Helfand–Tagami asymptote $w_\infty = 2 b / \sqrt{6\chi}$. In the homogeneous regime $\chi < \chi_c = 2/N$ of a symmetric blend at $\phi_0 = 1/2$, Eq. (7.6) gives $v_0 / S(q) = 4 / [N P_{\mathrm{Debye}}(q^2 R_g^2)] - 2\chi$, so the zero-angle inverse intensity $v_0 / S(0) = 4/N - 2\chi = 2(\chi_c - \chi)$ extrapolates linearly to zero precisely at $\chi_c = 2/N$.

# %%
import math
from polyphys import blends
from polyphys.polymers import CHI_PARAMETERS

ps_pmma = CHI_PARAMETERS[("PS", "PMMA")]
chi_450 = ps_pmma.chi(450.0)
b_ps_pmma = 0.70
w_inf = blends.interfacial_width(chi_450, b_ps_pmma)

N_grid = np.geomspace(100.0, 2.0e4, 40)
w_N = np.array([blends.finite_chain_interfacial_width(chi_450, b_ps_pmma, float(nv)) for nv in N_grid])
rel_excess = w_N / w_inf - 1.0
asymp_lead = np.log(2.0) / (chi_450 * N_grid)

# Verify leading O(1/N) asymptotic slope and <1% discrepancy at N >= 5000
high_n_mask = N_grid >= 5000.0
assert np.allclose(rel_excess[high_n_mask], asymp_lead[high_n_mask], rtol=1.5e-2)

N_rpa, b_rpa = 200.0, 1.0
chi_c_rpa = blends.critical_chi(N_rpa, N_rpa)  # 0.010
chi_s_grid = np.linspace(0.002, 0.0095, 16)
inv_s0 = np.array([1.0 / blends.rpa_structure_factor(1.0e-7, 0.50, N_rpa, N_rpa, float(cv), b_rpa) for cv in chi_s_grid])
slope_rpa, int_rpa = np.polyfit(chi_s_grid, inv_s0, 1)
chi_c_extrap = -int_rpa / slope_rpa
assert np.isclose(slope_rpa, -2.0, rtol=1.0e-7)
assert np.isclose(chi_c_extrap, chi_c_rpa, rtol=1.0e-7)
print(
    f"PS/PMMA 450 K (chi = {chi_450:.4f}): w_inf = {w_inf:.3f} nm, w(N=200) = {blends.finite_chain_interfacial_width(chi_450, b_ps_pmma, 200.0):.3f} nm | "
    f"RPA S(0)^-1 extrapolated chi_c = {chi_c_extrap:.6f} (exact 2/N = {chi_c_rpa:.6f})"
)

# %% [markdown]
# ## 2. Diagnose: Exponential damping of small fluctuations inside the metastable zone
#
# **Mathematical Strategy:** At $N = 100$ and $\chi = 0.030$ where $\chi N = 3.0$, the binodal and spinodal lower branches lie at $\phi' \approx 0.0707$ and $\phi_{s1} = \frac{1}{2}(1 - \sqrt{1 - 2/3}) \approx 0.2113$. At $\phi_0 = 0.15 \in (\phi', \phi_{s1})$, the mixture is globally supersaturated (`decomposition_mechanism` returns `'metastable (nucleation and growth)'`), yet its local curvature $f''(0.15) = \frac{1}{15} + \frac{1}{85} - 0.060 \approx +0.01843 > 0$ is strictly positive. Consequently, $R(q) = M q^2 [-f''(0.15) - 2\kappa q^2] < 0$ for every $q > 0$: under the deterministic Cahn–Hilliard PDE, small thermal perturbations decay exponentially back to the uniform state $\phi_0$ instead of phase-separating.

# %%
N_ch, chi_ch, b_ch = 100.0, 0.030, 1.0
b_lo, _ = blends.blend_binodal(N_ch, N_ch, chi_ch)
s_lo, _ = blends.blend_spinodal(N_ch, N_ch, chi_ch)
phi_meta = 0.15
assert b_lo < phi_meta < s_lo
assert blends.decomposition_mechanism(phi_meta, N_ch, N_ch, chi_ch).startswith("metastable")
f2_meta = blends.second_derivative(phi_meta, N_ch, N_ch, chi_ch)
assert f2_meta > 0.0


def evolve_ch_l2_norm(phi_mean: float, n_steps: int = 340, dt: float = 0.45) -> tuple[np.ndarray, np.ndarray, float]:
    n_g = 48
    L_b = 150.0
    dx_b = L_b / n_g
    kap = (b_ch**2) / (36.0 * phi_mean * (1.0 - phi_mean))
    kv = 2.0 * np.pi * np.fft.fftfreq(n_g, d=dx_b)
    q2 = kv[:, None] ** 2 + kv[None, :] ** 2
    M_m, A_s = 100.0, 0.12
    denom = 1.0 + dt * M_m * q2 * (A_s + 2.0 * kap * q2)

    rng_loc = np.random.default_rng(19)
    pert = rng_loc.standard_normal((n_g, n_g))
    pert -= np.mean(pert)
    p = phi_mean + 1.0e-3 * pert
    p_hat = np.fft.fft2(p)

    times = np.arange(n_steps + 1) * dt
    norms = [float(np.linalg.norm(p - phi_mean) / n_g)]
    for _ in range(n_steps):
        pc = np.clip(p, 1.0e-12, 1.0 - 1.0e-12)
        df_p = (np.log(pc) - np.log1p(-pc)) / N_ch + chi_ch * (1.0 - 2.0 * pc)
        p_hat = (p_hat - dt * M_m * q2 * (np.fft.fft2(df_p) - A_s * p_hat)) / denom
        p = np.real(np.fft.ifft2(p_hat))
        norms.append(float(np.linalg.norm(p - phi_mean) / n_g))
    return times, np.array(norms), float(np.mean(p))


t_hist, norm_spinodal, mean_sp = evolve_ch_l2_norm(0.50)
_, norm_metastable, mean_mt = evolve_ch_l2_norm(phi_meta)
assert abs(mean_sp - 0.50) < 1.0e-14 and abs(mean_mt - phi_meta) < 1.0e-14
assert norm_spinodal[-1] > 10.0 * norm_spinodal[0]
assert norm_metastable[-1] < 0.25 * norm_metastable[0]
print(
    f"Metastable phi_0 = 0.15 (f'' = {f2_meta:+.5f}): RMS perturbation decays from {norm_metastable[0]:.2e} to {norm_metastable[-1]:.2e} | "
    f"Spinodal phi_0 = 0.50: RMS perturbation grows from {norm_spinodal[0]:.2e} to {norm_spinodal[-1]:.2e}"
)

# %% [markdown]
# ## 3. Extend: Quench-depth scaling of fastest-growing spinodal wavenumber $q_m R_g$
#
# **Mathematical Strategy:** At $\phi_0 = 1/2$ for a symmetric blend of length $N$ and radius of gyration $R_g = b\sqrt{N/6}$, substituting $-f''(1/2) = 2\chi - 4/N = (2/N)(\chi N - 2)$ and $\kappa = b^2 / 9 = 2 R_g^2 / (3 N)$ into Eq. (7.9) cancels $N$ and $b$:
#
# $$q_m R_g = R_g \sqrt{\frac{-f''(1/2)}{4\kappa}} = \sqrt{\frac{(2/N)(\chi N - 2)}{8 / (3 N)}} = \sqrt{\frac{3}{4}(\chi N - 2)}.$$
#
# Fitting the quadratic dispersion $R_{\mathrm{num}}(q) = a_1 q^2 - a_2 q^4$ measured from early-time 2D spectral Cahn–Hilliard trajectories across $\chi N \in \{2.3, 2.8, 3.5, 4.4\}$ recovers $q_{m,\mathrm{sim}} = \sqrt{a_1 / (2 a_2)}$ independently at each quench depth.

# %%
Rg_ref = b_ch * math.sqrt(N_ch / 6.0)
chiN_quenches = np.array([2.3, 2.8, 3.5, 4.4])
qm_rg_theory = np.sqrt(0.75 * (chiN_quenches - 2.0))
qm_rg_sim = []

for chi_n_val in chiN_quenches:
    chi_v = float(chi_n_val) / N_ch
    f2_v = blends.second_derivative(0.50, N_ch, N_ch, chi_v)
    kap_v = (b_ch**2) / 9.0
    qm_v = math.sqrt(-f2_v / (4.0 * kap_v))
    L_v = 5.0 * (2.0 * math.pi / qm_v)
    n_g = 48
    dx_v = L_v / n_g
    kv = 2.0 * np.pi * np.fft.fftfreq(n_g, d=dx_v)
    q2 = kv[:, None] ** 2 + kv[None, :] ** 2
    q_abs = np.sqrt(q2)
    dq = 2.0 * math.pi / L_v
    k_int = np.rint(kv / dq).astype(int)
    ring_sq = (k_int[:, None] ** 2 + k_int[None, :] ** 2).ravel()
    uniq_r = np.unique(ring_sq[(ring_sq > 0) & (ring_sq <= 42)])
    q_r = np.sqrt(uniq_r.astype(float)) * dq

    rng_q = np.random.default_rng(31)
    p0_noise = rng_q.standard_normal((n_g, n_g))
    p0_noise -= np.mean(p0_noise)
    p = 0.50 + 1.0e-4 * p0_noise
    p_hat = np.fft.fft2(p)
    dt_q, M_m, A_s = 0.015, 100.0, 0.08
    denom = 1.0 + dt_q * M_m * q2 * (A_s + 2.0 * kap_v * q2)

    for step in range(1, 121):
        pc = np.clip(p, 1.0e-12, 1.0 - 1.0e-12)
        df_p = (np.log(pc) - np.log1p(-pc)) / N_ch + chi_v * (1.0 - 2.0 * pc)
        p_hat = (p_hat - dt_q * M_m * q2 * (np.fft.fft2(df_p) - A_s * p_hat)) / denom
        p = np.real(np.fft.ifft2(p_hat))
        if step == 40:
            t_a = step * dt_q
            p_a = (np.abs(p_hat) ** 2).ravel()
        elif step == 120:
            t_b = step * dt_q
            p_b = (np.abs(p_hat) ** 2).ravel()

    R_meas = np.array(
        [
            math.log(float(np.mean(p_b[ring_sq == rv])) / float(np.mean(p_a[ring_sq == rv]))) / (2.0 * (t_b - t_a))
            for rv in uniq_r
        ]
    )
    a1, a2 = np.linalg.lstsq(np.vstack([q_r**2, -(q_r**4)]).T, R_meas, rcond=None)[0]
    qm_rg_sim.append(float(math.sqrt(a1 / (2.0 * a2)) * Rg_ref))

qm_rg_sim = np.array(qm_rg_sim)
rel_l2_qm = float(np.linalg.norm(qm_rg_sim - qm_rg_theory) / np.linalg.norm(qm_rg_theory))
assert rel_l2_qm < 3.0e-3
print(
    f"Quench-depth scaling q_m R_g across chi N in {chiN_quenches.tolist()}: "
    f"sim = {np.round(qm_rg_sim, 4).tolist()} vs theory = {np.round(qm_rg_theory, 4).tolist()} (rel L2 = {rel_l2_qm:.2e})"
)

fig, axes = figure(1, 2)

axes[0].axhline(w_inf, color="#777777", ls=":", lw=1.0)
axes[0].text(4.8e2, w_inf - 0.19, rf"Helfand–Tagami $w_\infty = {w_inf:.2f}$ nm", fontsize=7.6, color="#555555")
axes[0].semilogx(N_grid, w_N, "-", color=COLORS["cobalt"], lw=1.8, label="Broseta Eq. (7.5)")
axes[0].semilogx(N_grid, w_inf * (1.0 + asymp_lead), "--", color=COLORS["crimson"], lw=1.5, label=r"$w_\infty[1 + \ln 2 / (\chi N)]$")
axes[0].set(
    xlabel=r"chain length $N$",
    ylabel=r"interfacial width $w(N)$ (nm)",
    xlim=(90.0, 2.2e4),
    ylim=(2.75, 4.95),
)
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)", x=0.04, y=0.94)

axes[1].semilogy(t_hist, norm_spinodal, "-", color=COLORS["crimson"], lw=1.8, label=r"spinodal, $\phi_0 = 0.50,\ f'' < 0$")
axes[1].semilogy(t_hist, norm_metastable, "--", color=COLORS["cobalt"], lw=1.8, label=r"metastable, $\phi_0 = 0.15,\ f'' > 0$")
axes[1].set(
    xlabel=r"dimensionless time $t$",
    ylabel=r"RMS fluctuation $\langle(\phi - \phi_0)^2\rangle^{1/2}$",
    xlim=(0.0, float(t_hist[-1])),
)
axes[1].legend(loc="center right", bbox_to_anchor=(0.98, 0.36), fontsize=7.6)
panel_label(axes[1], "(b)", x=0.04, y=0.94)

show_figure(fig, "sol07_broseta_and_metastable")

# %% [markdown]
# **Figure S7.1.** (a) Finite-chain interfacial broadening $w(N)$ for PS/PMMA at $450\ \mathrm{K}$ with $\chi = 0.0367$ and $b = 0.70\ \mathrm{nm}$, comparing exact Broseta Eq. (7.5) against its first-order $w_\infty[1 + \ln 2 / (\chi N)]$ expansion approaching the Helfand–Tagami plateau $w_\infty = 2.98\ \mathrm{nm}$. (b) Semilogarithmic evolution of the 2D spatial RMS composition fluctuation norm under the $48 \times 48$ spectral Cahn–Hilliard PDE at $\chi N = 3.0$, contrasting spontaneous exponential amplification inside the spinodal at $\phi_0 = 0.50$ where $f'' < 0$ against exponential diffusive decay inside the metastable gap at $\phi_0 = 0.15$ where $f'' > 0$.
