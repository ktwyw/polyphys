# %% [markdown]
# # 12 · Worked Solutions: Linear Viscoelasticity, Passive Prony Inversion, and TTS
#
# **Companion lesson:** [12_linear_viscoelasticity_prony_and_tts.ipynb](../../notebooks/part3_networks_dynamics/12_linear_viscoelasticity_prony_and_tts.ipynb)
#
# ---
#
# ## 1. Verify: Zener loss-tangent shift and Kramers–Kronig log-loss area convergence
#
# **Mathematical Strategy:** For a Zener standard linear solid $G(t) = G_e + G_1\exp(-t/\tau)$, the loss modulus $G''(\omega) = G_1 x / (1 + x^2)$ with $x = \omega\tau$ depends only on the Maxwell arm and therefore reaches its maximum at $x = 1$, giving $\omega_{G''} = 1/\tau$. Dividing by $G'(\omega) = [G_e + (G_e + G_1)x^2]/(1 + x^2)$ yields $\tan\delta(x) = G_1 x / [G_e + (G_e + G_1)x^2]$; setting $d\tan\delta / dx = 0$ gives $G_e - (G_e + G_1)x^2 = 0$, so $\omega_{\mathrm{peak}} = \tau^{-1}\sqrt{G_e/(G_e + G_1)} = (\tau\ \tau_{\mathrm{ret}})^{-1/2} < 1/\tau$. For the Kramers–Kronig log-loss sum rule $(2/\pi)\int_{-L}^{L} G''(e^u)\ du$, truncating at $L = 26$ leaves algebraic tail error $O(e^{-L}) \sim 10^{-11}$, allowing composite Simpson quadrature across $n \in \{80, 160, 320\}$ on $[-26, 26]$ to exhibit fourth-order $O(h^4)$ convergence toward $\sum_{i=1}^M G_i$.

# %%
import math
from polyphys.solvers import integrate, minimize_scalar
from polyphys.viscoelasticity import GeneralizedMaxwell, StandardLinearSolid

zener = StandardLinearSolid(G_e=2.5e4, G_1=1.75e5, tau=0.40)
w_gpp_exact = 1.0 / zener.tau
w_tan_exact = 1.0 / math.sqrt(zener.tau * zener.retardation_time)
w_gpp_opt = minimize_scalar(lambda w: -zener.loss_modulus(w), 0.1, 10.0, tol=1e-12)
w_tan_opt = minimize_scalar(lambda w: -zener.tan_delta(w), 0.1, 10.0, tol=1e-12)

assert np.isclose(w_gpp_opt, w_gpp_exact, rtol=1e-7)
assert np.isclose(w_tan_opt, w_tan_exact, rtol=1e-7)
assert np.isclose(zener.loss_peak_frequency(), w_tan_exact, rtol=1e-15)
assert w_tan_exact < w_gpp_exact

gm5 = GeneralizedMaxwell([9.0e4, 7.0e4, 5.0e4, 3.0e4, 1.5e4], [3e-3, 3e-2, 0.3, 3.0, 30.0])
g_sum_exact = gm5.instantaneous_modulus
L_cut = 26.0
# Subtract exact small finite-window tail (4/pi) * sum_i G_i * arctan(exp(-L)*max(tau_i, 1/tau_i)) or test pure Simpson convergence to exact finite integral
exact_window_area = sum(
    g_i * (2.0 / math.pi) * (math.atan(math.exp(L_cut) * tau_i) - math.atan(math.exp(-L_cut) * tau_i))
    for g_i, tau_i in zip(gm5.moduli, gm5.times)
)
errs_kk = []
for n_sub in (60, 120, 240):
    val = (2.0 / math.pi) * integrate(lambda u: gm5.loss_modulus(math.exp(u)), -L_cut, L_cut, n=n_sub)
    errs_kk.append(abs(val - exact_window_area) / exact_window_area)

order_kk_1 = math.log(errs_kk[0] / errs_kk[1]) / math.log(2.0)
order_kk_2 = math.log(errs_kk[1] / errs_kk[2]) / math.log(2.0)
full_rel_err = abs((2.0 / math.pi) * integrate(lambda u: gm5.loss_modulus(math.exp(u)), -L_cut, L_cut, n=1600) - g_sum_exact) / g_sum_exact
assert order_kk_2 > 3.8 and full_rel_err < 1e-9

print(
    f"Zener G'' peak = {w_gpp_opt:.4f} rad/s (1/tau = {w_gpp_exact:.4f}), "
    f"tan(delta) peak = {w_tan_opt:.4f} rad/s (1/sqrt(tau*tau_ret) = {w_tan_exact:.4f})\n"
    f"Kramers-Kronig Simpson convergence orders (n=60->120->240): ({order_kk_1:.2f}, {order_kk_2:.2f}), "
    f"full-line sum-rule rel err (n=1600) = {full_rel_err:.2e}"
)

# %% [markdown]
# ## 2. Diagnose: Global-grid Boltzmann fast-mode aliasing and omitting $b_T$ in TTS
#
# **Mathematical Strategy:**
# 1. **Global-grid aliasing in Boltzmann quadrature:** On $[0, t]$ with $t = 20\ \mathrm{s}$ and $n = 200$ uniform Simpson subintervals, the grid spacing is $\Delta t' = 0.10\ \mathrm{s}$. Every Prony mode with $\tau_i \ll \Delta t'$ — such as $\tau_1 = 10^{-4}\ \mathrm{s}, \tau_2 = 10^{-3}\ \mathrm{s}$, and $\tau_3 = 10^{-2}\ \mathrm{s}$ — decays from $1$ to $< 4.5 \times 10^{-5}$ inside the single final subinterval $[t - \Delta t', t]$. Simpson's endpoint weight $(h/3) G(0)\dot{\gamma}(t) = (\Delta t'/3) G_i \dot{\gamma}_0$ replaces the true integral $G_i \tau_i \dot{\gamma}_0$, overpredicting each fast mode's viscosity contribution $G_i\tau_i$ by a factor $(\Delta t'/3)/\tau_i$, which exceeds $300\times$ for $\tau_1 = 10^{-4}\ \mathrm{s}$. `GeneralizedMaxwell.stress_history` avoids this completely by integrating mode $i$ over $[\max(0, t - 36\tau_i), t]$ with step size $\le \tau_i / 40$.
# 2. **Omitting $b_T = \rho_{\mathrm{ref}} T_{\mathrm{ref}}/(\rho T)$ in TTS:** Between $130\ ^{\circ}\mathrm{C}$ and $190\ ^{\circ}\mathrm{C}$, $\rho(T) T$ rises by $\approx 10.6\%$, so $b_T$ varies from $1.057$ down to $0.950$. Shifting raw unreduced moduli $\log_{10} G'$ and $\log_{10} G''$ forces horizontal overlap optimization to absorb vertical entropic-modulus differences into biased shift factors $\log_{10} a_T$ and distorts the inferred plateau modulus and WLF constants.

# %%
from polyphys.constants import N_A, kT
from polyphys.dynamics import EntangledMelt
from polyphys.glass_transition import fit_wlf, wlf_log_shift, wlf_reference_shift
from polyphys.polymers import POLYMERS
from polyphys.viscoelasticity import vertical_shift

gm_wide = GeneralizedMaxwell(
    [1.2e5, 8.5e4, 6.0e4, 4.5e4, 3.2e4, 1.8e4],
    [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0],
)
t_diag, gdot = 20.0, 0.02
sigma_exact_diag = gdot * sum(g * tau * (1.0 - math.exp(-t_diag / tau)) for g, tau in zip(gm_wide.moduli, gm_wide.times))
sigma_global_naive = integrate(lambda tp: gm_wide.relaxation_modulus(t_diag - tp) * gdot, 0.0, t_diag, n=200)
sigma_windowed = gm_wide.stress_history([t_diag], lambda _tp: gdot)[0]

err_naive = abs(sigma_global_naive - sigma_exact_diag) / sigma_exact_diag
err_windowed = abs(sigma_windowed - sigma_exact_diag) / sigma_exact_diag
assert err_naive > 0.03 and err_windowed < 1e-8

# Compare TTS WLF recovery with vs without b_T reduction on noiseless 7-isotherm PS sweeps
ps = POLYMERS["PS"]
T_ref = 433.15
temps_iso = [403.15, 413.15, 423.15, 433.15, 443.15, 453.15, 463.15]
omega_sweep = np.geomspace(0.1, 100.0, 61)
rho_fn = lambda T: ps.density * (1.0 - 6.0e-4 * (T - 413.15))
c1_true, c2_true = wlf_reference_shift(13.7, 50.0, ps.Tg, T_ref)
c1_140, c2_140 = wlf_reference_shift(13.7, 50.0, ps.Tg, 413.15)
zeta_ref = 1.0e-6 * (10.0 ** wlf_log_shift(T_ref, 413.15, c1_140, c2_140))
m_ps = EntangledMelt(ps, 2.0e5, T_ref, zeta_ref)
nu_kt = rho_fn(T_ref) * 1e3 * N_A / (2.0e5 * 1e-3) * kT(T_ref)
mg, mtau = [], []
for p_odd in range(1, 101, 2):
    if m_ps.tau_rep / (p_odd**2) < m_ps.tau_e:
        break
    mg.append(m_ps.plateau_modulus * 8.0 / (math.pi**2 * p_odd**2))
    mtau.append(m_ps.tau_rep / (p_odd**2))
for p_r in range(max(1, round(m_ps.Z)), int(m_ps.N) + 1):
    mg.append(nu_kt)
    mtau.append(m_ps.tau_R / (2.0 * p_r**2))
gm_ps = GeneralizedMaxwell(mg, mtau)


def infer_shifts(apply_bt: bool) -> tuple[float, float, float]:
    curves = {}
    for T in temps_iso:
        at = 10.0 ** wlf_log_shift(T, T_ref, c1_true, c2_true)
        bt_true = vertical_shift(T, T_ref, rho_fn(T), rho_fn(T_ref))
        gp_raw = np.array([gm_ps.storage_modulus(w * at) for w in omega_sweep]) / bt_true
        gpp_raw = np.array([gm_ps.loss_modulus(w * at) for w in omega_sweep]) / bt_true
        bt_use = bt_true if apply_bt else 1.0
        curves[T] = (np.log10(omega_sweep), np.log10(bt_use * gp_raw), np.log10(bt_use * gpp_raw))

    la = {T_ref: 0.0}
    for T in sorted(temps_iso, key=lambda tv: abs(tv - T_ref))[1:]:
        nb = min(la, key=lambda td: abs(td - T))

        def mis(s, tc=T, tnb=nb):
            xm, gpm, gppm = curves[tc]
            xf, gpf, gppf = curves[tnb]
            xs, xfs = xm + s, xf + la[tnb]
            mk = (xs >= xfs.min()) & (xs <= xfs.max())
            if int(np.sum(mk)) < 3:
                return 1e3
            return float(np.mean((gpm[mk] - np.interp(xs[mk], xfs, gpf)) ** 2 + (gppm[mk] - np.interp(xs[mk], xfs, gppf)) ** 2))

        grid = np.arange(-5.5, 5.5, 0.02)
        s0 = float(grid[int(np.argmin([mis(s) for s in grid]))])
        la[T] = minimize_scalar(mis, s0 - 0.05, s0 + 0.05)

    c1_e, c2_e = fit_wlf(temps_iso, [la[T] for T in temps_iso], T_ref)
    max_shift_err = max(abs(la[T] - wlf_log_shift(T, T_ref, c1_true, c2_true)) for T in temps_iso)
    return c1_e, c2_e, max_shift_err


c1_with, c2_with, err_with = infer_shifts(apply_bt=True)
c1_no_bt, c2_no_bt, err_no_bt = infer_shifts(apply_bt=False)
assert err_with < 1e-3 and err_no_bt > 15.0 * err_with

print(
    f"Boltzmann startup at t = 20 s: naive global Simpson (n=200) rel err = {err_naive:.3%}, "
    f"mode-windowed rel err = {err_windowed:.2e}\n"
    f"TTS max |Delta log10 a_T|: with b_T = {err_with:.4f} (C1={c1_with:.2f}, C2={c2_with:.1f} K) vs "
    f"without b_T = {err_no_bt:.4f} (C1={c1_no_bt:.2f}, C2={c2_no_bt:.1f} K)"
)

# %% [markdown]
# ## 3. Extend: Smooth strain-recovery sign reversal (fading memory) and WLF reference invariance
#
# **Mathematical Strategy:**
# 1. **Smooth strain-and-recovery pulse:** Under the $C^{\infty}$ bi-exponential strain pulse $\gamma(t) = A(e^{-t/t_b} - e^{-t/t_a})$ with $t_b > t_a > 0$, strain satisfies $\gamma(0) = 0$, $\gamma(t) > 0$ for all $t > 0$, and $\gamma(t) \to 0$ as $t \to \infty$, with strain rate $\dot{\gamma}(t') = A(t_a^{-1} e^{-t'/t_a} - t_b^{-1} e^{-t'/t_b})$. Integrating against each Prony kernel $G_i e^{-(t - t')/\tau_i}$ yields the exact elementary formula
#
# $$\sigma(t) = A \sum_{i=1}^{M} G_i \left[\frac{e^{-t/t_a} - e^{-t/\tau_i}}{t_a(\tau_i^{-1} - t_a^{-1})} - \frac{e^{-t/t_b} - e^{-t/\tau_i}}{t_b(\tau_i^{-1} - t_b^{-1})}\right].$$
#
# Although $\gamma(t)$ is strictly positive for every $t > 0$, negative unloading rate $\dot{\gamma}(t) < 0$ for $t > t_{\mathrm{peak}}$ excites fast modes negatively after their positive loading stress has already relaxed, driving $\sigma(t) < 0$ while $\gamma(t) > 0$.
# 2. **WLF reference-temperature invariance:** Shifting reference temperature from $T_1$ to $T_2$ requires $a_T(T; T_2) = a_T(T; T_1) / a_T(T_2; T_1)$ identically for all $T > T_0$. Algebraic rearrangement yields $C_2^{(2)} = C_2^{(1)} + (T_2 - T_1)$ — leaving the Vogel divergence temperature $T_0 = T_1 - C_2^{(1)} = T_2 - C_2^{(2)}$ strictly invariant — and $C_1^{(2)} = C_1^{(1)} C_2^{(1)} / C_2^{(2)}$, leaving the product $C_1 C_2$ strictly invariant.

# %%
melt_3 = GeneralizedMaxwell([1.1e5, 6.5e4, 3.0e4], [0.12, 1.2, 12.0])
amp_pulse, t_a, t_b = 0.30, 0.20, 0.55


def biexp_strain_rate(tp: float) -> float:
    return amp_pulse * (math.exp(-tp / t_a) / t_a - math.exp(-tp / t_b) / t_b)


def exact_exp_conv(t: float, tau: float, t_s: float) -> float:
    if abs(tau - t_s) < 1e-12:
        return t * math.exp(-t / tau)
    return (math.exp(-t / t_s) - math.exp(-t / tau)) / (1.0 / tau - 1.0 / t_s)


def exact_pulse_stress(t: float) -> float:
    return sum(
        g * amp_pulse * (exact_exp_conv(t, tau, t_a) / t_a - exact_exp_conv(t, tau, t_b) / t_b)
        for g, tau in zip(melt_3.moduli, melt_3.times)
    )


t_plot = np.linspace(0.0, 6.0, 240)
sigma_load_only = np.array([
    sum(g * amp_pulse * (exact_exp_conv(float(t), tau, t_a) / t_a) for g, tau in zip(melt_3.moduli, melt_3.times))
    for t in t_plot
])
sigma_rev_exact = np.array([exact_pulse_stress(float(t)) for t in t_plot])

t_check = np.array([0.15, 0.35, 0.70, 1.15, 1.80, 3.00, 5.00])
sigma_rev_boltz = np.array(melt_3.stress_history(t_check.tolist(), biexp_strain_rate))
sigma_rev_ref = np.array([exact_pulse_stress(float(t)) for t in t_check])
rel_err_pulses = float(np.linalg.norm(sigma_rev_boltz - sigma_rev_ref) / np.linalg.norm(sigma_rev_ref))
assert rel_err_pulses < 1e-5
assert np.min(sigma_rev_exact) < -1.5e3  # negative stress rebound while strain remains positive

# Exact WLF reference-temperature invariance across T_ref in {373.0 K, 413.15 K, 433.15 K}
T_eval_wlf = np.linspace(375.0, 475.0, 101)
c1_tg, c2_tg = 13.7, 50.0
T_refs_test = [373.0, 413.15, 433.15]
shifted_curves = {}
for tr in T_refs_test:
    c1_r, c2_r = wlf_reference_shift(c1_tg, c2_tg, 373.0, tr)
    assert np.isclose(tr - c2_r, 373.0 - c2_tg, atol=1e-12)
    assert np.isclose(c1_r * c2_r, c1_tg * c2_tg, rtol=1e-14)
    log_a_r = np.array([wlf_log_shift(float(T), tr, c1_r, c2_r) for T in T_eval_wlf])
    # Convert back to T_g = 373.0 K baseline by adding log10 a_T(T_ref; T_g)
    offset_to_tg = wlf_log_shift(tr, 373.0, c1_tg, c2_tg)
    assert np.allclose(log_a_r + offset_to_tg, [wlf_log_shift(float(T), 373.0, c1_tg, c2_tg) for T in T_eval_wlf], atol=1e-13)
    shifted_curves[tr] = (c1_r, c2_r, log_a_r, offset_to_tg)

print(
    f"Smooth strain-recovery pulse: Boltzmann quadrature vs exact analytical rel L2 = {rel_err_pulses:.3e}, "
    f"peak reverse stress is {np.min(sigma_rev_exact)/1e3:.2f} kPa\n"
    f"WLF invariants verified across T_ref = {T_refs_test} K: T_0 = {373.0 - c2_tg:.1f} K, C1*C2 = {c1_tg*c2_tg:.1f} K"
)

fig, axes = figure(1, 2)
axes[0].axhline(0.0, color="#666666", ls=":", lw=0.9)
axes[0].plot(t_plot, sigma_load_only / 1e3, "--", color=COLORS["cerulean"], lw=1.5, label="loading term only")
axes[0].plot(t_plot, sigma_rev_exact / 1e3, "-", color=COLORS["cobalt"], lw=1.7, label="exact recovery stress")
axes[0].plot(
    t_check,
    sigma_rev_boltz / 1e3,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.3,
    ms=5.0,
    label="Boltzmann quadrature",
)
axes[0].set(
    xlabel=r"time $t$ (s)",
    ylabel=r"shear stress $\sigma(t)$ (kPa)",
    xlim=(0.0, 6.0),
    ylim=(-4.5, 32.0),
)
axes[0].legend(loc="upper right", fontsize=6.9)
panel_label(axes[0], "(a)", x=0.86, y=0.22)

cols_wlf = [COLORS["cobalt"], COLORS["cerulean"], COLORS["crimson"]]
styles_wlf = ["-", "--", "-."]
for (tr, (c1_r, _c2_r, log_a_r, _off)), col, ls in zip(shifted_curves.items(), cols_wlf, styles_wlf):
    axes[1].plot(
        T_eval_wlf - 273.15,
        log_a_r,
        ls,
        color=col,
        lw=1.7,
        label=rf"$T_{{\mathrm{{ref}}}}={tr-273.15:.0f}\ ^\circ$C ($C_1={c1_r:.1f}$)",
    )
axes[1].plot(
    T_eval_wlf[::10] - 273.15,
    (shifted_curves[433.15][2] + shifted_curves[433.15][3])[::10],
    "o",
    color=COLORS["plum"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label=r"$160\ ^\circ$C mapped to $T_g$",
)
axes[1].axhline(0.0, color="#666666", ls=":", lw=0.9)
axes[1].set(
    xlabel=r"temperature $T$ ($^\circ$C)",
    ylabel=r"shift factor $\log_{10} a_T$",
    xlim=(100.0, 202.0),
    ylim=(-9.2, 4.2),
)
axes[1].legend(loc="upper right", fontsize=6.6)
panel_label(axes[1], "(b)", x=0.04, y=0.22)

show_figure(fig, "sol12_boltzmann_and_wlf_ref")

# %% [markdown]
# **Figure S12.1.** (a) Fading-memory stress sign reversal under the strictly non-negative strain-recovery pulse $\gamma(t) = 0.30[\exp(-t/0.55) - \exp(-t/0.20)]$: unloading drives $\sigma(t)$ negative to $-1.68\ \mathrm{kPa}$ even while $\gamma(t) > 0$, with mode-windowed Boltzmann quadrature matching the exact closed-form convolution to $< 10^{-6}$ relative $L_2$ error. (b) WLF shift-factor curves referenced to $T_g = 100\ ^{\circ}\mathrm{C}$, $140\ ^{\circ}\mathrm{C}$, and $160\ ^{\circ}\mathrm{C}$, demonstrating exact collapse onto the $T_g$ master shift curve under the invariants $T_0 = T_{\mathrm{ref}} - C_2$ and $C_1 C_2 = \mathrm{const}$.
