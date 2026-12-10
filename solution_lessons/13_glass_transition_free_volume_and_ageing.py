# %% [markdown]
# # 13 · Worked Solutions: Glass Transition, Free Volume, Fragility, and Physical Ageing
#
# **Companion lesson:** [13_glass_transition_free_volume_and_ageing.ipynb](../../notebooks/part4_transitions_design/13_glass_transition_free_volume_and_ageing.ipynb)
#
# ---
#
# ## 1. Verify: Dilatometric two-branch $T_g$ extraction and flash-cooling kinetic shift
#
# **Mathematical Strategy:** Along the equilibrium liquid branch where $T \ge T_g(q)$, specific volume follows $v_{\ell}(T) = v_{\mathrm{ref}} + s_{\ell}(T - T_{\mathrm{ref}})$ independently of cooling rate $q$. Vitrification at rate $q$ arrests the melt at $T_g(q)$ where $v_{\ell}(T_g(q))$ becomes the intersection anchor of the glassy branch $v_g(T; q) = v_{\ell}(T_g(q)) + s_g(T - T_g(q))$, guaranteeing that fast cooling traps higher glassy specific volume below $T_g(q)$ according to $v_g(T; q_2) - v_g(T; q_1) = (s_{\ell} - s_g)[T_g(q_2) - T_g(q_1)] > 0$. Sweeping split index $k \in \{3, \dots, N-3\}$, summing two-branch linear-regression residuals (`linear_fit`), and evaluating `thermal_expansion_tg` at the optimal split recovers both $T_g(q_1)$ and $T_g(q_2)$ together with the three-decade shift $\Delta T_g \approx 3(\ln 10)R T_{g,1}^2 / E_a$.

# %%
import math
from polyphys.constants import R_GAS
from polyphys.glass_transition import tg_cooling_rate, thermal_expansion_tg
from polyphys.solvers import linear_fit

tg_q1, q1, q2, ea_tg = 373.0, 1.0, 1000.0, 800.0e3
tg_q2 = tg_cooling_rate(tg_q1, q2, q1, ea_tg)
dtg_tangent = 3.0 * math.log(10.0) * R_GAS * (tg_q1**2) / ea_tg
assert abs((tg_q2 - tg_q1) - dtg_tangent) < 0.35

v_anchor = 0.9663  # cm^3/g on the liquid line at 373.0 K
s_glass, s_liquid = 2.0e-4 * v_anchor, 5.5e-4 * v_anchor
temps_dil = np.linspace(313.0, 438.0, 26)
rng_sol13 = np.random.default_rng(1301)


def generate_dilatometry(tg_true: float, noise_sd: float = 1.2e-4) -> np.ndarray:
    v_at_tg = v_anchor + s_liquid * (tg_true - tg_q1)
    clean = np.where(
        temps_dil < tg_true,
        v_at_tg + s_glass * (temps_dil - tg_true),
        v_at_tg + s_liquid * (temps_dil - tg_true),
    )
    return clean + rng_sol13.normal(0.0, noise_sd, temps_dil.size)


def fit_best_split_tg(t_arr: np.ndarray, v_arr: np.ndarray) -> tuple[float, int, tuple[float, float], tuple[float, float]]:
    best = None
    t_list, v_list = t_arr.tolist(), v_arr.tolist()
    for k in range(4, len(t_list) - 3):
        s1, i1, _ = linear_fit(t_list[:k], v_list[:k])
        s2, i2, _ = linear_fit(t_list[k:], v_list[k:])
        sse = sum((v_list[j] - (s1 * t_list[j] + i1)) ** 2 for j in range(k)) + sum(
            (v_list[j] - (s2 * t_list[j] + i2)) ** 2 for j in range(k, len(t_list))
        )
        tg_k = thermal_expansion_tg(v_list, t_list, k)
        if best is None or sse < best[0]:
            best = (sse, k, tg_k, (s1, i1), (s2, i2))
    assert best is not None
    return best[2], best[1], best[3], best[4]


v_slow = generate_dilatometry(tg_q1)
v_fast = generate_dilatometry(tg_q2)
tg_fit_slow, k_slow, line_g_slow, line_l_slow = fit_best_split_tg(temps_dil, v_slow)
tg_fit_fast, k_fast, line_g_fast, line_l_fast = fit_best_split_tg(temps_dil, v_fast)

assert abs(tg_fit_slow - tg_q1) < 1.0
assert abs(tg_fit_fast - tg_q2) < 1.0
assert abs((tg_fit_fast - tg_fit_slow) - (tg_q2 - tg_q1)) < 1.2

print(
    f"Slow cooling (1 K/min): true Tg = {tg_q1:.2f} K, dilatometric fit = {tg_fit_slow:.2f} K\n"
    f"Flash cooling (1000 K/min): true Tg = {tg_q2:.2f} K, dilatometric fit = {tg_fit_fast:.2f} K\n"
    f"3-decade shift: exact = {tg_q2 - tg_q1:.2f} K, tangent approx = {dtg_tangent:.2f} K, fitted = {tg_fit_fast - tg_fit_slow:.2f} K"
)

# %% [markdown]
# ## 2. Diagnose: Residual monomer plasticization of PMMA — harmonic Fox vs naive linear rule
#
# **Mathematical Strategy:** Because the Fox equation $T_g^{-1} = (1 - w_2)T_{g,1}^{-1} + w_2 T_{g,2}^{-1}$ computes a *harmonic* mean of absolute temperatures, a low-$T_g$ small-molecule diluent with $T_{g,\mathrm{MMA}} = 167.0\ \mathrm{K} \ll T_{g,\mathrm{PMMA}} = 378.0\ \mathrm{K}$ carries weight proportional to $1/T_{g,\mathrm{MMA}}$ — more than twice the per-gram weight of the host polymer. By strict convexity of $x \mapsto 1/x$ on $(0, \infty)$ via Jensen's inequality, the harmonic mean always satisfies $T_g^{\mathrm{Fox}}(w_2) < (1 - w_2)T_{g,1} + w_2 T_{g,2}$ for $0 < w_2 < 1$. Consequently, a naive arithmetic average underpredicts plasticization by more than a factor of two and falsely passes a batch that fails the $363.0\ \mathrm{K}$ specification.

# %%
from polyphys.glass_transition import fox_equation, plasticizer_fraction_for_tg

tg_pmma, tg_mma, tg_spec = 378.0, 167.0, 363.0
w_res = 0.04

tg_naive_linear = (1.0 - w_res) * tg_pmma + w_res * tg_mma
tg_actual_fox = fox_equation([1.0 - w_res, w_res], [tg_pmma, tg_mma])
w_max_allowed = plasticizer_fraction_for_tg(tg_spec, tg_pmma, tg_mma)

assert tg_naive_linear > tg_spec  # naive linear average falsely predicts compliance
assert tg_actual_fox < tg_spec  # Fox harmonic equation reveals failure below 363 K
assert np.isclose(fox_equation([1.0 - w_max_allowed, w_max_allowed], [tg_pmma, tg_mma]), tg_spec, rtol=1e-14)
assert w_max_allowed < 0.035

print(
    f"At 4.0 wt% residual MMA: naive linear Tg = {tg_naive_linear:.2f} K (falsely >= {tg_spec:.1f} K), "
    f"actual Fox Tg = {tg_actual_fox:.2f} K (fails spec by {tg_spec - tg_actual_fox:.2f} K)\n"
    f"Maximum allowable residual MMA fraction for Tg >= {tg_spec:.1f} K: w_max = {w_max_allowed*100:.2f} wt%"
)

# %% [markdown]
# ## 3. Extend: Stretched-exponential KWW physical ageing vs single-mode Debye relaxation
#
# **Mathematical Strategy:** For $\phi_{\mathrm{KWW}}(t) = \exp[-(t/\tau_{\mathrm{eff}})^{\beta}]$ with $\beta = 0.35 < 1$ and $\phi_{\mathrm{Debye}}(t) = \exp(-t/\langle\tau\rangle)$ sharing identical mean time $\langle\tau\rangle = (\tau_{\mathrm{eff}}/\beta)\Gamma(1/\beta)$, expanding at short times $t \ll \tau_{\mathrm{eff}}$ shows $1 - \phi_{\mathrm{KWW}}(t) \sim (t/\tau_{\mathrm{eff}})^{0.35} \gg t/\langle\tau\rangle \sim 1 - \phi_{\mathrm{Debye}}(t)$ because the broad glassy spectrum contains fast local relaxation pockets. Conversely, at very long times $t \gg \langle\tau\rangle$, $(t/\tau_{\mathrm{eff}})^{0.35} \ll t/\langle\tau\rangle$, so KWW retains a persistent stretched tail long after the single exponential has decayed to machine zero.

# %%
tg_ps, dt_quench = 373.0, 15.0
delta_alpha = 3.5e-4
delta0 = delta_alpha * dt_quench
tau_eff, beta = 3.0e6, 0.35
tau_mean = (tau_eff / beta) * math.gamma(1.0 / beta)

t_day = 86400.0
t_3yr = 3.0 * 365.25 * 86400.0
phi_kww_day = math.exp(-((t_day / tau_eff) ** beta))
phi_deb_day = math.exp(-t_day / tau_mean)
phi_kww_3yr = math.exp(-((t_3yr / tau_eff) ** beta))
phi_deb_3yr = math.exp(-t_3yr / tau_mean)

# At 1 day, KWW has relaxed far more excess volume than Debye; at 3 years, KWW retains far more unrelaxed volume
assert (1.0 - phi_kww_day) > 15.0 * (1.0 - phi_deb_day)
assert phi_kww_3yr > 15.0 * phi_deb_3yr

print(
    f"Initial excess volume fraction delta_0 = {delta0*100:.3f}%, KWW mean time <tau> = {tau_mean/86400:.1f} days\n"
    f"At 1 day:   relaxed fraction (1 - phi) = {(1-phi_kww_day)*100:.1f}% (KWW) vs {(1-phi_deb_day)*100:.2f}% (Debye)\n"
    f"At 3 years: remaining fraction phi     = {phi_kww_3yr*100:.2f}% (KWW) vs {phi_deb_3yr*100:.4f}% (Debye)"
)

fig, axes = figure(1, 2)

t_g_branch = np.linspace(310.0, 390.0, 80)
t_l_branch = np.linspace(360.0, 440.0, 80)
axes[0].plot(temps_dil, v_slow, "o", color=COLORS["cobalt"], mfc="white", mew=1.2, ms=4.2, label="1 K/min data")
axes[0].plot(temps_dil, v_fast, "s", color=COLORS["crimson"], mfc="white", mew=1.2, ms=4.2, label="1000 K/min data")
axes[0].plot(t_g_branch, line_g_slow[0] * t_g_branch + line_g_slow[1], "-", color=COLORS["cobalt"], lw=1.5)
axes[0].plot(t_g_branch, line_g_fast[0] * t_g_branch + line_g_fast[1], "--", color=COLORS["crimson"], lw=1.5)
axes[0].plot(t_l_branch, line_l_slow[0] * t_l_branch + line_l_slow[1], "-", color="#333333", lw=1.4, label="liquid branch")
axes[0].axvline(tg_fit_slow, color=COLORS["cobalt"], ls=":", lw=1.0)
axes[0].axvline(tg_fit_fast, color=COLORS["crimson"], ls=":", lw=1.0)
axes[0].set(
    xlabel=r"temperature $T$ (K)",
    ylabel=r"specific volume $v$ (cm$^3$ g$^{-1}$)",
    xlim=(310.0, 440.0),
    ylim=(0.952, 1.005),
)
axes[0].legend(loc="upper left", fontsize=6.9)
panel_label(axes[0], "(a)", x=0.86, y=0.18)

t_age = np.geomspace(10.0, 3.0e8, 240)
phi_kww_curve = np.exp(-((t_age / tau_eff) ** beta))
phi_deb_curve = np.exp(-t_age / tau_mean)
axes[1].semilogx(t_age, delta0 * phi_kww_curve * 100.0, "-", color=COLORS["cobalt"], lw=1.8, label=r"KWW ($\beta = 0.35$)")
axes[1].semilogx(t_age, delta0 * phi_deb_curve * 100.0, "--", color=COLORS["crimson"], lw=1.6, label=r"Debye (same $\langle\tau\rangle$)")
axes[1].axvline(tau_mean, color="#666666", ls=":", lw=1.0, label=r"$\langle\tau\rangle = 175$ d")
axes[1].set(
    xlabel=r"ageing time $t$ at $T_g - 15\ \mathrm{K}$ (s)",
    ylabel=r"excess volume $\delta(t)$ (%)",
    xlim=(10.0, 3.0e8),
    ylim=(-0.02, 0.56),
)
axes[1].legend(loc="lower left", fontsize=6.9)
panel_label(axes[1], "(b)", x=0.88, y=0.94)

show_figure(fig, "sol13_dilatometry_and_ageing")

# %% [markdown]
# **Figure S13.1.** (a) Dilatometric specific-volume intersection $v(T)$ of polystyrene cooled at $1\ \mathrm{K/min}$ giving $T_g = 373.0\ \mathrm{K}$ versus flash-cooled at $1000\ \mathrm{K/min}$ giving $T_g = 383.3\ \mathrm{K}$, showing higher trapped glassy specific volume after rapid cooling. (b) Physical ageing excess-volume decay $\delta(t)$ at $T_a = 358\ \mathrm{K}$ across seven decades of time, contrasting KWW stretched-exponential recovery with $\beta = 0.35$ against a single Debye exponential of identical mean time $\langle\tau\rangle = 1.51 \times 10^7\ \mathrm{s}$, or $175\ \mathrm{days}$.
