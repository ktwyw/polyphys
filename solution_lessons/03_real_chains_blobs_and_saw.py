# %% [markdown]
# # 03 · Worked Solutions: Excluded Volume, Thermal Blobs, and Self-Avoiding Walks
#
# **Companion lesson:** [03_real_chains_blobs_and_saw.ipynb](../../notebooks/part1_chains_elasticity/03_real_chains_blobs_and_saw.ipynb)
#
# Each worked solution states the mathematical strategy, executes self-verifying numerical quadrature, bisection, and lattice Monte Carlo experiments, and visualizes SAW attrition alongside universal two-parameter $\alpha(z)$ data collapse.
#
# ## 1. Verify: Lennard-Jones Mayer $f$-function quadrature and Boyle/theta point
#
# **Mathematical Strategy:** Partition the radial Mayer integral Eq. (3.1) for $U_{\mathrm{LJ}}(r) = 4\varepsilon [(\sigma / r)^{12} - (\sigma / r)^6]$ into three subintervals: $[10^{-4}\sigma, 0.8\sigma]$ where $U / k_B T \gg 1$ and $1 - e^{-U / k_B T} \simeq 1$, $[0.8\sigma, 3.0\sigma]$ resolving the steeply curved attractive minimum at $r_{\min} = 2^{1/6}\sigma$, and $[3.0\sigma, 25.0\sigma]$ capturing the $-r^{-6}$ dispersion tail. Bracket the zero crossing $v(\Theta_{\mathrm{LJ}}^{\ast}) = 0$ on $T^{\ast} \in [2.0, 5.0]$ via bisection to recover the classical Lennard-Jones Boyle temperature $\Theta_{\mathrm{LJ}}^{\ast} \approx 3.4179$.

# %%
import math
from polyphys._solvers import bisect


def v_lj_reduced(t_star: float, sigma: float = 1.0) -> float:
    """Excluded volume v(T*) / v_hc for a 12-6 Lennard-Jones monomer via three-zone trapezoid quadrature."""
    v_hc = (4.0 / 3.0) * math.pi * (sigma**3)
    zones = [
        np.linspace(1.0e-4 * sigma, 0.80 * sigma, 300),
        np.linspace(0.80 * sigma, 3.00 * sigma, 1800),
        np.linspace(3.00 * sigma, 25.0 * sigma, 1800),
    ]
    total = 0.0
    for r_arr in zones:
        sr6 = (sigma / r_arr) ** 6
        u_over_kt = 4.0 * (sr6**2 - sr6) / t_star
        # Guard strong core repulsion against exp underflow/overflow
        one_minus_exp = np.where(u_over_kt > 60.0, 1.0, -np.expm1(-np.minimum(u_over_kt, 60.0)))
        integrand = 4.0 * math.pi * (r_arr**2) * one_minus_exp
        total += float(np.trapezoid(integrand, r_arr))
    return total / v_hc


theta_lj_star = bisect(v_lj_reduced, 2.0, 5.0)
t_near = np.linspace(0.92 * theta_lj_star, 1.08 * theta_lj_star, 9)
v_near = np.asarray([v_lj_reduced(float(tv)) for tv in t_near])
x_tau = (t_near - theta_lj_star) / t_near
_, _, r_corr = (
    *np.polyfit(x_tau, v_near, 1),
    float(np.corrcoef(x_tau, v_near)[0, 1]),
)

assert abs(theta_lj_star - 3.4179) < 2.0e-3
assert abs(v_lj_reduced(theta_lj_star)) < 1.0e-10
assert v_lj_reduced(1.5) < 0.0 < v_lj_reduced(6.0)
assert r_corr > 0.9998

print(
    f"Lennard-Jones reduced Theta (Boyle) temperature T*_Theta = {theta_lj_star:.4f} (literature 3.4179)\n"
    f"v/v_hc(T*=1.5) = {v_lj_reduced(1.5):.3f} (poor), v/v_hc(Theta) = {v_lj_reduced(theta_lj_star):.2e}, "
    f"v/v_hc(T*=6.0) = {v_lj_reduced(6.0):.3f} (good) | near-Theta linearity r = {r_corr:.6f}"
)

# %% [markdown]
# ## 2. Diagnose: Exponential SAW attrition versus Rosenbluth effective sample size
#
# **Mathematical Strategy:** On the simple cubic lattice, the total number of $N$-step walks is $6^N$ while the number of self-avoiding walks scales asymptotically as $C_N \simeq A \mu^N N^{\gamma - 1}$ with connective constant $\mu \approx 4.68404$ and $\gamma \approx 1.1575$. Thus naive rejection sampling succeeds with probability $f_{\mathrm{SAW}}(N) = C_N / 6^N \propto (\mu / 6)^N \approx (0.7807)^N$. To test whether a vectorized walk `(N+1, 3)` is self-avoiding in $O(N)$ integer operations without Python sets, we encode lattice coordinates `(x, y, z)` into unique linear integer keys and check whether adjacent sorted keys collide. We then contrast naive attrition against Rosenbluth importance sampling (`self_avoiding_walk`) via $M_{\mathrm{eff}} / M$ across $N \in \{16, 32, 64, 96, 128\}$.

# %%
from polyphys import simulation

rng_att = np.random.default_rng(303)
moves_c = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
mu_cubic = 4.68404

n_att_list = np.array([4, 8, 12, 16, 20, 24])
n_trials_att = 15000
frac_saw_emp = []

for n_st in n_att_list:
    ns_i = int(n_st)
    st_mat = moves_c[rng_att.integers(0, 6, size=(n_trials_att, ns_i))]
    pos_mat = np.concatenate([np.zeros((n_trials_att, 1, 3), dtype=np.int64), np.cumsum(st_mat, axis=1)], axis=1)
    base = 2 * ns_i + 3
    q = pos_mat + ns_i + 1
    keys = (q[:, :, 0] * base + q[:, :, 1]) * base + q[:, :, 2]
    keys_sorted = np.sort(keys, axis=1)
    no_collision = np.all(np.diff(keys_sorted, axis=1) > 0, axis=1)
    frac_saw_emp.append(float(np.mean(no_collision)))

frac_saw_emp = np.asarray(frac_saw_emp)
slope_att, _ = np.polyfit(n_att_list[1:], np.log(frac_saw_emp[1:]), 1)
theory_slope_att = math.log(mu_cubic / 6.0)

n_ros_list = np.array([16, 32, 64, 96, 128])
m_ros_runs = 500
meff_frac = []
for n_r in n_ros_list:
    _, w_list = zip(*(simulation.self_avoiding_walk(int(n_r), rng=rng_att) for _ in range(m_ros_runs)), strict=True)
    w_arr = np.asarray(w_list, dtype=float)
    w_arr /= np.sum(w_arr)
    meff_frac.append(1.0 / (m_ros_runs * float(np.sum(w_arr**2))))
meff_frac = np.asarray(meff_frac)

assert abs(slope_att - theory_slope_att) < 0.025
assert np.all(np.diff(meff_frac) < 0.0)
assert meff_frac[-1] > 0.05  # still dozens of effective independent chains at N=128, vs (mu/6)^128 ~ 1.7e-14 naive

print(
    f"Naive SAW attrition decay slope = {slope_att:.4f} per step (asymptotic ln(mu/6) = {theory_slope_att:.4f})\n"
    f"At N=128: naive survival (mu/6)^128 = {(mu_cubic / 6.0) ** 128:.2e} vs Rosenbluth M_eff/M = {meff_frac[-1]:.3f}"
)

# %% [markdown]
# ## 3. Extend: Universal two-parameter collapse $\alpha(z)$ for PS in cyclohexane
#
# **Mathematical Strategy:** Using `POLYMERS["PS"]` with $b = 1.8\ \mathrm{nm}$ and $M_K = 720\ \mathrm{g/mol}$ together with `CHI_PARAMETERS[("PS", "cyclohexane")]` giving $\chi(T) = 0.2035 + 91.2 / T$ and $\Theta \approx 307.59\ \mathrm{K} = 34.44\ \mathrm{^\circ C}$, compute $N = M / M_K$, $v(T) = (1 - 2\chi(T)) b^3$, $z(M, T) = (3 / 2\pi)^{3/2} v(T) N^{1/2} / b^3$, and $\alpha(z)$ across $T \in [35, 75]\ \mathrm{^\circ C}$ for $M \in \{10^5,\ 5 \times 10^5,\ 2 \times 10^6\}\ \mathrm{g/mol}$. Verify that every $(M, T)$ point satisfies $\alpha^5 - \alpha^3 = \frac{134}{105} z$ identically and compare against perturbation theory $\sqrt{1 + \frac{4}{3} z}$ and the swollen power law $(134 z / 105)^{1/5}$.

# %%
from polyphys import polymers, real_chain

ps_db = polymers.POLYMERS["PS"]
chi_ps_chx = polymers.CHI_PARAMETERS[("PS", "cyclohexane")]
temps_c = np.linspace(35.0, 75.0, 12)
masses_ps = [
    (1.0e5, "o", COLORS["cerulean"], r"$M = 10^5$ g/mol"),
    (5.0e5, "s", COLORS["cobalt"], r"$M = 5 \times 10^5$ g/mol"),
    (2.0e6, "D", COLORS["crimson"], r"$M = 2 \times 10^6$ g/mol"),
]

z_master = np.geomspace(1.0e-2, 18.0, 250)
alpha_master = np.asarray([real_chain.expansion_factor(float(zv)) for zv in z_master])
alpha_pert = np.sqrt(1.0 + (4.0 / 3.0) * z_master)
alpha_asymp = ((134.0 / 105.0) * z_master) ** 0.2

all_residuals = []
state_data = []
for m_val, mk, col, lbl in masses_ps:
    n_k = ps_db.kuhn_segments(m_val)
    z_pts = []
    a_pts = []
    for tc in temps_c:
        tk = float(tc) + 273.15
        v_t = real_chain.excluded_volume(chi_ps_chx.chi(tk), ps_db.kuhn_length)
        z_t = real_chain.interpenetration_z(n_k, ps_db.kuhn_length, v_t)
        a_t = real_chain.expansion_factor(z_t)
        z_pts.append(z_t)
        a_pts.append(a_t)
        all_residuals.append(abs((a_t**5 - a_t**3) - (134.0 / 105.0) * z_t))
    state_data.append((np.asarray(z_pts), np.asarray(a_pts), mk, col, lbl))

max_quintic_res = float(max(all_residuals))
assert max_quintic_res < 1.0e-11
assert abs(alpha_master[0] - alpha_pert[0]) < 1.0e-3

print(
    f"PS/cyclohexane Theta = {chi_ps_chx.theta_temperature - 273.15:.2f} degC | "
    f"max quintic residual across 36 (M, T) states = {max_quintic_res:.2e}"
)

fig, axes = figure(1, 2)

n_att_smooth = np.linspace(4.0, 128.0, 200)
axes[0].semilogy(
    n_att_list,
    frac_saw_emp,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.3,
    ms=5.2,
    label="naive SAW survival",
)
axes[0].semilogy(
    n_att_smooth,
    1.22 * ((mu_cubic / 6.0) ** n_att_smooth) * (n_att_smooth**0.1575),
    "--",
    color=COLORS["crimson"],
    lw=1.3,
    label=r"$1.22 (\mu / 6)^N N^{\gamma - 1}$",
)
axes[0].semilogy(
    n_ros_list,
    meff_frac,
    "s-",
    color=COLORS["cobalt"],
    ms=4.8,
    label=r"Rosenbluth $M_{\mathrm{eff}} / M$",
)
axes[0].set(
    xlabel=r"number of cubic-lattice steps $N$",
    ylabel=r"surviving or effective fraction",
    xlim=(0.0, 134.0),
    ylim=(1.0e-14, 2.0),
)
axes[0].legend(loc="lower left", fontsize=7.2)
panel_label(axes[0], "(a)", x=0.88, y=0.72)

axes[1].semilogx(z_master, alpha_master, "-", color="#333333", lw=1.7, label=r"modified Flory $\alpha(z)$")
axes[1].semilogx(z_master, alpha_pert, ":", color=COLORS["plum"], lw=1.4, label=r"perturbation $\sqrt{1 + 4z/3}$")
axes[1].semilogx(
    z_master[z_master >= 0.4],
    alpha_asymp[z_master >= 0.4],
    "--",
    color=COLORS["carmine"],
    lw=1.2,
    label=r"asymptote $(134z/105)^{1/5}$",
)
for z_pts, a_pts, mk, col, lbl in state_data:
    axes[1].semilogx(
        z_pts[::2],
        a_pts[::2],
        mk,
        color=col,
        mfc="white" if mk == "o" else col,
        mew=1.2,
        ms=4.8,
        label=lbl,
    )
axes[1].set(
    xlabel=r"excluded-volume parameter $z$",
    ylabel=r"coil expansion factor $\alpha = R / R_0$",
    xlim=(1.0e-2, 18.0),
    ylim=(0.95, 2.05),
)
axes[1].legend(loc="upper left", fontsize=6.9)
panel_label(axes[1], "(b)", x=0.88, y=0.22)

show_figure(fig, "sol03_attrition_and_flory_alpha")

# %% [markdown]
# **Figure S3.1.** (a) Exponential attrition of naive simple-sampling SAWs on the cubic lattice — scaling as $f_{\mathrm{SAW}} \sim (\mu / 6)^N$ and falling below $10^{-13}$ by $N = 128$ — contrasted against the Kish effective sample fraction $M_{\mathrm{eff}} / M$ of Rosenbluth importance sampling, which retains $> 6\%$ effective weight efficiency at $N = 128$. (b) Universal two-parameter collapse of coil expansion factor $\alpha(M, T)$ across three polystyrene molar masses in cyclohexane from $35$ to $75\ \mathrm{^\circ C}$ onto $\alpha^5 - \alpha^3 = \frac{134}{105} z$, bridging small-$z$ perturbation theory and the large-$z$ swollen power law.
