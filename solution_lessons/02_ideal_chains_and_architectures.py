# %% [markdown]
# # 02 · Worked Solutions: Ideal Chain Conformations, Kuhn Mapping, and Semiflexible Filaments
#
# **Companion lesson:** [02_ideal_chains_and_architectures.ipynb](../../notebooks/part1_chains_elasticity/02_ideal_chains_and_architectures.ipynb)
#
# Each worked solution states the mathematical strategy, cross-checks analytical formulas and Monte Carlo ensembles against `polyphys.ideal_chain`, and visualizes Zimm-Stockmayer architectural contraction alongside hindered-rotation temperature dependence.
#
# ## 1. Verify: Small-$L/l_p$ catastrophic cancellation in Benoit-Doty $R_g^2$
#
# **Mathematical Strategy:** Expand $e^{-x} = \sum_{m=0}^{7} (-x)^m / \Gamma(m + 1)$ inside Eq. (2.7):
#
# $$\frac{12 \langle R_g^2 \rangle}{L^2} = \frac{12}{x^2}\left[\frac{x}{3} - 1 + \frac{2}{x} - \frac{2(1 - e^{-x})}{x^2}\right] = 1 - \frac{x}{5} + \frac{x^2}{30} - \frac{x^3}{210} + O(x^4).$$
#
# In naive IEEE-754 arithmetic, subtracting $2(1 - e^{-x})/x^2 \approx 2/x - 1 + x/3$ from $2/x - 1 + x/3$ at $x = 10^{-6}$ divides $O(10^{-16})$ machine epsilon by $x^4 = 10^{-24}$, amplifying roundoff noise by $10^8$. Switching to the fifth-order Maclaurin polynomial below $x = 0.05$ (`wlc_radius_of_gyration_squared`) eliminates the cancellation completely.

# %%
import math
from polyphys import constants, ideal_chain

x_tiny = np.geomspace(1.0e-7, 1.0e-1, 13)
lp_unit = 1.0

naive_norm = []
stable_norm = []
asymp_ref = (
    1.0
    - x_tiny / 5.0
    + (x_tiny**2) / 30.0
    - (x_tiny**3) / 210.0
    + (x_tiny**4) / 1680.0
    - (x_tiny**5) / 15120.0
    + (x_tiny**6) / 166320.0
)

for xv in x_tiny:
    xv_f = float(xv)
    rg2_naive = (lp_unit**2) * (xv_f / 3.0 - 1.0 + 2.0 / xv_f - 2.0 * (1.0 - math.exp(-xv_f)) / (xv_f**2))
    rg2_stable = ideal_chain.wlc_radius_of_gyration_squared(xv_f * lp_unit, lp_unit)
    naive_norm.append(12.0 * rg2_naive / (xv_f**2))
    stable_norm.append(12.0 * rg2_stable / (xv_f**2))

naive_norm = np.asarray(naive_norm)
stable_norm = np.asarray(stable_norm)

max_stable_err = float(np.max(np.abs(stable_norm - asymp_ref)))
max_naive_err = float(np.max(np.abs(naive_norm - asymp_ref)))

assert max_stable_err < 1.0e-11
assert max_naive_err > 1.0  # catastrophic loss of precision in naive formula at x <= 1e-5

print(
    f"Benoit-Doty rod limit (x in [1e-7, 1e-1]):\n"
    f"  Max error (polyphys Taylor-stabilized) = {max_stable_err:.2e}\n"
    f"  Max error (naive floating-point exp)   = {max_naive_err:.2e} (at x=1e-7, naive gives {naive_norm[0]:.3e})"
)

# %% [markdown]
# ## 2. Diagnose: Hindered-rotation temperature dependence and the pentane effect
#
# **Mathematical Strategy:** Convert $\Delta E_{\mathrm{mol}} = 2.1 \times 10^3\ \mathrm{J/mol}$ to single-bond energy $\Delta E = \Delta E_{\mathrm{mol}} / N_A$. In the three-state rotational-isomeric approximation with $\phi_t = 0^{\circ}$ and $\phi_{g^{\pm}} = \pm 120^{\circ}$ where $\cos 120^{\circ} = -1/2$, Boltzmann weighting gives $f_t(T) = [1 + 2\exp(-\Delta E / k_B T)]^{-1}$ and $\langle \cos\phi \rangle = f_t - \frac{1}{2}(1 - f_t) = \frac{1}{2}(3 f_t - 1)$. As $T \to \infty$, $f_t \to 1/3$ and $\langle \cos\phi \rangle \to 0$, recovering the tetrahedral FRC value $C_{\infty} \to 2.20$. At $T = 413\ \mathrm{K}$, independent torsions yield $C_{\infty} \approx 3.43$, below experimental $7.4$ because consecutive $g^+ g^-$ pairs experience severe steric overlap (the pentane effect).

# %%
from polyphys._solvers import bisect

de_bond_j = 2.1e3 / constants.N_A
t_grid = np.linspace(200.0, 1000.0, 161)
c_inf_indep = []
for tv in t_grid:
    ft_v = ideal_chain.trans_fraction(de_bond_j, float(tv))
    mc_v = ideal_chain.mean_cos_torsion(ft_v)
    c_inf_indep.append(ideal_chain.hindered_rotation_characteristic_ratio(mc_v))
c_inf_indep = np.asarray(c_inf_indep)

ft_inf = ideal_chain.trans_fraction(de_bond_j, 1.0e8)
c_inf_high_t = ideal_chain.hindered_rotation_characteristic_ratio(ideal_chain.mean_cos_torsion(ft_inf))
c_frc_exact = ideal_chain.freely_rotating_characteristic_ratio(68.0)

ft_413 = ideal_chain.trans_fraction(de_bond_j, 413.15)
c_indep_413 = ideal_chain.hindered_rotation_characteristic_ratio(ideal_chain.mean_cos_torsion(ft_413))
cos_phi_eff_pe = bisect(
    lambda cp: ideal_chain.hindered_rotation_characteristic_ratio(cp) - 7.4,
    0.0,
    0.99,
)
ft_eff_pe = (2.0 * cos_phi_eff_pe + 1.0) / 3.0

assert np.isclose(c_inf_high_t, c_frc_exact, rtol=1.0e-4)
assert c_indep_413 < 7.4
assert np.isclose(ideal_chain.hindered_rotation_characteristic_ratio(cos_phi_eff_pe), 7.4, rtol=1.0e-10)

print(
    f"PE at 413.15 K: independent-torsion f_t = {ft_413:.3f}, C_inf = {c_indep_413:.2f} (high-T FRC limit {c_frc_exact:.2f})\n"
    f"Matching experimental PE C_inf = 7.4 requires effective <cos phi> = {cos_phi_eff_pe:.4f} (effective f_t = {ft_eff_pe:.3f})"
)

# %% [markdown]
# ## 3. Extend: Zimm-Stockmayer star and ring contraction verified by 3D Monte Carlo
#
# **Mathematical Strategy:** For fixed total Kuhn segment count $N = 240$ and bond length $b = 1.0\ \mathrm{nm}$ across $M_{\mathrm{ens}} = 3000$ realizations:
# 1. *Linear chain:* Sum $N$ unit vectors uniformly distributed on $S^2$ to obtain $N + 1$ bead coordinates.
# 2. *Closed ideal ring (Brownian bridge):* Draw $N$ isotropic unit Gaussian step vectors and subtract their per-chain sample mean $\bar{\mathbf{s}} = \frac{1}{N}\sum_{k=1}^N \mathbf{s}_k$, rescaling variance by $N / (N - 1)$ so step covariance preserves $\langle \mathbf{R}_g^2 \rangle = N b^2 / 12$, ensuring that $\sum_{k=1}^N (\mathbf{s}_k - \bar{\mathbf{s}}) = \mathbf{0}$ closes the loop identically.
# 3. *Uniform $f$-arm star:* Propagate $f \in \{3, 4, 6, 12\}$ independent arms of $N_{\mathrm{arm}} = N / f$ steps outward from the common branch core at the origin.

# %%
rng_arch = np.random.default_rng(42)
n_tot, b_val, n_ens = 240, 1.0, 3000


def unit_sphere_steps(n_samples: int, n_steps: int) -> np.ndarray:
    v = rng_arch.normal(size=(n_samples, n_steps, 3))
    return (v / np.linalg.norm(v, axis=2, keepdims=True)) * b_val


def ensemble_rg2(coords: np.ndarray) -> float:
    centered = coords - np.mean(coords, axis=1, keepdims=True)
    return float(np.mean(np.sum(centered**2, axis=2)))


# Linear chain
lin_steps = unit_sphere_steps(n_ens, n_tot)
lin_coords = np.concatenate([np.zeros((n_ens, 1, 3)), np.cumsum(lin_steps, axis=1)], axis=1)
rg2_lin_mc = ensemble_rg2(lin_coords)
rg2_lin_th = ideal_chain.radius_of_gyration_ideal(n_tot, b_val) ** 2

# Closed Gaussian ring (exact Brownian bridge of N beads)
ring_raw = rng_arch.normal(scale=b_val / math.sqrt(3.0), size=(n_ens, n_tot, 3))
ring_bridge = (ring_raw - np.mean(ring_raw, axis=1, keepdims=True)) * math.sqrt(n_tot / (n_tot - 1.0))
ring_coords = np.cumsum(ring_bridge, axis=1)
rg2_ring_mc = ensemble_rg2(ring_coords)
rg2_ring_th = ideal_chain.radius_of_gyration_ring(n_tot, b_val) ** 2
g_ring_mc = rg2_ring_mc / rg2_lin_mc

f_arms_list = [3, 4, 6, 12]
g_star_mc = []
g_star_th = []

for f_arm in f_arms_list:
    n_arm = n_tot // f_arm
    arm_steps = unit_sphere_steps(n_ens, f_arm * n_arm).reshape(n_ens, f_arm, n_arm, 3)
    arm_beads = np.cumsum(arm_steps, axis=2).reshape(n_ens, f_arm * n_arm, 3)
    star_coords = np.concatenate([np.zeros((n_ens, 1, 3)), arm_beads], axis=1)
    rg2_s_mc = ensemble_rg2(star_coords)
    rg2_s_th = ideal_chain.radius_of_gyration_star(n_arm, b_val, f_arm) ** 2
    g_star_mc.append(rg2_s_mc / rg2_lin_mc)
    g_star_th.append(rg2_s_th / rg2_lin_th)
    assert np.isclose(rg2_s_th / rg2_lin_th, (3.0 * f_arm - 2.0) / (f_arm**2), rtol=1.0e-14)

g_star_mc = np.asarray(g_star_mc)
g_star_th = np.asarray(g_star_th)

assert abs(rg2_lin_mc - rg2_lin_th) / rg2_lin_th < 0.025
assert abs(g_ring_mc - 0.50) < 0.025
assert np.all(np.abs(g_star_mc - g_star_th) < 0.025)

print(
    f"Linear R_g^2: MC = {rg2_lin_mc:.2f} nm^2 (theory {rg2_lin_th:.2f}) | "
    f"Ring g: MC = {g_ring_mc:.3f} (theory 0.500)\n"
    + "\n".join(
        f"  {fa:2d}-arm star: g_MC = {gm:.3f}, g_theory = {gt:.3f}"
        for fa, gm, gt in zip(f_arms_list, g_star_mc, g_star_th, strict=True)
    )
)

f_cont = np.linspace(2.0, 13.0, 200)
g_cont = (3.0 * f_cont - 2.0) / (f_cont**2)

fig, axes = figure(1, 2)

axes[0].plot(f_cont, g_cont, "-", color=COLORS["cobalt"], label=r"Zimm-Stockmayer $(3f - 2)/f^2$")
axes[0].plot(
    [2] + f_arms_list,
    [1.0] + list(g_star_mc),
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.4,
    ms=5.5,
    label=r"3D star MC, $N = 240$",
)
axes[0].axhline(0.5, color=COLORS["plum"], ls="--", lw=1.2, label=r"ring theory, $g = 1/2$")
axes[0].plot([2.5], [g_ring_mc], "D", color=COLORS["plum"], mfc=COLORS["peach"], mew=1.3, ms=5.8, label="ring MC")
axes[0].set(
    xlabel=r"arm functionality $f$",
    ylabel=r"contraction factor $g = \langle R_g^2 \rangle / \langle R_g^2 \rangle_{\mathrm{lin}}$",
    xlim=(1.6, 12.6),
    ylim=(0.15, 1.08),
)
axes[0].legend(loc="upper right", fontsize=7.3)
panel_label(axes[0], "(a)", x=0.04, y=0.22)

axes[1].plot(t_grid, c_inf_indep, "-", color=COLORS["cobalt"], label=r"independent RIS")
axes[1].axhline(c_frc_exact, color=COLORS["cerulean"], ls="--", lw=1.2, label=r"FRC high-$T$ limit, $2.20$")
axes[1].plot(
    [413.15],
    [7.4],
    "D",
    color=COLORS["crimson"],
    mfc=COLORS["peach"],
    mew=1.4,
    ms=6.0,
    label=r"PE melt at $413$ K, $7.40$",
)
axes[1].annotate(
    "pentane $g^+g^-$\nsteric boost",
    xy=(413.15, 7.15),
    xytext=(460.0, 5.2),
    arrowprops=dict(arrowstyle="->", color=COLORS["carmine"], lw=1.1),
    fontsize=7.8,
    color=COLORS["carmine"],
)
axes[1].set(
    xlabel=r"temperature $T$ (K)",
    ylabel=r"characteristic ratio $C_{\infty}$",
    xlim=(200.0, 1000.0),
    ylim=(1.8, 9.0),
)
axes[1].legend(loc="upper right", fontsize=7.2)
panel_label(axes[1], "(b)", x=0.04, y=0.22)

show_figure(fig, "sol02_architectures_and_ris")

# %% [markdown]
# **Figure S2.1.** (a) Zimm-Stockmayer architectural contraction ratio $g = \langle R_g^2 \rangle / \langle R_g^2 \rangle_{\mathrm{lin}}$ at fixed total segment count $N = 240$, confirming $3000$-walk 3D Monte Carlo agreement across $f$-arm stars and closed rings. (b) Temperature dependence of polyethylene's independent-torsion characteristic ratio $C_{\infty}(T)$, approaching the freely rotating floor $2.20$ at high $T$ while highlighting the additional correlated $g^+ g^-$ steric stiffening required to reach the experimental melt value $C_{\infty} = 7.4$ at $413\ \mathrm{K}$.
