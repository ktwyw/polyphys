# %% [markdown]
# # 03 · Excluded Volume, Thermal Blobs, and Self-Avoiding Walks
#
# **Track:** Part I — Chain Architecture, Statistics & Single-Molecule Elasticity · **Companion Reference:** Rubinstein and Colby (2003), Ch. 3; de Gennes (1979), Chs. I, III; Madras and Sokal (1988)
#
# **Prerequisites:** Chapter 02 (ideal Kuhn chains), statistical-mechanical virial integrals, root-finding by bisection · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# In Chapter 02, ideal random-walk chains allowed monomers separated by many chemical bonds to occupy the same region of space without energetic penalty, yielding universal Gaussian scaling $R_0 = b N^{1/2}$ with exponent $\nu = 1/2$. In a dilute solution, however, two segments cannot overlap their steric cores, and solvent-mediated attractions can either undercompensate, exactly balance, or outweigh that short-range repulsion. Changing solvent temperature by a few tens of kelvins around the Flory theta point transforms a single high-molar-mass macromolecule from a swollen self-avoiding coil with $\nu \approx 0.588$ into an ideal random walk with $\nu = 1/2$ or a dense collapsed globule with $\nu = 1/3$.
#
# This chapter develops the microscopic, mean-field, scaling, and stochastic descriptions of real chains implemented in `polyphys.real_chain` and `polyphys.simulation`. We compute excluded volume $v(T)$ directly from the Mayer $f$-function integral, derive Flory's free-energy balance and solve the modified Flory quintic $\alpha^5 - \alpha^3 = \frac{134}{105} z$ transparently by bisection, unify good, theta, and poor solvents continuously through thermal-blob scaling $g_T = b^6 / v^2$, and sample 3D cubic-lattice self-avoiding walks via Rosenbluth importance weighting.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Define excluded volume $v$ through the Mayer $f$-function integral and lattice $\chi$ parameter, derive the Flory exponent $\nu_F = 3/(d + 2) = 3/5$ versus the 3D renormalization-group value $\nu = 0.588$, and construct continuous thermal-blob crossovers across good, theta, and poor solvents.
# - **Algorithmic:** Integrate Mayer $f$-functions numerically, solve $\alpha^5 - \alpha^3 = \frac{134}{105} z$ via bracketed bisection above its turning point $\alpha_{\min} = \sqrt{3/5}$, and evaluate importance-weighted ensemble averages and Kish effective sample sizes for Rosenbluth self-avoiding walks.
# - **Verification:** Verify Mayer $f$-function integrals against exact square-well formulas, cross-check bisection roots against `polyphys.real_chain.expansion_factor`, verify $C^0$ continuity of `chain_size` at $N = g_T$, and benchmark cubic-lattice random walks at $\nu = 0.50$ against Rosenbluth self-avoiding walks near $\nu \approx 0.59$.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# **Step 1 — Mayer $f$-function and microscopic excluded volume.** Consider two Kuhn monomers interacting in an implicit solvent at temperature $T$ through a spherically symmetric potential of mean force $U(r)$. The Mayer $f$-function $f(r) = \exp[-U(r)/(k_B T)] - 1$ vanishes at large separation where $U(r) \to 0$ and equals $-1$ inside an impenetrable hard core where $U(r) = +\infty$. Its negative volume integral defines the net two-body excluded volume $v$:
#
# $$v(T) = -\int f(r)\ d^3r = \int_0^{\infty} \left[1 - \exp\left(-\frac{U(r)}{k_B T}\right)\right] 4\pi r^2\ dr. \tag{3.1}$$
#
# For a hard sphere of diameter $\sigma$ surrounded by a square attractive well of depth $\varepsilon > 0$ over $\sigma < r < \lambda\sigma$ with range ratio $\lambda > 1$, Eq. (3.1) evaluates in closed form to
#
# $$v(T) = \frac{4\pi\sigma^3}{3}\left[1 - (\lambda^3 - 1)\left(e^{\varepsilon / (k_B T)} - 1\right)\right], \qquad \frac{k_B \Theta}{\varepsilon} = \frac{1}{\ln\left[1 + (\lambda^3 - 1)^{-1}\right]}. \tag{3.2}$$
#
# At the theta temperature $T = \Theta$, peripheral attraction cancels hard-core repulsion so that $v = 0$. Near $\Theta$, $v(T) \simeq b^3 (T - \Theta)/T$, matching the Flory-Huggins lattice expression $v = (1 - 2\chi) b^3$ (`excluded_volume`), where $\chi = 0$ is athermal with $v = b^3$, $0 < \chi < 1/2$ is a good solvent with $v > 0$, $\chi = 1/2$ is a theta solvent with $v = 0$, and $\chi > 1/2$ is a poor solvent with $v < 0$.
#
# **Step 2 — Flory mean-field balance and two-parameter expansion factor $\alpha(z)$.** For a chain of $N$ Kuhn monomers swollen to radius $R > R_0 = b N^{1/2}$ in $d$-dimensional space, Flory approximated the conformational free energy by adding the ideal Gaussian stretching cost to the mean-field two-body steric energy of $N$ monomers uniformly distributed at density $c \sim N / R^d$:
#
# $$\frac{F(R)}{k_B T} \simeq \frac{3 R^2}{2 N b^2} + \frac{v N^2}{2 R^d}, \qquad \frac{\partial F}{\partial R} = 0 \implies R_F \sim b \left(\frac{v}{b^3}\right)^{1/(d + 2)} N^{3/(d + 2)}. \tag{3.3}$$
#
# In $d = 3$, Eq. (3.3) predicts $\nu_F = 3/5 = 0.600$, lying close to the 3D renormalization-group and Monte Carlo value $\nu = 0.5876 \approx 0.588$ because mean-field neglect of pair correlations overestimates both repulsive energy and Gaussian elastic entropy in compensating directions.
#
# Dividing $R$ by $R_0 = b N^{1/2}$ defines the coil expansion factor $\alpha = R / R_0$ as a universal function of the two-parameter excluded-volume coupling $z$:
#
# $$z = \left(\frac{3}{2\pi}\right)^{3/2} \frac{v N^{1/2}}{b^3}, \qquad \alpha^5 - \alpha^3 = \frac{134}{105} z. \tag{3.4}$$
#
# Here the prefactor $134 / 105$ matches exact first-order perturbation theory at small $z$ while preserving Flory's $\alpha \sim z^{1/5}$ asymptote — giving $R = \alpha R_0 \propto N^{1/10} N^{1/2} = N^{3/5}$ — for $z \gg 1$.
#
# **Step 3 — Thermal blobs and continuous solvent-quality crossover.** When $\lvert v \rvert \ll b^3$ near $\chi = 1/2$, short subchains of $g$ segments remain unperturbed Gaussian walks of size $\xi = b g^{1/2}$ because their cumulative two-body interaction $\sim k_B T \lvert v \rvert g^2 / \xi^3 = k_B T (\lvert v \rvert / b^3) g^{1/2}$ is smaller than $k_B T$. Setting $(\lvert v \rvert / b^3) g_T^{1/2} = 1$ defines the **thermal blob** of $g_T$ segments and diameter $\xi_T$:
#
# $$g_T = \frac{b^6}{v^2}, \qquad \xi_T = b g_T^{1/2} = \frac{b^4}{\lvert v \rvert}. \tag{3.5}$$
#
# Across all chain lengths $N$, three continuous regimes emerge (`chain_size`):
# 1. *Ideal short-chain or theta regime, where $v = 0$ or $N \le g_T$:* $R = b N^{1/2}$.
# 2. *Swollen good-solvent chain of blobs, where $v > 0$ and $N > g_T$:* The $N / g_T$ thermal blobs form a self-avoiding walk $R = \xi_T (N / g_T)^{3/5} = b (v / b^3)^{1/5} N^{3/5}$, joining $b N^{1/2}$ continuously at $N = g_T$.
# 3. *Collapsed poor-solvent globule, where $v < 0$ and $N > g_T$:* Attractive thermal blobs pack at constant density into volume $(N / g_T) \xi_T^3$, yielding $R = \xi_T (N / g_T)^{1/3} = b (b^3 / \lvert v \rvert)^{1/3} N^{1/3}$ with $\nu = 1/3$, which also joins $b N^{1/2}$ continuously at $N = g_T$.
#
# **Step 4 — Rosenbluth importance-weighted self-avoiding walks.** On the 3D simple cubic lattice of coordination $6$, only a fraction $\sim (\mu / 6)^N$ with connective constant $\mu \approx 4.684$ of unconstrained random walks avoid self-intersection. The Rosenbluth algorithm grows exclusively into the $m_k$ unoccupied nearest neighbors at step $k$ — where $1 \le m_1 \le 6$ and $1 \le m_k \le 5$ for $k \ge 2$ — restarting dead ends when $m_k = 0$, and reweights each completed walk $s \in \{1, \dots, M\}$ by its inverse bias probability $W_s$ to recover unbiased SAW averages and Kish effective sample size $M_{\mathrm{eff}}$:
#
# $$W_s = \frac{m_{s,1}}{6} \prod_{k=2}^{N} \frac{m_{s,k}}{5}, \qquad \langle \mathbf{R}^2 \rangle_{\mathrm{SAW}} = \frac{\sum_{s=1}^{M} W_s \mathbf{R}_s^2}{\sum_{s=1}^{M} W_s}, \qquad M_{\mathrm{eff}} = \frac{\left(\sum_{s=1}^{M} W_s\right)^2}{\sum_{s=1}^{M} W_s^2}. \tag{3.6}$$
#
# | Symbol | Physical Meaning | Unit |
# |---|---|---|
# | $U(r), f(r)$ | Monomer-monomer potential of mean force and Mayer $f$-function | $\mathrm{J}$, dimensionless |
# | $v, \chi, \Theta$ | Excluded volume, Flory-Huggins parameter, Flory theta temperature | $\mathrm{nm^3}$, dimensionless, $\mathrm{K}$ |
# | $\nu, \nu_F$ | Asymptotic 3D SAW exponent $0.588$ and Flory mean-field estimate $3/5$ | dimensionless |
# | $z, \alpha$ | Two-parameter interaction variable and expansion factor $R / R_0$ | dimensionless |
# | $g_T, \xi_T$ | Monomers per thermal blob $b^6 / v^2$ and thermal-blob size $b^4 / \lvert v \rvert$ | dimensionless, $\mathrm{nm}$ |
# | $W_s, M_{\mathrm{eff}}$ | Rosenbluth importance weight of walk $s$ and Kish effective sample count | dimensionless |
#
# ## 3. Inside the Algorithm
#
# Two algorithmic details govern root-finding for $\alpha(z)$ and statistical estimation for Rosenbluth SAWs:
# 1. **Monotonic bracket selection for $\alpha^5 - \alpha^3 = c z$:** Differentiating $h(\alpha) = \alpha^5 - \alpha^3$ gives $h'(\alpha) = \alpha^2 (5\alpha^2 - 3)$, which vanishes at $\alpha_{\min} = \sqrt{3/5} \approx 0.7746$ where $h(\alpha_{\min}) = -\frac{2}{5}(3/5)^{3/2} \approx -0.1859$. Because $h(\alpha)$ decreases for $\alpha \in (0, \sqrt{3/5})$ and increases strictly for $\alpha > \sqrt{3/5}$, bracketing bisection on $[\sqrt{3/5},\ \max(2.0,\ 2.0 + c z)]$ isolates the physical branch cleanly for every $c z \ge h(\alpha_{\min})$ without derivative blowup.
# 2. **Weighted standard error with Kish effective sample size:** Because Rosenbluth weights $W_s$ develop broad log-normal dispersion at large $N$, treating $M$ weighted walks as $M$ independent samples severely underestimates statistical uncertainty. Using normalized weights $\tilde{w}_s = W_s / \sum_j W_j$ and $M_{\mathrm{eff}} = (\sum_s \tilde{w}_s^2)^{-1}$ (`simulation.sample_statistics`) accounts for weight variance via Bessel-corrected variance $\frac{M_{\mathrm{eff}}}{M_{\mathrm{eff}} - 1}\sum_s \tilde{w}_s^2 (R_s^2 - \langle R^2 \rangle)^2$.
#
# > **Numerical Watch-Outs:**
# > - **Mayer integrand overflow inside repulsive cores:** For Lennard-Jones potentials $U(r) = 4\varepsilon [(\sigma/r)^{12} - (\sigma/r)^6]$, $U(r)/(k_B T) \to +\infty$ as $r \to 0^+$. Evaluating `-math.expm1(-u_over_kt)` (or clamping `1 - exp(-u_over_kt)` to `1.0` when `u_over_kt > 50`) avoids underflow/overflow artifacts near $r = 0$.
# > - **Discontinuous naive regime switching:** Switching directly from $R = b N^{1/2}$ at $\chi = 0.5$ to $R = b N^{3/5}$ for any $\chi < 0.5$ omitting the $(v / b^3)^{1/5}$ prefactor and $N \le g_T$ guard creates an unphysical jump at the theta point; `real_chain.chain_size` enforces exact continuity at $N = g_T$.
# > - **Rosenbluth weight degeneracy at large $N$:** Above $N \approx 250$, a few high-weight conformations dominate $\sum_s W_s$ so that $M_{\mathrm{eff}} \ll M$; for ultra-long chains with $N \ge 500$, Markov-chain pivot Monte Carlo (Madras and Sokal 1988) replaces static Rosenbluth growth.

# %%
import math
from polyphys import real_chain, simulation


def simpson_uniform(y_arr: np.ndarray, x_arr: np.ndarray) -> float:
    """Composite Simpson rule on an odd-count uniform grid (exact for degree <= 3 polynomials)."""
    h_step = float((x_arr[-1] - x_arr[0]) / (x_arr.size - 1))
    return float((h_step / 3.0) * (y_arr[0] + y_arr[-1] + 4.0 * np.sum(y_arr[1:-1:2]) + 2.0 * np.sum(y_arr[2:-1:2])))


def mayer_square_well_quad(t_red: float, sigma: float = 1.0, lam: float = 1.5, n_sub: int = 2001) -> float:
    """Piecewise composite-Simpson quadrature of v = int [1 - exp(-U/kT)] 4 pi r^2 dr for a square-well monomer."""
    r_core = np.linspace(0.0, sigma, n_sub)
    r_well = np.linspace(sigma, lam * sigma, n_sub)
    int_core = simpson_uniform(4.0 * math.pi * (r_core**2) * 1.0, r_core)
    int_well = simpson_uniform(4.0 * math.pi * (r_well**2) * (-math.expm1(1.0 / t_red)), r_well)
    return int_core + int_well


def flory_alpha_bisect_scratch(z_val: float, prefactor: float = 134.0 / 105.0, tol: float = 1.0e-12) -> float:
    """Transparent bisection solver for alpha^5 - alpha^3 = prefactor * z on [sqrt(3/5), hi]."""
    rhs = prefactor * z_val
    lo = math.sqrt(0.6)
    f_lo = lo**5 - lo**3 - rhs
    if f_lo > 0.0:
        raise ValueError("rhs lies below the physical turning point of alpha^5 - alpha^3")
    hi = max(2.0, 20.0 + max(0.0, rhs))
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if mid**5 - mid**3 - rhs <= 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= tol * max(1.0, mid):
            break
    return 0.5 * (lo + hi)


# 1. Verify Mayer f-function quadrature against analytical Eq. (3.2) including theta cancellation
lam_sw = 1.5
theta_red_exact = 1.0 / math.log(1.0 + 1.0 / (lam_sw**3 - 1.0))
v_hc = (4.0 / 3.0) * math.pi
for t_test in (1.2, theta_red_exact, 6.0):
    v_num = mayer_square_well_quad(t_test, sigma=1.0, lam=lam_sw)
    v_exact = v_hc * (1.0 - (lam_sw**3 - 1.0) * (math.exp(1.0 / t_test) - 1.0))
    assert np.isclose(v_num, v_exact, atol=1.0e-11)
assert abs(mayer_square_well_quad(theta_red_exact)) < 1.0e-11

# 2. Verify from-scratch bisection for alpha(z) against polyphys.real_chain.expansion_factor
for z_test in (-0.12, 0.0, 0.08, 1.0, 12.0, 150.0):
    a_s = flory_alpha_bisect_scratch(z_test)
    a_p = real_chain.expansion_factor(z_test)
    assert np.isclose(a_s, a_p, rtol=1.0e-11)

# 3. Verify exact C^0 continuity and monotonicity of chain_size across good/theta/poor solvents
chi_chk = np.linspace(0.0, 1.0, 201)
sizes_chk = np.asarray([real_chain.chain_size(400.0, 1.0, float(cv)).size for cv in chi_chk])
assert np.all(np.diff(sizes_chk) <= 1.0e-12)  # monotonically non-increasing across chi
cs_boundary_good = real_chain.chain_size(25.0, 1.0, 0.40)  # v = 0.2 b^3 -> g_T = 25
cs_boundary_poor = real_chain.chain_size(25.0, 1.0, 0.60)  # v = -0.2 b^3 -> g_T = 25
assert np.isclose(cs_boundary_good.size, 5.0, rtol=1.0e-14)
assert np.isclose(cs_boundary_poor.size, 5.0, rtol=1.0e-14)

print(
    f"Square-well reduced Theta = {theta_red_exact:.4f} (v(Theta) = {mayer_square_well_quad(theta_red_exact):.2e}) | "
    f"alpha(z=10) = {flory_alpha_bisect_scratch(10.0):.5f} | g_T(chi=0.4) = {cs_boundary_good.thermal_blob_monomers:.1f}"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 3.1 tests excluded-volume swelling through both 3D lattice Monte Carlo ensembles and thermal-blob scaling crossovers. In Panel (a), we simulate unconstrained simple cubic random walks using $4000$ vectorized walks per length alongside Rosenbluth importance-weighted self-avoiding walks via `simulation.self_avoiding_walk` with $750$ weighted walks per length across $N \in \{12, 24, 48, 96, 160\}$, extracting the power-law scaling exponents $\nu_{\mathrm{RW}}$ and $\nu_{\mathrm{SAW}}$ via `simulation.fit_exponent`.
#
# In Panel (b), we evaluate the swelling/collapse ratio $R(\chi) / R_0$ across Flory-Huggins interaction parameter $\chi \in [0.0, 1.0]$ for three chain lengths $N \in \{25, 160, 1000\}$ via `real_chain.chain_size`, highlighting how the ideal thermal-blob plateau where $\lvert 1 - 2\chi \rvert \le N^{-1/2}$ — meaning $N \le g_T$ and $R = R_0$ — narrows as chain length grows.

# %%
import matplotlib.ticker as mticker

rng_saw = np.random.default_rng(2026)
ns_lat = np.array([12, 24, 48, 96, 160])
n_rw_ens = 4000
n_saw_ens = 750
cubic_moves = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]])

rw_rms = []
saw_rms = []
saw_rms_err = []
saw_neff = []

for n_step in ns_lat:
    ns_int = int(n_step)
    # Vectorized cubic-lattice random walks
    steps_rw = cubic_moves[rng_saw.integers(0, 6, size=(n_rw_ens, ns_int))]
    end_rw = np.sum(steps_rw, axis=1)
    r2_rw_mean = float(np.mean(np.sum(end_rw**2, axis=1)))
    rw_rms.append(math.sqrt(r2_rw_mean))

    # Rosenbluth importance-weighted self-avoiding walks
    confs_s, weights_s = zip(*(simulation.self_avoiding_walk(ns_int, rng=rng_saw) for _ in range(n_saw_ens)), strict=True)
    st_s = simulation.sample_statistics(confs_s, weights_s)
    w_norm = np.asarray(weights_s, dtype=float)
    w_norm /= np.sum(w_norm)
    saw_neff.append(1.0 / float(np.sum(w_norm**2)))
    rms_val = math.sqrt(st_s.mean_r2)
    saw_rms.append(rms_val)
    saw_rms_err.append(0.5 * st_s.sem_r2 / rms_val)

rw_rms = np.asarray(rw_rms)
saw_rms = np.asarray(saw_rms)
saw_rms_err = np.asarray(saw_rms_err)

nu_rw_fit, amp_rw_fit = simulation.fit_exponent(ns_lat, rw_rms)
nu_saw_fit, amp_saw_fit = simulation.fit_exponent(ns_lat[1:], saw_rms[1:])

assert abs(nu_rw_fit - 0.50) < 0.015
assert 0.56 < nu_saw_fit < 0.62
assert np.all(saw_rms > rw_rms)

# Panel (b): Thermal-blob crossover R / R_0 across chi in [0, 1]
chi_sweep = np.linspace(0.0, 1.0, 401)
n_blob_cases = [
    (25.0, COLORS["cerulean"], "--", r"$N = 25$"),
    (160.0, COLORS["cobalt"], "-", r"$N = 160$"),
    (1000.0, COLORS["crimson"], "-.", r"$N = 1000$"),
]

print(
    f"Cubic-lattice scaling: nu_RW = {nu_rw_fit:.3f} (exact 0.500), nu_SAW (N>=24) = {nu_saw_fit:.3f} (3D RG 0.588) | "
    f"Rosenbluth M_eff at N=160 is {saw_neff[-1]:.0f}/{n_saw_ens}"
)

fig, axes = figure(1, 2)

n_line = np.geomspace(10.0, 190.0, 100)
axes[0].loglog(ns_lat, rw_rms, "o", color=COLORS["cobalt"], mfc="white", mew=1.3, ms=5.2, label=rf"random walk, $\nu = {nu_rw_fit:.3f}$")
axes[0].loglog(n_line, np.sqrt(n_line), "-", color=COLORS["cobalt"], lw=1.3)
axes[0].errorbar(
    ns_lat,
    saw_rms,
    yerr=2.0 * saw_rms_err,
    fmt="s",
    color=COLORS["crimson"],
    ms=4.8,
    capsize=2.2,
    lw=1.1,
    label=rf"Rosenbluth SAW, $\nu = {nu_saw_fit:.3f}$",
)
axes[0].loglog(n_line, amp_saw_fit * (n_line**nu_saw_fit), "--", color=COLORS["crimson"], lw=1.3)
slope_triangle(axes[0], 24.0, 3.7, 0.50, width_decades=0.36, above=False, label=r"$N^{0.50}$")
slope_triangle(axes[0], 24.0, 9.6, 0.588, width_decades=0.42, above=True, label=r"$N^{0.588}$")
axes[0].yaxis.set_major_locator(mticker.FixedLocator([2.0, 3.0, 5.0, 10.0, 20.0, 30.0]))
axes[0].yaxis.set_major_formatter(mticker.FormatStrFormatter("%g"))
axes[0].yaxis.set_minor_formatter(mticker.NullFormatter())
axes[0].set(
    xlabel=r"number of lattice steps $N$",
    ylabel=r"RMS size $\langle \mathbf{R}^2 \rangle^{1/2} / b$",
    xlim=(9.5, 200.0),
    ylim=(1.85, 36.0),
)
axes[0].legend(loc="lower right", fontsize=7.2)
panel_label(axes[0], "(a)")

# Shade ideal thermal-blob window for N = 25: |1 - 2*chi| <= 1/5 -> chi in [0.40, 0.60]
axes[1].axvspan(0.40, 0.60, color=COLORS["ice"], alpha=0.65, label=r"blob window, $N \leq g_T$")
for n_c, col_c, ls_c, lbl_c in n_blob_cases:
    r0_c = math.sqrt(n_c)
    ratio_curve = np.asarray([real_chain.chain_size(n_c, 1.0, float(cv)).size / r0_c for cv in chi_sweep])
    axes[1].plot(chi_sweep, ratio_curve, ls_c, color=col_c, label=lbl_c)
axes[1].axvline(0.50, color="#777777", ls=":", lw=1.0)
axes[1].plot([0.50], [1.0], "D", color=COLORS["plum"], mfc=COLORS["peach"], mew=1.3, ms=5.5, zorder=5, label=r"$\Theta$ point, $\chi = 1/2$")
axes[1].set(
    xlabel=r"Flory-Huggins parameter $\chi$",
    ylabel=r"coil ratio $R(\chi) / R_0$",
    xlim=(0.0, 1.0),
    ylim=(0.22, 2.38),
)
axes[1].legend(loc="upper right", fontsize=7.0)
panel_label(axes[1], "(b)", x=0.04, y=0.22)

show_figure(fig, "03_real_chains_and_saw")

# %% [markdown]
# **Figure 3.1.** (a) Root-mean-square end-to-end distance $\langle \mathbf{R}^2 \rangle^{1/2} / b$ on the 3D simple cubic lattice across $N \in [12, 160]$: unconstrained random walks follow exact ideal scaling $N^{1/2}$ with $\nu_{\mathrm{RW}} = 0.50$, whereas Rosenbluth importance-weighted self-avoiding walks from `self_avoiding_walk` with error bars showing $\pm 2\ \mathrm{SEM}$ swell with fitted exponent $\nu_{\mathrm{SAW}} \approx 0.59$ matching the $N^{0.588}$ reference triangle. (b) Thermal-blob solvent-quality crossover $R(\chi) / R_0$ across $\chi \in [0, 1]$ for $N \in \{25, 160, 1000\}$: inside $\lvert 1 - 2\chi \rvert \le N^{-1/2}$ where $N \le g_T$ — shaded for $N = 25$ — chains remain unperturbed at $R / R_0 = 1$, before swelling continuously for $\chi < 1/2$ and collapsing into dense globules for $\chi > 1/2$.
#
# ### How to Read Figure 3.1
# - **Panel (a) stochastic lattice benchmarks (Tier 1 — Independent Numerical Verification):** Open cobalt circles show $4000$-walk cubic-lattice random-walk averages against the analytical line $N^{1/2}$. Filled crimson squares with $\pm 2\ \mathrm{SEM}$ Kish-weighted error bars show $750$-walk Rosenbluth importance-sampled SAWs (`sample_statistics`), recovering the 3D excluded-volume scaling exponent $\nu \approx 0.59$ within statistical uncertainty.
# - **Panel (b) analytical thermal-blob scaling curves (Tier 1 — Independent Numerical Verification):** Curves evaluate `real_chain.chain_size` across $401$ $\chi$ values, demonstrating exact $C^0$ matching between the Gaussian blob interior where $R = R_0$ for $N \le g_T = (1 - 2\chi)^{-2}$ and the outer Flory swollen branch for $v > 0$ and poor-solvent globule branch for $v < 0$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# The thermal-blob hierarchy in Panel (b) explains why experimental scaling plots of $R_g$ versus molar mass $M$ in moderately good solvents often yield apparent slopes $\nu_{\mathrm{app}} \in (0.50, 0.588)$:
# - **Apparent crossover exponents:** Consider polystyrene in cyclohexane just $10\ \mathrm{K}$ above its theta temperature $\Theta = 34.5\ \mathrm{^\circ C}$, where $v / b^3 \approx 0.032$ and $g_T = (b^3 / v)^2 \approx 980$ Kuhn monomers, corresponding to $M_{\mathrm{blob}} = g_T M_K \approx 7 \times 10^5\ \mathrm{g/mol}$. Every polystyrene sample below $700\ \mathrm{kg/mol}$ still lies *inside* a single thermal blob with $N < g_T$ and scales nearly as $M^{0.50}$; only ultra-high-molar-mass chains with $M \gg 10^6\ \mathrm{g/mol}$ contain enough thermal blobs to reach the asymptotic $\nu = 0.588$ slope.
# - **Upper critical dimensionality at $d_c = 4$:** In Flory's $d$-dimensional balance Eq. (3.3), $\nu_F = 3 / (d + 2)$ equals the ideal random-walk exponent $1/2$ at $d = 4$ because two 2D random-walk manifolds generically miss each other in four-dimensional space. For $d \ge 4$, excluded volume becomes irrelevant on large scales and $\nu = 1/2$.
#
# > **Self-Check Question 1:** At the Flory theta temperature $T = \Theta$ where $v = 0$, do two monomers cease exerting forces on one another?
# >
# > *Answer:* No. Each monomer still possesses an impenetrable steric core with $U(r) \to +\infty$ for $r < \sigma$ surrounded by a solvent-mediated attractive shell with $U(r) < 0$. At $T = \Theta$, the positive core contribution and negative attractive-shell contribution inside the Mayer integral Eq. (3.1) cancel to zero so that $v = 0$, making two-body long-range coil swelling vanish while three-body monomer repulsions with $w_3 > 0$ remain active and prevent coil collapse.
#
# > **Self-Check Question 2:** Why must every walk generated by the Rosenbluth algorithm be multiplied by its weight $W_s = (m_{s,1}/6)\prod_{k=2}^N (m_{s,k}/5)$ rather than averaged with equal weight $1/M$?
# >
# > *Answer:* In true equilibrium, every valid $N$-step self-avoiding walk on the cubic lattice has identical statistical weight. During step-by-step Rosenbluth growth, however, a walk entering a congested pocket with only $m_k = 1$ open neighbor is forced to choose that move with probability $1$, whereas an open-coil walk with $m_k = 5$ open neighbors chooses each continuation with probability $1/5$. Thus congested walks are oversampled by factor $1 / W_s$; multiplying each observable by $W_s$ removes this bias exactly.
#
# ## 6. Exercises
#
# 1. **Verify:** Numerically integrate the Mayer $f$-function Eq. (3.1) for the Lennard-Jones 12-6 potential $U(r) = 4\varepsilon [(\sigma / r)^{12} - (\sigma / r)^6]$ across reduced temperatures $T^{\ast} = k_B T / \varepsilon \in [1.0, 8.0]$ using piecewise composite quadrature, locate the reduced theta (Boyle) temperature $\Theta_{\mathrm{LJ}}^{\ast}$ where $v(\Theta_{\mathrm{LJ}}^{\ast}) = 0$ via bisection to verify $\Theta_{\mathrm{LJ}}^{\ast} \approx 3.418$, and confirm linear scaling $v(T^{\ast}) \propto (T^{\ast} - \Theta_{\mathrm{LJ}}^{\ast})/T^{\ast}$ near $\Theta_{\mathrm{LJ}}^{\ast}$.
# 2. **Diagnose:** Quantify simple-sampling SAW attrition on the 3D cubic lattice by generating $15\ 000$ unconstrained random walks at each $N \in \{4, 8, 12, 16, 20, 24\}$, measuring the surviving self-avoiding fraction $f_{\mathrm{SAW}}(N)$, and comparing its exponential decay slope against $\ln(\mu / 6)$ with cubic connective constant $\mu = 4.684$. In parallel, run $500$-walk Rosenbluth ensembles across $N \in \{16, 32, 64, 96, 128\}$ to quantify the decay of Kish effective sample fraction $M_{\mathrm{eff}} / M$.
# 3. **Extend:** Using `polymers.POLYMERS["PS"]` and `polymers.CHI_PARAMETERS[("PS", "cyclohexane")]` where $\chi(T) = 0.2035 + 91.2 / T$, evaluate the two-parameter variable $z(M, T)$ and coil expansion factor $\alpha(M, T)$ across temperatures $T \in [35, 75]\ \mathrm{^\circ C}$ for three polystyrene molar masses $M \in \{10^5,\ 5 \times 10^5,\ 2 \times 10^6\}\ \mathrm{g/mol}$. Verify that all $(M, T)$ states collapse onto the single master curve $\alpha^5 - \alpha^3 = \frac{134}{105} z$, and compare against first-order perturbation theory $\alpha_{\mathrm{PT}} = \sqrt{1 + \frac{4}{3} z}$ and the large-$z$ power law $(134 z / 105)^{1/5}$.
#
# [Executed worked solutions](../../solutions/part1_chains_elasticity/03_real_chains_blobs_and_saw_solutions.ipynb) · [Notation](../../docs/notation.md)
