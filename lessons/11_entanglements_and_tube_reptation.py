# %% [markdown]
# # 11 · Entangled Polymer Melts: Tube Confinement and Doi–Edwards Reptation
#
# **Track:** Part III — Networks, Chain Dynamics & Viscoelastic Rheology
#
# **Companion Reference:** Rubinstein and Colby (2003), Ch. 9; Doi and Edwards (1986), Chs. 6–7; Fetters et al. (1994)
#
# **Prerequisites:** Chapters 09–10 (network plateau elasticity, Rouse modes, overdamped Brownian diffusion), 1D Dirichlet diffusion eigenfunctions
#
# **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# For short unentangled melts (Chapter 10), zero-shear viscosity rises linearly with molar mass, $\eta_0 \propto M^1$, and stress decays smoothly without an intermediate elastic plateau. Once chain molar mass exceeds a characteristic entanglement threshold $M_c \approx 2 M_e$, neighboring backbones cannot pass through one another laterally. This uncrossability traps each test chain inside an effective topological **tube** of diameter $a = b\sqrt{N_e}$, creating a rubber-like viscoelastic **plateau modulus** $G_N^0$ that persists over many decades of time while boosting melt viscosity steeply to $\eta_0 \propto M^{3.4}$.
#
# Edwards (1967) and de Gennes (1971) reduced this intractable many-chain topological problem to one-dimensional curvilinear Brownian motion — **reptation** — of a chain slithering out of its confining tube, and Doi and Edwards (1978, 1986) connected the fraction $\psi(t)$ of unvacated original tube directly to linear viscoelastic stress relaxation $G(t) = G_N^0\psi(t)$. Simulating 1D first-passage tube escape via vectorized Monte Carlo and verifying it against the analytical Doi–Edwards odd-mode series illuminates both the successes of pure reptation and why contour-length fluctuations shift the viscosity exponent from $3$ to $3.4$.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate tube diameter $a = b\sqrt{N_e}$, primitive-path contour length $L_{\mathrm{tube}} = Z a$, the Fetters $4/5$ versus Ferry $1$ plateau modulus conventions $G_N^0 = \frac{4}{5}\rho R T / M_e$, the four-timescale hierarchy $\tau_0 \ll \tau_e \ll \tau_R = Z^2\tau_e \ll \tau_{\mathrm{rep}} = 3 Z^3\tau_e$, the 1D absorbing-boundary Doi–Edwards survival series $\psi(t)$, the universal steady-state compliance product $G_N^0 J_e^0 = 6/5$, and the $M^1 \to M^3$ versus empirical $M^{3.4}$ viscosity crossover.
# - **Algorithmic:** Implement a fast vectorized 1D absorbing-boundary Brownian first-passage solver on $[0, L_{\mathrm{tube}}]$ with intra-step Wiener-bridge boundary crossing detection in NumPy.
# - **Verification:** Verify simulated tube survival $\psi(t)$ against `polyphys.dynamics.reptation_modulus` across three decades of decay and confirm analytical viscosity and compliance integrals (**Tier 1 — Independent Numerical Verification**).
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider a monodisperse linear polymer melt of mass density $\rho$, temperature $T$, Kuhn segment length $b$, Kuhn molar mass $M_K$, and Kuhn monomer friction $\zeta$. Each chain of molar mass $M$ contains $N = M / M_K$ Kuhn segments, while an **entanglement strand** of molar mass $M_e$ contains $N_e = M_e / M_K$ Kuhn segments.
#
# ### Topological Tube Geometry and Fetters versus Ferry Plateau Modulus
#
# Lateral chain excursions smaller than the Gaussian size of an entanglement strand encounter essentially unconstrained melt neighbors, whereas larger transverse excursions are blocked by surrounding backbones. The confining **tube diameter** $a$, number of entanglements per chain $Z$, and coarse-grained **primitive-path contour length** $L_{\mathrm{tube}}$ follow from ideal-chain statistics on the scale $N_e$:
#
# $$a = b\sqrt{N_e}, \qquad Z = \frac{N}{N_e} = \frac{M}{M_e}, \qquad L_{\mathrm{tube}} = Z a = \frac{N b}{\sqrt{N_e}}. \tag{11.1}$$
#
# Because the primitive path itself executes a random walk of $Z$ steps of length $a$, its mean-square end-to-end span $Z a^2 = (N / N_e)(b^2 N_e) = N b^2$ preserves the unperturbed coil size $R_0^2$.
#
# On intermediate timescales where chain ends have not yet vacated the tube, entanglements act as a temporary network of strand molar mass $M_e$. Whereas Ferry's older convention writes $G_N^0 = \rho R T / M_e^{\mathrm{Ferry}}$ with prefactor $1$, Doi and Edwards showed that rapid 1D Rouse equilibration of chain contour length along the deformed tube releases $1/5$ of the affine step-strain stress prior to reptation, yielding the **Fetters–Doi–Edwards plateau modulus** (Fetters et al. 1994; Rubinstein and Colby 2003):
#
# $$G_N^0 = \frac{4}{5}\frac{\rho R T}{M_e}. \tag{11.2}$$
#
# All database values of `entanglement_mass` in `polyphys.polymers` use Eq. (11.2), matching `dynamics.plateau_modulus(..., factor=0.8)`. Mixing Ferry's prefactor $1$ with Fetters' $M_e$ values introduces a systematic $25\%$ offset.
#
# ### Four-Timescale Hierarchy of an Entangled Chain
#
# For a well-entangled melt with $Z = N / N_e \gg 1$, thermal motion unfolds across four separated characteristic times built from the Kuhn monomer relaxation time $\tau_0 = \zeta b^2 / (3\pi^2 k_B T)$:
# 1. **Entanglement onset time $\tau_e$:** An unconstrained Rouse subchain of $N_e$ monomers reaches transverse displacement $a = b\sqrt{N_e}$ at its own Rouse time, $\tau_e = \tau_0 N_e^2$.
# 2. **Rouse contour-retraction time $\tau_R$:** Longitudinal tension fluctuations along all $N$ monomers equilibrate in 1D along the tube at the whole-chain Rouse time, $\tau_R = \tau_0 N^2 = Z^2\tau_e$.
# 3. **Reptation disengagement time $\tau_{\mathrm{rep}}$:** Beyond $\tau_R$, the primitive chain diffuses curvilinearily along its 1D tube contour of length $L_{\mathrm{tube}} = Z a$ with Rouse curvilinear diffusivity $D_c = k_B T / (N\zeta)$. Escaping a distance $L_{\mathrm{tube}}$ sets the longest relaxation time $\tau_{\mathrm{rep}} = L_{\mathrm{tube}}^2 / (\pi^2 D_c)$:
#
# $$\tau_e = \tau_0 N_e^2, \qquad \tau_R = Z^2\tau_e, \qquad \tau_{\mathrm{rep}} = \frac{L_{\mathrm{tube}}^2}{\pi^2 D_c} = 3\tau_0\frac{N^3}{N_e} = 3 Z\tau_R = 3 Z^3\tau_e. \tag{11.3}$$
#
# During one disengagement time $\tau_{\mathrm{rep}}$, the chain's center of mass moves in 3D space by one coil size $R_0 = b\sqrt{N}$, yielding reptation self-diffusivity $D_{\mathrm{rep}} = k_B T N_e / (3\zeta N^2) \propto M^{-2}$.
#
# ### 1D Absorbing-Boundary Tube Survival and Doi–Edwards Odd-Mode Series
#
# Apply a small step shear strain at $t = 0$. Initial tube segments parameterized by curvilinear coordinate $s \in (0, L_{\mathrm{tube}})$ carry oriented stress $G_N^0$. Whenever either chain end diffuses past coordinate $s$, that tube segment is destroyed and replaced at the advancing chain end by an unstrained isotropic segment. In the reference frame of the chain, each original segment coordinate $s(t) = s_0 - \Delta s_{\mathrm{curv}}(t)$ executes 1D Brownian motion with diffusivity $D_c$ and **absorbing boundaries** at $s = 0$ and $s = L_{\mathrm{tube}}$.
#
# The survival probability density $p(s, t)$ of segment $s$ therefore satisfies the 1D diffusion PDE
#
# $$\frac{\partial p}{\partial t} = D_c\frac{\partial^2 p}{\partial s^2}, \qquad p(s, 0) = 1\ \text{on}\ (0, L_{\mathrm{tube}}), \qquad p(0, t) = p(L_{\mathrm{tube}}, t) = 0. \tag{11.4}$$
#
# Expanding $p(s, 0) = 1 = \sum_{p\ \mathrm{odd}} \frac{4}{p\pi}\sin(p\pi s / L_{\mathrm{tube}})$ in the Dirichlet eigenmodes (even sine modes integrate to zero and vanish by symmetry) and averaging $p(s, t)$ over $s \in [0, L_{\mathrm{tube}}]$ gives the **Doi–Edwards tube survival fraction** $\psi(t)$ and stress relaxation modulus $G(t)$:
#
# $$\psi(t) = \frac{1}{L_{\mathrm{tube}}}\int_0^{L_{\mathrm{tube}}} p(s, t)\ ds = \frac{8}{\pi^2}\sum_{p = 1, 3, 5, \dots} \frac{1}{p^2}\exp\left(-\frac{p^2 t}{\tau_{\mathrm{rep}}}\right), \qquad G(t) = G_N^0\psi(t). \tag{11.5}$$
#
# ### Zero-Shear Viscosity, Steady Compliance $G_N^0 J_e^0 = 6/5$, and the $M^{3.4}$ Law
#
# Integrating Eq. (11.5) over $t \in [0, \infty)$ using the exact Euler sums $\sum_{p\ \mathrm{odd}} p^{-4} = \pi^4 / 96$ and $\sum_{p\ \mathrm{odd}} p^{-6} = \pi^6 / 960$ yields closed-form predictions for the pure-reptation zero-shear viscosity $\eta_0$ and steady-state recoverable shear compliance $J_e^0$:
#
# $$\eta_0 = \int_0^{\infty} G(t)\ dt = G_N^0\tau_{\mathrm{rep}}\frac{8}{\pi^2}\left(\frac{\pi^4}{96}\right) = \frac{\pi^2}{12}G_N^0\tau_{\mathrm{rep}} \propto M^3, \tag{11.6}$$
#
# $$J_e^0 = \frac{1}{\eta_0^2}\int_0^{\infty} t G(t)\ dt = \frac{G_N^0\tau_{\mathrm{rep}}^2 (8 / \pi^2)(\pi^6 / 960)}{(\pi^2 / 12)^2 (G_N^0)^2\tau_{\mathrm{rep}}^2} = \frac{6}{5 G_N^0} \implies G_N^0 J_e^0 = \frac{6}{5} = 1.2. \tag{11.7}$$
#
# Experimentally, monodisperse linear polymer melts cross over near $M_c \approx 2 M_e$ from unentangled Rouse scaling $\eta_0 \propto M^1$ to an empirical power law $\eta_0 \propto M^{3.4}$ rather than pure reptation's $M^3$ across $1 < M / M_c \lesssim 100$ (Berry and Fox 1968). The steeper apparent slope arises primarily from **contour-length fluctuations** (Doi 1981): rapid Rouse breathing of chain ends vacates a fractional outer boundary layer $\Delta L / L_{\mathrm{tube}} \sim Z^{-1/2}$ without full curvilinear diffusion, depressing $\eta_0$ strongly at moderate $Z$ (reinforced by surrounding **constraint release**) and approaching the asymptotic $M^3$ law only at $Z \gtrsim 10^3$.
#
# | Symbol | Physical Meaning | SI Unit |
# | :--- | :--- | :--- |
# | $M_e$, $N_e = M_e / M_K$, $Z = M / M_e$ | Entanglement molar mass, entanglement strand segments, entanglements per chain | $\mathrm{kg\ mol^{-1}}$ or $\mathrm{g\ mol^{-1}}$, $\text{—}$, $\text{—}$ |
# | $a = b\sqrt{N_e}$, $L_{\mathrm{tube}} = Z a$ | Topological tube diameter and primitive-path contour length | $\mathrm{nm}$, $\mathrm{nm}$ |
# | $G_N^0 = \frac{4}{5}\rho R T / M_e$ | Fetters–Doi–Edwards rubbery plateau modulus | $\mathrm{Pa}$ |
# | $\tau_0$, $\tau_e$, $\tau_R$, $\tau_{\mathrm{rep}}$ | Monomer, entanglement, Rouse retraction, and reptation disengagement times | $\mathrm{s}$ |
# | $D_c = k_B T / (N\zeta)$, $D_{\mathrm{rep}}$ | 1D curvilinear tube diffusivity and 3D reptation self-diffusivity | $\mathrm{m^2\ s^{-1}}$ |
# | $\psi(t)$, $\eta_0$, $J_e^0$ | Unvacated tube survival fraction, zero-shear viscosity, recoverable compliance | $\text{—}$, $\mathrm{Pa\ s}$, $\mathrm{Pa^{-1}}$ |
#
# ## 3. Inside the Algorithm
#
# To verify Eq. (11.5) independently by stochastic simulation without truncating Fourier modes, we solve the first-passage problem of Eq. (11.4) directly in dimensionless coordinates $\tilde{s} = s / L_{\mathrm{tube}} \in (0, 1)$ and $\tilde{t} = t / \tau_{\mathrm{rep}}$, where $\tilde{D}_c = D_c\tau_{\mathrm{rep}} / L_{\mathrm{tube}}^2 = 1 / \pi^2$:
# 1. **Stratified initial placement:** Placing `N_chains = 4000` independent walkers at midpoints $\tilde{s}_k(0) = (k + 0.5) / N_{\mathrm{chains}}$ for $k = 0, \dots, N_{\mathrm{chains}} - 1$ samples the uniform initial density $p(s, 0) = 1$ with zero $t = 0$ quadrature variance.
# 2. **Intra-step Wiener-bridge absorption check:** In naive discrete-time Euler Brownian motion $\tilde{s}_{n+1} = \tilde{s}_n + \sqrt{2\tilde{D}_c\Delta\tilde{t}}\ \eta_n$, a continuous trajectory can cross the absorbing wall $\tilde{s} = 0$ or $\tilde{s} = 1$ *inside* $(t_n, t_{n+1})$ and bounce back into $(0, 1)$ by step end, introducing an artificial survival overestimate of order $O(\sqrt{\Delta\tilde{t}})$. Conditioning a continuous 1D Wiener bridge on endpoints $\tilde{s}_n, \tilde{s}_{n+1} \in (0, 1)$ gives exact intra-step wall-hit probabilities
#
# $$P_{\mathrm{hit},0} = \exp\left(-\frac{\tilde{s}_n\tilde{s}_{n+1}}{\tilde{D}_c\Delta\tilde{t}}\right), \qquad P_{\mathrm{hit},1} = \exp\left(-\frac{(1 - \tilde{s}_n)(1 - \tilde{s}_{n+1})}{\tilde{D}_c\Delta\tilde{t}}\right). \tag{11.8}$$
#
# Marking a surviving walker absorbed whenever $\tilde{s}_{n+1} \notin (0, 1)$ or a uniform draw falls below $P_{\mathrm{hit},0}$ or $P_{\mathrm{hit},1}$ eliminates the $O(\sqrt{\Delta\tilde{t}})$ overshoot artifact while updating only active walkers each step.
#
# > **Numerical Watch-Outs:**
# > - **Early-time singularity of $\psi(t)$:** As $t \to 0^+$, $1 - \psi(t) \sim 4[t / (\pi^3\tau_{\mathrm{rep}})]^{1/2}$ has infinite initial slope because segments within diffusive layer $\sqrt{D_c t}$ of either chain end escape immediately; truncating Eq. (11.5) to only $3$ or $5$ odd modes underpredicts $\psi(0) = 1$ because $\frac{8}{\pi^2}\sum_{k=0}^{m-1}(2k+1)^{-2} < 1$, so `dynamics.reptation_modulus` sums $200$ odd modes by default.
# > - **Naive discrete boundary overshoot:** Omitting Eq. (11.8) shifts the effective absorbing tube length from $L_{\mathrm{tube}}$ to $L_{\mathrm{tube}} + 2(0.5826)\sqrt{2 D_c\Delta t}$, biasing $\tau_{\mathrm{rep}}$ upward by several percent at coarse $\Delta t$.

# %%
from polyphys import POLYMERS, constants, dynamics


def simulate_tube_survival_mc(
    n_chains: int = 4000,
    t_end_norm: float = 3.2,
    dt_norm: float = 0.002,
    seed: int = 2026,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized 1D absorbing-boundary Brownian first-passage solver on (0, 1) with Wiener-bridge test."""
    rng = np.random.default_rng(seed)
    d_tilde = 1.0 / (np.pi**2)
    n_steps = int(round(t_end_norm / dt_norm))
    t_grid = np.arange(n_steps + 1, dtype=float) * dt_norm
    psi_mc = np.empty(n_steps + 1, dtype=float)
    psi_mc[0] = 1.0

    s_active = (np.arange(n_chains, dtype=float) + 0.5) / n_chains
    sigma_step = float(np.sqrt(2.0 * d_tilde * dt_norm))
    denom_bridge = d_tilde * dt_norm

    for step in range(1, n_steps + 1):
        if s_active.size == 0:
            psi_mc[step:] = 0.0
            break
        s_next = s_active + sigma_step * rng.standard_normal(s_active.size)
        inside = (s_next > 0.0) & (s_next < 1.0)
        s_old_in = s_active[inside]
        s_new_in = s_next[inside]

        # Exact Wiener-bridge intra-step boundary absorption check at s = 0 and s = 1
        p_hit0 = np.exp(-(s_old_in * s_new_in) / denom_bridge)
        p_hit1 = np.exp(-((1.0 - s_old_in) * (1.0 - s_new_in)) / denom_bridge)
        u_draw = rng.random(s_new_in.size)
        survived = (u_draw >= p_hit0) & (rng.random(s_new_in.size) >= p_hit1)
        s_active = s_new_in[survived]
        psi_mc[step] = s_active.size / float(n_chains)

    return t_grid, psi_mc


t_norm_mc, psi_mc = simulate_tube_survival_mc(n_chains=4000, t_end_norm=3.2, dt_norm=0.002, seed=2026)

ps = POLYMERS["PS"]
T_ps, zeta_ps, M_ref = 413.15, 1.0e-6, 2.5e5
melt_ps = dynamics.EntangledMelt(ps, molar_mass=M_ref, temperature=T_ps, zeta=zeta_ps)
assert melt_ps.tau_0 < melt_ps.tau_e < melt_ps.tau_R < melt_ps.tau_rep
assert np.isclose(melt_ps.tau_R, (melt_ps.Z**2) * melt_ps.tau_e, rtol=1.0e-12)
assert np.isclose(melt_ps.tau_rep, 3.0 * (melt_ps.Z**3) * melt_ps.tau_e, rtol=1.0e-12)

# Cross-check simulated tube survival against Doi-Edwards odd-mode series in polyphys.dynamics
psi_de_exact = np.array(
    [
        1.0 if tv == 0.0 else dynamics.reptation_modulus(float(tv) * melt_ps.tau_rep, melt_ps.plateau_modulus, melt_ps.tau_rep, n_modes=300) / melt_ps.plateau_modulus
        for tv in t_norm_mc
    ]
)
max_abs_err_psi = float(np.max(np.abs(psi_mc - psi_de_exact)))
_trapezoid = getattr(np, "trapezoid", None) or np.trapz
int_psi_mc = float(_trapezoid(psi_mc, t_norm_mc)) + float(psi_mc[-1] * 1.0)  # exponential tail exp(-t/tau_rep) integral
int_psi_exact = (np.pi**2) / 12.0

assert max_abs_err_psi < 0.022
assert abs(int_psi_mc / int_psi_exact - 1.0) < 0.025

# Verify Fetters (4/5) vs Ferry (1) plateau modulus convention
gn_fetters = dynamics.plateau_modulus(ps.density, ps.entanglement_mass, T_ps, factor=0.8)
gn_ferry = dynamics.plateau_modulus(ps.density, ps.entanglement_mass, T_ps, factor=1.0)
assert np.isclose(gn_fetters / gn_ferry, 0.8, rtol=1.0e-14)

print(
    f"PS melt at 140 degC (M = {M_ref / 1e3:.0f} kg/mol, M_e = {ps.entanglement_mass / 1e3:.1f} kg/mol, Z = {melt_ps.Z:.2f}):\n"
    f"  a = {ps.tube_diameter:.2f} nm, L_tube = {dynamics.tube_length(melt_ps.N, melt_ps.N_e, ps.kuhn_length):.1f} nm\n"
    f"  Timescales: tau_0 = {melt_ps.tau_0:.3e} s << tau_e = {melt_ps.tau_e:.3e} s << tau_R = {melt_ps.tau_R:.3e} s << tau_rep = {melt_ps.tau_rep:.3e} s\n"
    f"  G_N^0 (Fetters 4/5) = {gn_fetters / 1e6:.3f} MPa vs Ferry (factor 1) = {gn_ferry / 1e6:.3f} MPa\n"
    f"  1D Monte Carlo (4000 chains): max |psi_MC - psi_DE| = {max_abs_err_psi:.4f}, "
    f"integral psi dt / tau_rep = {int_psi_mc:.4f} (exact pi^2/12 = {int_psi_exact:.4f})"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 11.1(a) compares our 4000-walker 1D absorbing-boundary Brownian first-passage simulation on $[0, L_{\mathrm{tube}}]$ directly against the analytical Doi–Edwards odd-mode series Eq. (11.5) (`dynamics.reptation_modulus`) and its single-mode terminal asymptote $(8 / \pi^2)e^{-t / \tau_{\mathrm{rep}}}$. Figure 11.1(b) maps zero-shear melt viscosity $\eta_0(M)$ across nearly three decades of molar mass for polystyrene at $413.15\ \mathrm{K}$, contrasting the unentangled Rouse slope $M^1$ below $M_c = 2 M_e$, pure Doi–Edwards reptation $\eta_0 \propto M^3$ (`EntangledMelt.viscosity`), and the continuous empirical contour-length-fluctuation crossover $\eta_0 \propto M^{3.4}$ (`dynamics.viscosity_molar_mass_scaling`).

# %%
m_grid = np.geomspace(3.0e3, 1.2e6, 180)
mc_ps = 2.0 * ps.entanglement_mass


def eta_rouse_ps(m_val: float) -> float:
    n_k = ps.kuhn_segments(m_val)
    nu_c = (ps.density * 1.0e3) * constants.N_A / (m_val * 1.0e-3)
    t_r = dynamics.rouse_time(n_k, ps.kuhn_length, zeta_ps, T_ps)
    return dynamics.rouse_viscosity(nu_c, T_ps, t_r)


eta_c_ps = eta_rouse_ps(mc_ps)
eta_rouse_curve = np.array([eta_rouse_ps(float(mv)) for mv in m_grid])
eta_emp_34 = np.array([dynamics.viscosity_molar_mass_scaling(float(mv), mc_ps, eta_c_ps, exponent=3.4) for mv in m_grid])
m_ent = m_grid[m_grid >= mc_ps]
eta_de_30 = np.array([dynamics.EntangledMelt(ps, float(mv), T_ps, zeta_ps).viscosity for mv in m_ent])

# Verify exact scaling slopes above M_c
slope_de = float(np.polyfit(np.log(m_ent), np.log(eta_de_30), 1)[0])
slope_34 = float(np.polyfit(np.log(m_ent), np.log(eta_emp_34[m_grid >= mc_ps]), 1)[0])
assert np.isclose(slope_de, 3.0, rtol=1.0e-12) and np.isclose(slope_34, 3.4, rtol=1.0e-12)

fig, axes = figure(1, 2)

axes[0].semilogy(t_norm_mc, psi_de_exact, "-", color=COLORS["cobalt"], lw=1.85, label=r"Doi-Edwards Eq. (11.5)")
mc_idx = np.linspace(0, t_norm_mc.size - 1, 17, dtype=int)
axes[0].semilogy(
    t_norm_mc[mc_idx],
    psi_mc[mc_idx],
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label="1D tube MC (4000 chains)",
)
axes[0].semilogy(
    t_norm_mc,
    (8.0 / (np.pi**2)) * np.exp(-t_norm_mc),
    "--",
    color=COLORS["indigo"],
    lw=1.4,
    label=r"$(8/\pi^2)e^{-t/\tau_{\mathrm{rep}}}$",
)
axes[0].set(
    xlabel=r"normalized time $t / \tau_{\mathrm{rep}}$",
    ylabel=r"tube survival $\psi(t) = G(t) / G_N^0$",
    xlim=(0.0, 3.2),
    ylim=(2.5e-2, 1.15),
)
axes[0].legend(loc="upper right", fontsize=6.9)
panel_label(axes[0], "(a)", x=0.04, y=0.22)

axes[1].axvspan(m_grid.min(), mc_ps, color=COLORS["ice"], alpha=0.50, zorder=0)
axes[1].axvspan(mc_ps, m_grid.max(), color=COLORS["peach"], alpha=0.42, zorder=0)
axes[1].axvline(mc_ps, color="#666666", ls=":", lw=1.0)
axes[1].loglog(m_ent, eta_de_30, "--", color=COLORS["cobalt"], lw=1.7, label=r"pure reptation, $M^3$")
axes[1].loglog(m_grid, eta_emp_34, "-", color=COLORS["crimson"], lw=1.85, label=r"empirical CLF law, $M^{3.4}$")
axes[1].loglog(
    m_grid[m_grid > mc_ps],
    eta_rouse_curve[m_grid > mc_ps],
    ":",
    color="#777777",
    lw=1.25,
    label=r"extrapolated Rouse, $M^1$",
)
slope_triangle(axes[1], 5.2e3, 4.5e1, 1.0, width_decades=0.42, above=False, label=r"$M^1$")
slope_triangle(axes[1], 1.8e5, 2.0e5, 3.4, width_decades=0.32, above=False, label=r"$M^{3.4}$")
axes[1].annotate(
    r"$M_c = 2 M_e$",
    xy=(mc_ps, eta_c_ps),
    xytext=(4.0e3, 4.0e4),
    fontsize=7.4,
    color=COLORS["indigo"],
    arrowprops={"arrowstyle": "->", "color": COLORS["indigo"], "lw": 0.85},
)
axes[1].set(
    xlabel=r"molar mass $M$ (g/mol)",
    ylabel=r"zero-shear viscosity $\eta_0$ (Pa s)",
    xlim=(m_grid.min(), m_grid.max()),
    ylim=(6.0, 2.5e8),
)
axes[1].legend(loc="lower right", fontsize=6.7)
panel_label(axes[1], "(b)", x=0.04, y=0.94)

show_figure(fig, "11_tube_survival_and_viscosity")

# %% [markdown]
# **Figure 11.1.** (a) Normalized tube survival fraction $\psi(t) = G(t) / G_N^0$ comparing 4000-walker 1D absorbing-boundary Brownian first-passage Monte Carlo on $[0, L_{\mathrm{tube}}]$ (open crimson circles) against the exact Doi–Edwards odd-mode sum Eq. (11.5) (solid cobalt) and its fundamental $p = 1$ terminal exponential $(8 / \pi^2)e^{-t / \tau_{\mathrm{rep}}}$ (dashed indigo). (b) Zero-shear viscosity $\eta_0(M)$ of polystyrene at $T = 413.15\ \mathrm{K}$ with $\zeta = 10^{-6}\ \mathrm{kg\ s^{-1}}$ and $M_e = 13.3\ \mathrm{kg\ mol^{-1}}$, comparing unentangled Rouse scaling $M^1$ below $M_c = 2 M_e$ (shaded ice) against pure Doi–Edwards reptation $M^3$ and the empirical contour-length-fluctuation crossover $M^{3.4}$ above $M_c$ (shaded peach).
#
# ### How to Read Figure 11.1
# - **Verification Tiers:** Panel (a) and the analytical Rouse $M^1$ and pure-reptation $M^3$ curves in Panel (b) represent **Tier 1 — Independent Numerical Verification**, validating stochastic Wiener-bridge first-passage sampling against the exact Dirichlet diffusion series Eq. (11.5). The solid crimson $M^{3.4}$ curve above $M_c$ in Panel (b) evaluates `dynamics.viscosity_molar_mass_scaling`, an empirical scaling representation (**Tier 3 — Literature Data & Fitted Interpolants**) anchored continuously to $\eta_{\mathrm{Rouse}}(M_c)$.
# - **Figure 11.1(a):** At $t / \tau_{\mathrm{rep}} < 0.3$, higher odd modes $(p = 3, 5, \dots)$ lift $\psi(t)$ above the single-mode intercept $8 / \pi^2 \approx 0.8106$ to $\psi(0) = 1$ with a steep initial drop from rapid chain-end tube vacation; for $t / \tau_{\mathrm{rep}} \gtrsim 0.5$, only the slowest $p = 1$ mode survives and the semilogy curve becomes a straight line of slope $-1$.
# - **Figure 11.1(b):** Notice that pure reptation (`EntangledMelt.viscosity`, dashed cobalt) lies *above* the empirical $M^{3.4}$ curve throughout moderate entanglement numbers $Z \in [2, 60]$: neglecting contour-length fluctuations overpredicts tube lifetime at moderate $Z$, which is precisely why $\eta_0$ climbs faster than $M^3$ as $Z^{-1/2}$ end-breathing corrections fade with increasing chain length.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Connecting tube geometry to macroscopic viscoelasticity resolves two classic questions in melt rheology:
# - **Why $G_N^0$ is independent of total chain molar mass $M$:** Once $M \gg M_e$, the rubbery plateau modulus $G_N^0 = \frac{4}{5}\rho R T / M_e$ depends solely on the local spacing $M_e$ between topological constraints, not on overall chain length $M$; increasing $M$ leaves the height of the plateau unchanged while extending its duration $\tau_{\mathrm{rep}} \propto M^3$ exponentially on a log-time axis.
# - **Narrow relaxation spectrum of monodisperse entangled melts:** Unlike unentangled Rouse chains whose mode weights are uniform across $p = 1, \dots, N - 1$, Doi–Edwards tube relaxation concentrates $8 / \pi^2 \approx 81.1\%$ of the entire plateau stress into the single fundamental $p = 1$ mode, producing the low dimensionless steady-state compliance $G_N^0 J_e^0 = 6/5 = 1.2$ (polydispersity broadens terminal relaxation and raises $G_N^0 J_e^0$ substantially).
#
# > **Self-Check Question 1:** Why does a chain of $N$ segments confined to a tube have curvilinear diffusivity $D_c = k_B T / (N\zeta) \propto M^{-1}$, yet its 3D center-of-mass self-diffusivity scales much more strongly with molar mass as $D_{\mathrm{rep}} \propto M^{-2}$?
# >
# > *Answer:* Along the 1D tube contour, friction acts additively on all $N$ monomers, so curvilinear displacement over $\tau_{\mathrm{rep}}$ covers the full contour length $L_{\mathrm{tube}} = Z a \propto N$, giving $D_c \sim L_{\mathrm{tube}}^2 / \tau_{\mathrm{rep}} \propto N^2 / N^3 = N^{-1}$. In 3D Euclidean space, however, that tube of length $L_{\mathrm{tube}} \propto N$ is coiled into a Gaussian random walk of end-to-end span $R_0 = b\sqrt{N} \propto N^{1/2}$. Moving curvilinearily by $L_{\mathrm{tube}}$ advances the chain's 3D center of mass by only $R_0 \ll L_{\mathrm{tube}}$, reducing 3D diffusivity by $(R_0 / L_{\mathrm{tube}})^2 = Z^{-1} \propto N^{-1}$ to $D_{\mathrm{rep}} \sim R_0^2 / \tau_{\mathrm{rep}} \propto N / N^3 = N^{-2}$.
#
# > **Self-Check Question 2:** If a polymer melt's weight-average molar mass $M$ is doubled deep in the entangled regime $(M \gg M_c)$, by what factor does its zero-shear viscosity $\eta_0$ increase under pure reptation $(M^3)$ versus empirical melt scaling $(M^{3.4})$?
# >
# > *Answer:* Under pure reptation, doubling $M$ increases $\eta_0$ by $2^3 = 8.0$; under the empirical $M^{3.4}$ law incorporating contour-length fluctuations, doubling $M$ increases $\eta_0$ by $2^{3.4} \approx 10.56$ — more than an order-of-magnitude jump in processing pressure drop at fixed extrusion throughput.
#
# ## 6. Exercises
#
# 1. **Verify:** Evaluate $\eta_0 = \int_0^{\infty} G(t)\ dt$ and $J_e^0 = \eta_0^{-2}\int_0^{\infty} t G(t)\ dt$ by composite trapezoidal quadrature of `dynamics.reptation_modulus` on a log-spaced grid spanning $[10^{-6}\tau_{\mathrm{rep}}, 25\tau_{\mathrm{rep}}]$ for polystyrene at $M = 250\ \mathrm{kg\ mol^{-1}}$ and $T = 413.15\ \mathrm{K}$. Confirm agreement with `dynamics.reptation_viscosity` giving $\frac{\pi^2}{12}G_N^0\tau_{\mathrm{rep}}$ and the universal Doi–Edwards compliance product $G_N^0 J_e^0 = 6/5 = 1.2$ to relative error below $10^{-4}$.
# 2. **Diagnose:** Across all nine entangled polymers in `polyphys.POLYMERS`, compute $G_N^0$ at $T = 413.15\ \mathrm{K}$ under both Fetters (`factor=0.8`) and Ferry (`factor=1.0`) conventions, and prove that inverting a measured $G_N^0$ with `entanglement_mass_from_plateau(..., factor=1.0)` overestimates $M_e$ by $25\%$ and underestimates $Z$ and $\tau_{\mathrm{rep}}$ by $20\%$. In addition, tabulate the dimensionless tube-diameter-to-packing-length ratio $a / p$ (`polymer.tube_diameter / polymer.packing_length`) across the database to verify Fetters' universal packing correlation $a / p \approx 17$ to $24$.
# 3. **Extend:** Formulate and plot the continuous four-regime piecewise power-law monomer mean-square displacement $g_1(t) / a^2$ across $(\tau_0, \tau_e, \tau_R, \tau_{\mathrm{rep}})$ for an entangled chain with $N_e = 25$ and $Z = 20$ $(N = 500)$, demonstrating the exponent sequence $t^{1/2}$ for $\tau_0 < t < \tau_e$ (3D Rouse), $t^{1/4}$ for $\tau_e \le t < \tau_R$ (1D Rouse along a Gaussian random-walk tube), $t^{1/2}$ for $\tau_R \le t < \tau_{\mathrm{rep}}$ (curvilinear Fickian diffusion along a Gaussian tube), and $t^1$ for $t \ge \tau_{\mathrm{rep}}$ (3D Fickian reptation).
#
# [Executed worked solutions](../../solutions/part3_networks_dynamics/11_entanglements_and_tube_reptation_solutions.ipynb) · [Notation](../../docs/notation.md)
