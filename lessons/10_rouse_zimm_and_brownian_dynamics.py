# %% [markdown]
# # 10 · Unentangled Dynamics: Rouse Modes, Brownian Simulation, and Zimm Hydrodynamics
#
# **Track:** Part III — Networks, Chain Dynamics & Viscoelastic Rheology
#
# **Companion Reference:** Rubinstein and Colby (2003), Ch. 8; Doi and Edwards (1986), Ch. 4
#
# **Prerequisites:** Chapters 02, 06, and 09 (Gaussian chain statistics, dilute-solution coils, entropic spring elasticity), symmetric matrix eigendecomposition, Euler–Maruyama stochastic integration
#
# **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Static chain conformations determine equilibrium coil size $R_0 = b\sqrt{N}$ and rubber modulus $G = \nu_s k_B T$, yet processing and characterization depend equally on how rapidly a chain explores those conformations under thermal agitation. In a short-chain polymer melt below the entanglement threshold $N < N_e$, surrounding chains screen long-range solvent backflow, so each Kuhn segment experiences local viscous drag $\zeta$ proportional to velocity (**Rouse 1953**). In a dilute solution of viscosity $\eta_s$, by contrast, a moving monomer sets up a long-range Oseen velocity field decaying as $1/r$ that drags interior solvent and distant segments along coherently (**Zimm 1956**).
#
# Because harmonic Gaussian springs couple nearest-neighbor beads linearly, transforming bead coordinates into orthogonal cosine normal modes decouples the $3 N$ coupled Langevin equations into $N$ independent relaxation channels. Comparing those analytical mode sums directly against vectorized **Euler–Maruyama Brownian dynamics** reveals why a tagged monomer moves subdiffusively as $t^{1/2}$ on intermediate timescales while distinguishing free-draining Rouse rheology where $G', G'' \propto \omega^{1/2}$ from hydrodynamically coupled Zimm rheology where $G', G'' \propto \omega^{2/3}$.
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate the $N$-bead Rouse Langevin system and its tridiagonal connectivity eigenvalues $\lambda_p = 4\sin^2(p\pi / (2 N))$, derive center-of-mass diffusivity $D_R = k_B T / (N\zeta)$, Rouse relaxation time $\tau_R = \zeta N^2 b^2 / (3\pi^2 k_B T)$, odd-mode end-to-end autocorrelation, and the exact discrete monomer MSD crossovers $t^1 \to t^{1/2} \to t^1$, and contrast free-draining Rouse scaling against Zimm hydrodynamic pre-averaging where $\tau_Z \sim \eta_s R^3 / (k_B T)$ and $G', G'' \propto \omega^{2/3}$.
# - **Algorithmic:** Integrate vectorized multi-chain overdamped Rouse Brownian dynamics via the Euler–Maruyama scheme in NumPy and extract time-origin-averaged vector autocorrelations via fast Fourier transforms.
# - **Verification:** Cross-check simulated equilibrium dimensions, center-of-mass Einstein diffusion, end-to-end autocorrelation, and monomer subdiffusion against exact discrete and continuum analytical mode sums in `polyphys.dynamics` (**Tier 1 — Independent Numerical Verification**).
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Model an unentangled flexible polymer as $N$ beads at positions $\mathbf{r}_0(t), \dots, \mathbf{r}_{N-1}(t)$ joined sequentially by $N - 1$ harmonic entropic springs of spring constant $k = 3 k_B T / b^2$, so each bond vector $\mathbf{r}_{i+1} - \mathbf{r}_i$ has equilibrium variance $b^2$ and the full chain has equilibrium mean-square end-to-end distance $\langle R^2\rangle_{\mathrm{disc}} = (N - 1) b^2 \approx N b^2$ for $N \gg 1$.
#
# ### Bead–Spring Langevin Dynamics and Connectivity Eigenmodes
#
# Neglecting inertia on diffusive timescales and assuming free-draining local friction $\zeta$ per bead, force balance on bead $i \in \{0, \dots, N - 1\}$ reads
#
# $$\zeta\frac{d\mathbf{r}_i}{dt} = -k\sum_{j=0}^{N-1} A_{ij}\mathbf{r}_j + \boldsymbol{\xi}_i(t), \qquad \left\langle\boldsymbol{\xi}_i(t)\otimes\boldsymbol{\xi}_j(t')\right\rangle = 2\zeta k_B T\delta_{ij}\mathbf{I}\delta(t - t'), \tag{10.1}$$
#
# where the fluctuation–dissipation theorem fixes the Gaussian white-noise covariance $2\zeta k_B T$ so the stationary distribution is Boltzmann, and $\mathbf{A}$ is the symmetric positive-semidefinite $N \times N$ **Rouse connectivity matrix** with interior stencil $(-1, 2, -1)$ and free-end rows $(1, -1, 0, \dots)$ at $i = 0$ and $(\dots, 0, -1, 1)$ at $i = N - 1$.
#
# Diagonalizing $\mathbf{A}$ with the discrete cosine basis $Q_{i0} = N^{-1/2}$ and $Q_{ip} = \sqrt{2/N}\cos\left[p\pi(i + 1/2)/N\right]$ for $p = 1, \dots, N - 1$ yields the exact discrete spectrum
#
# $$\lambda_p = 4\sin^2\left(\frac{p\pi}{2 N}\right) \approx \left(\frac{p\pi}{N}\right)^2 \qquad (p = 0, 1, \dots, N - 1,\ \ p \ll N). \tag{10.2}$$
#
# ### Center-of-Mass Diffusion, Rouse Spectrum, and End-to-End Relaxation
#
# Because every row of $\mathbf{A}$ sums to zero, $\lambda_0 = 0$ corresponds to rigid translation of the center of mass $\mathbf{r}_{\mathrm{com}}(t) = \frac{1}{N}\sum_{i=0}^{N-1}\mathbf{r}_i(t)$. Summing Eq. (10.1) over $i$ cancels all internal spring forces and averages $N$ independent thermal kicks, yielding Einstein diffusion with total friction $N\zeta$:
#
# $$D_R = \frac{k_B T}{N\zeta}, \qquad g_{\mathrm{com}}(t) = \left\langle\lvert\mathbf{r}_{\mathrm{com}}(t) - \mathbf{r}_{\mathrm{com}}(0)\rvert^2\right\rangle = 6 D_R t. \tag{10.3}$$
#
# Each internal Rouse coordinate $\mathbf{X}_p(t) = \frac{1}{N}\sum_{i=0}^{N-1}\cos\left[p\pi(i + 1/2)/N\right]\mathbf{r}_i(t)$ for $p \ge 1$ obeys an independent Ornstein–Uhlenbeck process with discrete relaxation time $\tau_{p,\mathrm{disc}} = \zeta / (k\lambda_p)$. Taking the continuum limit $p \ll N$ where $\lambda_p \to (p\pi / N)^2$ and substituting $k = 3 k_B T / b^2$ defines the longest internal relaxation time — the **Rouse time** $\tau_R$ — and monomer time $\tau_0$:
#
# $$\tau_R = \frac{\zeta N^2 b^2}{3\pi^2 k_B T} = \tau_0 N^2, \qquad \tau_0 = \frac{\zeta b^2}{3\pi^2 k_B T}, \qquad \tau_p = \frac{\tau_R}{p^2}. \tag{10.4}$$
#
# Expanding the end-to-end vector $\mathbf{R}(t) = \mathbf{r}_{N-1}(t) - \mathbf{r}_0(t)$ in normal modes eliminates all symmetric even-$p$ modes because $\cos[p\pi(N - 1/2)/N] - \cos[p\pi/(2 N)] = 0$ for even $p$. In the continuum limit where $\sum_{p\ \mathrm{odd}} p^{-2} = \pi^2 / 8$, the normalized end-to-end vector autocorrelation is dominated by $p = 1$:
#
# $$C_R(t) = \frac{\langle\mathbf{R}(t)\cdot\mathbf{R}(0)\rangle}{\langle R^2\rangle} = \frac{8}{\pi^2}\sum_{p = 1, 3, 5, \dots} \frac{1}{p^2}\exp\left(-\frac{p^2 t}{\tau_R}\right). \tag{10.5}$$
#
# ### Monomer Subdiffusion $t^{1/2}$ from Coherent Mode Drag
#
# Averaging the single-bead mean-square displacement $g_1(t) = \frac{1}{N}\sum_{i=0}^{N-1}\langle\lvert\mathbf{r}_i(t) - \mathbf{r}_i(0)\rvert^2\rangle$ over all $N$ beads applies basis orthogonality $\sum_i Q_{ip} Q_{iq} = \delta_{pq}$ and mode equipartition $\langle\lvert\tilde{\mathbf{q}}_p\rvert^2\rangle = 3 k_B T / (k\lambda_p) = b^2 / \lambda_p$ to give the exact discrete $N$-bead monomer MSD:
#
# $$g_{1,\mathrm{disc}}(t) = 6 D_R t + \frac{2 b^2}{N}\sum_{p=1}^{N-1} \frac{1 - \exp\left(-3 k_B T\lambda_p t / (\zeta b^2)\right)}{\lambda_p}. \tag{10.6}$$
#
# Equation (10.6) bridges three distinct physical scaling regimes:
# 1. **Early free-bead diffusion at $t \ll \tau_0$:** Linearizing $1 - e^{-\alpha\lambda_p t} \approx \alpha\lambda_p t$ cancels $\lambda_p$ across all $N - 1$ modes, yielding $g_{1,\mathrm{disc}}(t) \approx 6(k_B T / \zeta)t \propto t^1$.
# 2. **Intermediate subdiffusion at $\tau_0 \ll t \ll \tau_R$:** Modes with $\tau_p < t$, corresponding to subchains of $g(t) \sim (t / \tau_0)^{1/2}$ monomers, have equilibrated and move coherently with friction $g(t)\zeta$, converting the continuum mode sum into a Gaussian integral:
#
# $$g_1(t) \approx \left(\frac{12 k_B T b^2 t}{\pi\zeta}\right)^{1/2} = \frac{2}{\sqrt{\pi}} b^2\left(\frac{t}{\pi^2\tau_0}\right)^{1/2} \propto t^{1/2} \qquad (\tau_0 \ll t \ll \tau_R). \tag{10.7}$$
#
# 3. **Terminal chain diffusion at $t \gg \tau_R$:** Internal modes saturate at $2 R_{g,\mathrm{disc}}^2 = \frac{N^2 - 1}{3 N}b^2$, so $g_{1,\mathrm{disc}}(t) \to 6 D_R t + 2 R_{g,\mathrm{disc}}^2 \propto t^1$.
#
# ### Zimm Hydrodynamic Coupling and High-Frequency Dynamic Moduli
#
# In a dilute solution of solvent viscosity $\eta_s$, hydrodynamic disturbances couple beads at separation $r_{ij}$ via the Oseen mobility $\mathbf{H}_{ij} \propto (\eta_s r_{ij})^{-1}$. Pre-averaging $r_{ij}^{-1}$ over equilibrium coil statistics $R \sim b N^{\nu}$ (**Zimm 1956**) locks trapped interior solvent to the coil, yielding Stokes-like diffusivity, Zimm time $\tau_Z$, and mode spectrum $\tau_{p,Z}$:
#
# $$D_Z = 0.196\frac{k_B T}{\eta_s R}\quad (\Theta\text{ solvent}), \qquad \tau_Z = \frac{\eta_s R^3}{\sqrt{3\pi}\ k_B T}, \qquad \tau_{p,Z} = \frac{\tau_Z}{p^{3\nu}}. \tag{10.8}$$
#
# Because shear stress is quadratic in mode coordinates, each normal mode contributes $k_B T$ per chain to the relaxation modulus $G(t) = \nu_c k_B T\sum_{p=1}^{N-1} e^{-2 t / \tau_p}$ with stress relaxation time $\tau_{p,\sigma} = \tau_p / 2$. Transforming to oscillatory shear of frequency $\omega$ gives
#
# $$G'(\omega) = \nu_c k_B T\sum_{p=1}^{N-1} \frac{(\omega\tau_p / 2)^2}{1 + (\omega\tau_p / 2)^2}, \qquad G''(\omega) = \nu_c k_B T\sum_{p=1}^{N-1} \frac{\omega\tau_p / 2}{1 + (\omega\tau_p / 2)^2}. \tag{10.9}$$
#
# Across intermediate frequencies $\tau_1^{-1} \ll \omega \ll \tau_0^{-1}$, a mode spectrum $\tau_p = \tau_1 p^{-\alpha}$ produces power-law dynamic moduli $G'(\omega), G''(\omega) \propto \omega^{1/\alpha}$: free-draining Rouse chains with $\alpha = 2$ obey $G'(\omega) = G''(\omega) \propto \omega^{1/2}$ and phase angle $\delta = 45^{\circ}$, whereas $\Theta$-solvent Zimm chains with $\nu = 1/2$ and $\alpha = 3/2$ obey $G'(\omega), G''(\omega) \propto \omega^{2/3}$ with $G'' / G' = \tan(\pi / 3) = \sqrt{3}$ and $\delta = 60^{\circ}$.
#
# | Symbol | Physical Meaning | SI Unit |
# | :--- | :--- | :--- |
# | $N$, $b$, $\zeta$, $k = 3 k_B T / b^2$ | Bead count, Kuhn length, monomer friction, entropic spring stiffness | $\text{—}$, $\mathrm{m}$ or $\mathrm{nm}$, $\mathrm{kg\ s^{-1}}$, $\mathrm{N\ m^{-1}}$ |
# | $\lambda_p = 4\sin^2(p\pi/(2N))$ | Discrete Rouse connectivity matrix eigenvalues for $p = 0, \dots, N - 1$ | $\text{—}$ |
# | $D_R$, $\tau_0$, $\tau_R = \tau_0 N^2$ | Rouse center-of-mass diffusivity, monomer time, and Rouse time | $\mathrm{m^2\ s^{-1}}$, $\mathrm{s}$, $\mathrm{s}$ |
# | $g_1(t)$, $C_R(t)$ | Bead-averaged monomer MSD and normalized end-to-end vector autocorrelation | $\mathrm{m^2}$ or $\mathrm{nm^2}$, $\text{—}$ |
# | $\eta_s$, $D_Z$, $\tau_Z$ | Solvent viscosity, Zimm coil diffusivity, and Zimm longest relaxation time | $\mathrm{Pa\ s}$, $\mathrm{m^2\ s^{-1}}$, $\mathrm{s}$ |
# | $G'(\omega)$, $G''(\omega)$, $\nu_c$ | Storage modulus, loss modulus, and chain number density | $\mathrm{Pa}$, $\mathrm{Pa}$, $\mathrm{m^{-3}}$ |
#
# ## 3. Inside the Algorithm
#
# Discretizing Eq. (10.1) over time step $\Delta t$ via the **Euler–Maruyama** stochastic integrator updates an ensemble of $M$ chains of shape `(M, N, 3)` simultaneously in vectorized NumPy:
#
# $$\mathbf{r}_i(t + \Delta t) = \mathbf{r}_i(t) + \frac{k\Delta t}{\zeta}\left(\mathbf{r}_{i+1} - 2\mathbf{r}_i + \mathbf{r}_{i-1}\right) + \sqrt{\frac{2 k_B T\Delta t}{\zeta}}\ \boldsymbol{\eta}_i, \qquad \boldsymbol{\eta}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}), \tag{10.10}$$
#
# with one-sided spring differences $k(\mathbf{r}_1 - \mathbf{r}_0)$ and $-k(\mathbf{r}_{N-1} - \mathbf{r}_{N-2})$ at the two free ends. Sampling initial bond vectors directly from their exact Gaussian equilibrium distribution $\mathbf{r}_{i+1}(0) - \mathbf{r}_i(0) \sim \mathcal{N}(\mathbf{0}, (b^2 / 3)\mathbf{I})$ starts the ensemble in stationary thermal equilibrium at $t = 0$, eliminating burn-in transients. To extract $C_R(t)$ with minimal statistical variance, we average over all time origins $t_0$ along the trajectory via zero-padded real fast Fourier transforms (`np.fft.rfft`) in $O(K\log K)$ operations rather than $O(K^2)$ direct loops.
#
# > **Numerical Watch-Outs:**
# > - **Explicit stiff-spring stability bound:** The stiffest internal mode $p = N - 1$ has eigenvalue $\lambda_{N-1} < 4$ and decay rate $\gamma_{\max} = k\lambda_{N-1}/\zeta < 12 k_B T / (\zeta b^2)$. Explicit Euler requires $\gamma_{\max}\Delta t < 2$, i.e. $\Delta t < \zeta b^2 / (6 k_B T) \approx 0.1667$ in reduced units $b = k_B T = \zeta = 1$, and requires $\gamma_{\max}\Delta t \lesssim 0.2$ — corresponding to $\Delta t \le 0.015$ — to keep $O(\Delta t)$ discrete variance inflation small (quantified in Exercise 2).
# > - **Discrete $(N - 1)$ bonds versus continuum $N$:** An $N$-bead chain contains $N - 1$ springs, so its exact equilibrium end-to-end variance is $(N - 1)b^2$ and its fundamental discrete decay time $\tau_{1,\mathrm{disc}} = \zeta / [4 k\sin^2(\pi/(2N))]$ exceeds continuum $\tau_R = \zeta N^2 / (\pi^2 k)$ by factor $(\pi/(2N))^2 / \sin^2(\pi/(2N)) = 1 + O(N^{-2})$.

# %%
from polyphys import constants, dynamics, simulation


def build_rouse_matrix(n_beads: int) -> np.ndarray:
    """Construct the exact N x N free-end tridiagonal Rouse connectivity matrix A."""
    a_mat = np.zeros((n_beads, n_beads), dtype=float)
    idx = np.arange(n_beads)
    a_mat[idx, idx] = 2.0
    a_mat[0, 0] = a_mat[-1, -1] = 1.0
    a_mat[idx[:-1], idx[1:]] = -1.0
    a_mat[idx[1:], idx[:-1]] = -1.0
    return a_mat


def fft_vector_autocorrelation(vecs: np.ndarray) -> np.ndarray:
    """Time-origin and ensemble averaged <V(t0 + t) . V(t0)> / <V^2> for array (n_frames, M, 3)."""
    n_f = vecs.shape[0]
    f_hat = np.fft.rfft(vecs, n=2 * n_f, axis=0)
    power = (f_hat * np.conj(f_hat)).real
    acf = np.fft.irfft(power, n=2 * n_f, axis=0)[:n_f].sum(axis=-1).mean(axis=-1)
    acf /= (n_f - np.arange(n_f, dtype=float))
    return acf / acf[0]


# 1. Verify connectivity matrix eigenvalues against Eq. (10.2)
N_bd = 20
A_rouse = build_rouse_matrix(N_bd)
eig_num = np.linalg.eigvalsh(A_rouse)
p_idx = np.arange(N_bd, dtype=float)
eig_exact = 4.0 * (np.sin(p_idx * np.pi / (2.0 * N_bd)) ** 2)
assert np.allclose(eig_num, eig_exact, atol=1.0e-13)

# 2. Vectorized multi-chain Euler-Maruyama Rouse Brownian dynamics in reduced units (b = kT = zeta = 1, k = 3)
M_chains = 260
k_sp, zeta_red, kt_red, b_red = 3.0, 1.0, 1.0, 1.0
dt_bd = 0.01
tau_R_red = simulation.rouse_time_reduced(N_bd, k_spring=k_sp, friction=zeta_red, kT=kt_red)
n_steps = int(round(4.2 * tau_R_red / dt_bd))
rec_stride = 5

rng = np.random.default_rng(2026)
bonds0 = rng.normal(scale=np.sqrt(kt_red / k_sp), size=(M_chains, N_bd - 1, 3))
r_pos = np.concatenate([np.zeros((M_chains, 1, 3)), np.cumsum(bonds0, axis=1)], axis=1)
r_pos -= r_pos.mean(axis=1, keepdims=True)
r_init = r_pos.copy()

n_rec = n_steps // rec_stride + 1
ree_traj = np.empty((n_rec, M_chains, 3), dtype=float)
com_traj = np.empty((n_rec, M_chains, 3), dtype=float)
ree_traj[0] = r_pos[:, -1, :] - r_pos[:, 0, :]
com_traj[0] = r_pos.mean(axis=1)

msd_step_set = set(np.unique(np.geomspace(5, n_steps, 22).astype(int)).tolist())
msd_times = []
msd_mono_bd = []

noise_pref = float(np.sqrt(2.0 * kt_red * dt_bd / zeta_red))
step_pref = dt_bd * k_sp / zeta_red
forces = np.empty_like(r_pos)
noise_buf = np.empty_like(r_pos)

for step in range(1, n_steps + 1):
    diff = r_pos[:, 1:, :] - r_pos[:, :-1, :]
    forces[:, 0, :] = diff[:, 0, :]
    forces[:, 1:-1, :] = diff[:, 1:, :] - diff[:, :-1, :]
    forces[:, -1, :] = -diff[:, -1, :]
    rng.standard_normal(out=noise_buf)
    r_pos += step_pref * forces + noise_pref * noise_buf

    if step % rec_stride == 0:
        k_rec = step // rec_stride
        ree_traj[k_rec] = r_pos[:, -1, :] - r_pos[:, 0, :]
        com_traj[k_rec] = r_pos.mean(axis=1)
    if step in msd_step_set:
        msd_times.append(step * dt_bd)
        disp = r_pos - r_init
        msd_mono_bd.append(float((disp * disp).sum(axis=-1).mean()))

msd_times = np.array(msd_times)
msd_mono_bd = np.array(msd_mono_bd)
com_lags = np.unique(np.geomspace(1, int(0.55 * n_rec), 16).astype(int))
t_com_lags = com_lags * (rec_stride * dt_bd)
msd_com_bd = np.array([float(((com_traj[lg:] - com_traj[:-lg]) ** 2).sum(axis=-1).mean()) for lg in com_lags])
t_acf = np.arange(n_rec) * (rec_stride * dt_bd)
acf_bd = fft_vector_autocorrelation(ree_traj)

# Exact discrete end-to-end and monomer MSD benchmarks (mapped to polyphys.dynamics.Rouse)
# Choose T_si so K_B * T_si = 1e-18 J and zeta_si = 1.0 kg/s with b = 1.0 nm -> reduced time matches SI seconds
T_si = 1.0e-18 / constants.K_B
rouse_ref = dynamics.Rouse(N=N_bd, b=b_red, zeta=1.0, temperature=T_si)
assert np.isclose(rouse_ref.tau_R, tau_R_red, rtol=1.0e-13)
msd_mono_exact = np.array([rouse_ref.monomer_msd_discrete(float(tv)) for tv in msd_times])

p_odd = np.arange(1, N_bd, 2, dtype=float)
lam_odd = 4.0 * (np.sin(p_odd * np.pi / (2.0 * N_bd)) ** 2)
weights_odd = (np.cos(p_odd * np.pi * (N_bd - 0.5) / N_bd) - np.cos(p_odd * np.pi * 0.5 / N_bd)) ** 2 / lam_odd
weights_odd /= weights_odd.sum()
acf_disc_exact = (weights_odd[:, None] * np.exp(-k_sp * lam_odd[:, None] * t_acf[None, :] / zeta_red)).sum(axis=0)
p_cont = np.arange(1, 200, 2, dtype=float)[:, None]
acf_cont_exact = (8.0 / ((np.pi**2) * (p_cont**2)) * np.exp(-(p_cont**2) * t_acf[None, :] / tau_R_red)).sum(axis=0)

mean_r2_bd = float((ree_traj**2).sum(axis=-1).mean())
r2_disc_exact = (N_bd - 1) * (b_red**2)
d_com_bd = float(np.polyfit(t_com_lags[:10], msd_com_bd[:10], 1)[0] / 6.0)
d_com_exact = kt_red / (N_bd * zeta_red)
rel_rms_msd = float(np.sqrt(np.mean((msd_mono_bd / msd_mono_exact - 1.0) ** 2)))
mask_acf = t_acf <= 2.2 * tau_R_red
l_inf_acf = float(np.max(np.abs(acf_bd[mask_acf] - acf_disc_exact[mask_acf])))

assert abs(mean_r2_bd / r2_disc_exact - 1.0) < 0.045
assert abs(d_com_bd / d_com_exact - 1.0) < 0.05
assert rel_rms_msd < 0.045
assert l_inf_acf < 0.035

print(
    f"Vectorized Rouse BD (N = {N_bd} beads, M = {M_chains} chains, dt = {dt_bd}, tau_R = {tau_R_red:.3f}):\n"
    f"  <R^2> = {mean_r2_bd:.3f} b^2 vs exact (N - 1)b^2 = {r2_disc_exact:.3f} b^2 (continuum N b^2 = {N_bd:.1f} b^2)\n"
    f"  D_com = {d_com_bd:.5f} vs exact kT/(N*zeta) = {d_com_exact:.5f}\n"
    f"  Monomer MSD log-grid relative RMS error = {rel_rms_msd:.3e}; end-to-end ACF max error = {l_inf_acf:.3e}"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 10.1(a) compares our vectorized Euler–Maruyama Rouse Brownian dynamics ensemble directly against the analytical monomer subdiffusion sum Eq. (10.6), Einstein center-of-mass diffusion Eq. (10.3), and the odd-mode end-to-end autocorrelation series Eq. (10.5) on dimensionless time axes $t / \tau_R$. Figure 10.1(b) contrasts the dynamic storage and loss moduli $(G'(\omega), G''(\omega))$ of a long Rouse melt (`dynamics.rouse_storage_modulus`) against a $\Theta$-solvent Zimm chain (`dynamics.zimm_mode_time` at $\nu = 1/2$ scaling) across six decades of reduced frequency $\omega\tau_1$, verifying the high-frequency scaling exponents $\omega^{1/2}$ versus $\omega^{2/3}$.

# %%
n_modes_rheo = 25000
p_modes = np.arange(1, n_modes_rheo + 1, dtype=float)
omega_tau1 = np.geomspace(1.0e-2, 1.0e4, 180)

# Vectorized Rouse and Zimm theta-solvent dynamic moduli, verified against dynamics.rouse_storage_modulus
tau_sigma_rouse = 0.5 / (p_modes**2)
x_r = omega_tau1[:, None] * tau_sigma_rouse[None, :]
gp_rouse = ((x_r**2) / (1.0 + x_r**2)).sum(axis=1)
gpp_rouse = (x_r / (1.0 + x_r**2)).sum(axis=1)

T_unit = 1.0 / constants.K_B
for check_i in (0, 60, 120, 179):
    gp_pkg, gpp_pkg = dynamics.rouse_storage_modulus(
        float(omega_tau1[check_i]), tau_R=1.0, chain_density=1.0, temperature=T_unit, N=n_modes_rheo
    )
    assert np.allclose([gp_rouse[check_i], gpp_rouse[check_i]], [gp_pkg, gpp_pkg], rtol=1.0e-11)

assert np.isclose(dynamics.zimm_mode_time(4, 1.0, nu=0.5), 4.0**-1.5, rtol=1.0e-14)
tau_sigma_zimm = 0.5 * (p_modes**-1.5)
x_z = omega_tau1[:, None] * tau_sigma_zimm[None, :]
gp_zimm = ((x_z**2) / (1.0 + x_z**2)).sum(axis=1)
gpp_zimm = (x_z / (1.0 + x_z**2)).sum(axis=1)

# Verify intermediate-frequency power-law slopes on omega*tau_1 in [400, 2000]
win = (omega_tau1 >= 400.0) & (omega_tau1 <= 2000.0)
slope_rouse_gp = float(np.polyfit(np.log(omega_tau1[win]), np.log(gp_rouse[win]), 1)[0])
slope_zimm_gp = float(np.polyfit(np.log(omega_tau1[win]), np.log(gp_zimm[win]), 1)[0])
assert abs(slope_rouse_gp - 0.5) < 0.015
assert abs(slope_zimm_gp - 2.0 / 3.0) < 0.015

fig, axes = figure(1, 2)

t_norm_msd = msd_times / tau_R_red
axes[0].loglog(t_norm_msd, msd_mono_exact, "-", color=COLORS["crimson"], lw=1.8, label=r"exact $g_{1,\mathrm{disc}}(t)/b^2$")
axes[0].loglog(
    t_norm_msd,
    msd_mono_bd,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.15,
    ms=4.3,
    label="BD monomer MSD",
)
axes[0].loglog(t_norm_msd, 6.0 * d_com_exact * msd_times, "--", color=COLORS["cobalt"], lw=1.6, label=r"COM $6 D_R t / b^2$")
axes[0].loglog(
    t_com_lags[::2] / tau_R_red,
    msd_com_bd[::2],
    "s",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.1,
    ms=3.9,
)

t_acf_pos = t_acf[1:] / tau_R_red
mask_plot = (t_acf_pos >= 2.0e-3) & (t_acf_pos <= 2.4)
axes[0].loglog(
    t_acf_pos[mask_plot],
    acf_cont_exact[1:][mask_plot],
    "-.",
    color=COLORS["indigo"],
    lw=1.65,
    label=r"analytic $C_R(t)$ Eq. (10.5)",
)
acf_pts_idx = np.unique(np.geomspace(1, int(np.sum(mask_plot)) - 1, 14).astype(int))
axes[0].loglog(
    t_acf_pos[mask_plot][acf_pts_idx],
    acf_bd[1:][mask_plot][acf_pts_idx],
    "^",
    color=COLORS["indigo"],
    mfc="white",
    mew=1.1,
    ms=4.3,
    label=r"BD $\langle\mathbf{R}(t)\cdot\mathbf{R}(0)\rangle/\langle R^2\rangle$",
)
slope_triangle(axes[0], 0.16, 6.2, 0.5, width_decades=0.42, above=True, label=r"$t^{1/2}$")
axes[0].axvline(1.0, color="#777777", ls=":", lw=0.9)
axes[0].set(
    xlabel=r"normalized time $t / \tau_R$",
    ylabel=r"dimensionless MSD or $C_R(t)$",
    xlim=(1.8e-3, 2.8),
    ylim=(2.5e-2, 5.5e2),
)
axes[0].legend(loc="upper left", bbox_to_anchor=(0.01, 0.87), fontsize=6.2)
panel_label(axes[0], "(a)", x=0.04, y=0.95)

axes[1].loglog(omega_tau1, gp_rouse, "-", color=COLORS["cobalt"], lw=1.75, label=r"Rouse $G'$")
axes[1].loglog(omega_tau1, gpp_rouse, "--", color=COLORS["cerulean"], lw=1.6, label=r"Rouse $G''$")
axes[1].loglog(omega_tau1, gp_zimm, "-", color=COLORS["crimson"], lw=1.75, label=r"Zimm $\Theta$ $G'$")
axes[1].loglog(omega_tau1, gpp_zimm, "--", color=COLORS["coral"], lw=1.6, label=r"Zimm $\Theta$ $G''$")
slope_triangle(axes[1], 45.0, 2.5, 0.5, width_decades=0.55, above=False, label=r"$\omega^{1/2}$")
slope_triangle(axes[1], 35.0, 22.0, 2.0 / 3.0, width_decades=0.55, above=True, label=r"$\omega^{2/3}$")
axes[1].set(
    xlabel=r"reduced angular frequency $\omega\tau_1$",
    ylabel=r"dynamic moduli $G', G'' / (\nu_c k_B T)$",
    xlim=(1.0e-2, 1.0e4),
    ylim=(1.0e-4, 4.0e2),
)
axes[1].legend(loc="lower right", fontsize=6.9)
panel_label(axes[1], "(b)", x=0.04, y=0.94)

show_figure(fig, "10_rouse_bd_and_zimm")

# %% [markdown]
# **Figure 10.1.** (a) Vectorized Euler–Maruyama Rouse Brownian dynamics of $M = 260$ chains of $N = 20$ beads with $\Delta t = 0.01\ \zeta b^2 / (k_B T)$, showing bead-averaged monomer MSD $g_1(t)/b^2$ (open circles) against the exact discrete sine-mode sum Eq. (10.6) (solid crimson) with its intermediate $t^{1/2}$ subdiffusive slope, center-of-mass diffusion $g_{\mathrm{com}}(t)/b^2$ (open squares) against $6 D_R t / b^2$ (dashed cobalt), and end-to-end vector autocorrelation $C_R(t)$ (open triangles) against the odd-mode analytical sum Eq. (10.5) (dash-dotted indigo). (b) Normalized oscillatory shear moduli $G'(\omega)/(\nu_c k_B T)$ and $G''(\omega)/(\nu_c k_B T)$ for $25000$ modes comparing free-draining Rouse chains where $G' = G'' \propto \omega^{1/2}$ against hydrodynamically coupled $\Theta$-solvent Zimm chains where $G', G'' \propto \omega^{2/3}$ and $G'' / G' \to \sqrt{3}$.
#
# ### How to Read Figure 10.1
# - **Verification Tier:** Both panels represent **Tier 1 — Independent Numerical Verification**, validating stochastic Euler–Maruyama SDE trajectories against exact discrete/continuum eigenmode expansions in Panel (a) and verifying analytical mode-spectrum asymptotic exponents $\omega^{1/2}$ and $\omega^{2/3}$ in Panel (b).
# - **Figure 10.1(a):** Below $t / \tau_R \approx 1$, $g_1(t)/b^2$ rises subdiffusively along slope $1/2$ while the center-of-mass line $6 D_R t / b^2$ climbs linearly below it; past the vertical dotted marker $t / \tau_R = 1$, internal modes saturate and $g_1(t)$ bends parallel to $6 D_R t$ as $C_R(t)$ decays exponentially like $e^{-t/\tau_R}$.
# - **Figure 10.1(b):** At terminal frequencies $\omega\tau_1 \ll 1$, both models collapse onto universal Maxwell liquid slopes $G' \propto \omega^2$ and $G'' \propto \omega^1$. For $\omega\tau_1 \gg 1$, Rouse $G'$ and $G''$ overlap along slope $1/2$ $(\delta = 45^{\circ})$, whereas Zimm $G''$ sits $\sqrt{3} \approx 1.73$ times above $G'$ along the steeper slope $2/3$ $(\delta = 60^{\circ})$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Comparing Rouse and Zimm dynamics clarifies how the surrounding medium dictates single-chain transport and linear viscoelasticity:
# - **Why melts are Rouse-like whereas dilute solutions are Zimm-like:** In a dilute solution, solvent momentum diffuses unhindered across the coil interior, locking trapped solvent to the polymer so $D_Z \propto R^{-1} \propto N^{-\nu}$. In a homopolymer melt, surrounding chains intercept momentum transfer beyond the monomer scale, screening hydrodynamic interactions (analogous to excluded-volume screening in melts) and restoring additive free-draining friction $N\zeta$ with $D_R \propto N^{-1}$ up to the entanglement threshold $N_e$.
# - **Why stress relaxes twice as fast as end-to-end orientation:** Mode $p$ of the chain contour decays as $\langle\mathbf{X}_p(t)\cdot\mathbf{X}_p(0)\rangle \propto e^{-t/\tau_p}$, whereas polymeric shear stress $\sigma_{xy} \propto \sum_p \lambda_p\langle X_{px} X_{py}\rangle$ is quadratic in the mode amplitude and therefore decays after a step strain as $e^{-2 t/\tau_p}$ with stress time $\tau_p / 2$.
#
# > **Self-Check Question 1:** Why do only odd Rouse modes $p \in \{1, 3, 5, \dots\}$ contribute to the end-to-end vector autocorrelation $\langle\mathbf{R}(t)\cdot\mathbf{R}(0)\rangle$, whereas both even and odd modes $p \in \{1, 2, 3, \dots\}$ contribute equally to the shear stress relaxation modulus $G(t)$?
# >
# > *Answer:* Inverting bead labels $i \leftrightarrow N - 1 - i$ multiplies cosine mode $p$ by $(-1)^p$ while reversing the end-to-end vector $\mathbf{R} = \mathbf{r}_{N-1} - \mathbf{r}_0 \to -\mathbf{R}$. Symmetric even modes move both chain ends in the same direction $(\delta\mathbf{r}_{N-1} = +\delta\mathbf{r}_0)$, producing zero net change in $\mathbf{R}$. By contrast, every internal spring carries tension contributing positively to the Kramers virial stress tensor $\sum_i k(r_{i+1,x} - r_{i,x})(r_{i+1,y} - r_{i,y}) = \sum_{p=1}^{N-1} k\lambda_p\tilde{q}_{px}\tilde{q}_{py}$, which is quadratic in each normal mode and therefore invariant under $(-1)^p$.
#
# > **Self-Check Question 2:** How does the zero-shear viscosity $\eta_0$ of an unentangled Rouse melt depend on molar mass $M$ at constant mass density $\rho$ and temperature $T$?
# >
# > *Answer:* Integrating $G(t) = \nu_c k_B T\sum_{p \ge 1} e^{-2 p^2 t / \tau_R}$ from $0$ to $\infty$ gives $\eta_0 = \frac{\pi^2}{12}\nu_c k_B T\tau_R$, using the identity $\sum_{p \ge 1} p^{-2} = \pi^2 / 6$. At fixed melt density $\rho$, the number density of chains scales inversely with molar mass, $\nu_c = \rho N_A / M \propto N^{-1}$, while the Rouse relaxation time scales quadratically, $\tau_R \propto N^2$. Their product yields $\eta_0 \propto N^{-1}\cdot N^2 = N^1 \propto M^1$.
#
# ## 6. Exercises
#
# 1. **Verify:** Diagonalize the $N \times N$ Rouse connectivity matrix $\mathbf{A}$ for $N = 32$, confirm agreement with $\lambda_p = 4\sin^2(p\pi / (2 N))$ to machine precision, verify the exact algebraic gyration sum $\frac{1}{N}\sum_{p=1}^{N-1}\lambda_p^{-1} = \frac{N^2 - 1}{6 N} = R_{g,\mathrm{disc}}^2 / b^2$, and show that the discrete-to-continuum relaxation time ratio $\tau_{p,\mathrm{disc}} / (\tau_R / p^2)$ rises monotonically from $1 + O(N^{-2})$ at $p = 1$ toward $\pi^2 / 4 \approx 2.467$ as $p \to N - 1$.
# 2. **Diagnose:** Prove that applying explicit Euler–Maruyama integration with step $\Delta t$ to the scalar Ornstein–Uhlenbeck mode $dX_p = -(X_p / \tau_{p,\mathrm{disc}})\ dt + \sqrt{2 D_p}\ dW$ yields stationary discrete-time variance $\langle X_p^2\rangle_{\Delta t} = \langle X_p^2\rangle_0 / [1 - \Delta t / (2\tau_{p,\mathrm{disc}})]$ up to the numerical blowup threshold $\Delta t_{\mathrm{crit}} = 2\tau_{N-1,\mathrm{disc}}$. Simulate an $N = 16$ Rouse ensemble across $\Delta t \in \{0.005, 0.01, 0.02, 0.04, 0.08, 0.12\}$ and verify both the exact discrete-time variance formula and first-order $O(\Delta t)$ convergence as $\Delta t \to 0$.
# 3. **Extend:** Compute Zimm dynamic moduli $(G'(\omega), G''(\omega))$ over $4 \times 10^5$ modes for a good solvent with Flory exponent $\nu = 0.588$ (`dynamics.zimm_mode_time(p, 1.0, nu=0.588)`) alongside a $\Theta$ solvent $(\nu = 0.500)$ and a Rouse melt. Verify that high-frequency power-law slopes obey $1 / (3\nu) \approx 0.5669$ and loss tangent approaches $\tan[\pi / (6\nu)] \approx 1.236$ in a good solvent versus $2/3$ and $\sqrt{3} \approx 1.732$ in a $\Theta$ solvent.
#
# [Executed worked solutions](../../solutions/part3_networks_dynamics/10_rouse_zimm_and_brownian_dynamics_solutions.ipynb) · [Notation](../../docs/notation.md)
