# %% [markdown]
# # 07 · Polymer Blends, Interfacial Profiles, and Spinodal Decomposition
#
# **Track:** Part II — Solution Thermodynamics, Characterization & Self-Assembly · **Companion Reference:** Rubinstein and Colby (2003), §§4.3–4.6; Helfand and Tagami (1972); Broseta et al. (1990); Strobl (2007), Ch. 3
#
# **Prerequisites:** Chapters 05–06, functional derivatives, discrete Fourier transforms (`np.fft`) · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Blending two commodity homopolymers promises tailored mechanical toughness, barrier performance, and optical clarity without synthesizing new monomers, yet nearly all high-molar-mass polymer pairs separate macroscopically into opaque, mechanically brittle two-phase mixtures. Replacing a single-site solvent where $N_B = 1$ in the Flory–Huggins lattice by a second macromolecule of $N_B \sim 10^3$ segments divides *both* combinatorial entropy terms by chain length, depressing the critical interaction threshold of a symmetric blend to $\chi_c = 2/N \sim 2 \times 10^{-3}$. Even subtle dispersion mismatches between chemically similar backbones exceed $2/N$, confining bulk homopolymers to narrow Helfand–Tagami interfaces of width $w_\infty = 2 b / \sqrt{6\chi}$ across which few chains entangle.
#
# Above the spinodal boundary, small-angle neutron scattering (SANS) measures thermal composition fluctuations through the de Gennes Random-Phase Approximation (RPA) structure factor $S(q)$. Quenching the blend rapidly inside the spinodal reverses the sign of the thermodynamic driving curvature $f''(\phi_0) < 0$: uphill interdiffusion amplifies a band of long-wavelength Fourier modes governed by the fourth-order Cahn–Hilliard equation, generating an interconnected bicontinuous morphology with characteristic initial wavelength $\lambda_m = 2\pi / q_m$ before late-stage interfacial tension coarsens the domains.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Formulate symmetric and asymmetric binary blend thermodynamics where $\chi_c = 2/N$, derive the exact implicit symmetric binodal $\chi N = (2\phi - 1)^{-1}\ln[\phi/(1 - \phi)]$, explain the Helfand–Tagami interfacial width $w_\infty = 2 b / \sqrt{6\chi}$, tension $\gamma_\infty$, and Broseta finite-$N$ broadening $[1 - 2\ln 2 / (\chi N)]^{-1/2}$, derive the de Gennes RPA blend structure factor $S(q)$, and derive the linearized Cahn–Hilliard dispersion relation $R(q) = M q^2 [-f''(\phi_0) - 2\kappa q^2]$ and fastest-growing wavenumber $q_m = \sqrt{-f''(\phi_0)/(4\kappa)}$.
# - **Algorithmic:** Implement log-coordinate symmetric binodal inversion and a convex-split semi-implicit 2D Fourier-spectral Cahn–Hilliard PDE solver on a $48 \times 48$ periodic mesh alongside `polyphys.blends` and `polyphys.scattering`.
# - **Verification:** Verify exact discrete mass conservation $\langle\phi\rangle = \phi_0$ to $10^{-14}$, unconditional Lyapunov free-energy decay $d\mathcal{F}/dt \le 0$ across every timestep, quantitative agreement between simulated 2D mode growth rates and analytical $R(q)$, and circularly averaged structure-factor peak selection at $q_m$.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider an incompressible binary melt of homopolymers A and B with degrees of polymerization $N_A$ and $N_B$, measured in common reference segments of volume $v_0$ and statistical segment length $b$, at volume fraction $\phi$ of species A and $1 - \phi$ of species B.
#
# **Step 1 — Binary blend free energy, $\chi_c = 2/N$ immiscibility, and exact symmetric binodal.** Extending Eq. (5.1) from $N_B = 1$ to arbitrary $N_A, N_B \ge 1$ yields the Flory–Huggins mixing free energy per reference site:
#
# $$f(\phi) = \frac{\phi}{N_A}\ln\phi + \frac{1 - \phi}{N_B}\ln(1 - \phi) + \chi \phi(1 - \phi), \qquad f''(\phi) = \frac{1}{N_A\phi} + \frac{1}{N_B(1 - \phi)} - 2\chi. \tag{7.1}$$
#
# Setting $f''(\phi_c) = f'''(\phi_c) = 0$ locates the general blend critical point:
#
# $$\phi_c = \frac{\sqrt{N_B}}{\sqrt{N_A} + \sqrt{N_B}}, \qquad \chi_c = \frac{1}{2}\left(\frac{1}{\sqrt{N_A}} + \frac{1}{\sqrt{N_B}}\right)^2 \xrightarrow{N_A = N_B = N} \phi_c = \frac{1}{2}, \quad \chi_c = \frac{2}{N}. \tag{7.2}$$
#
# For a symmetric blend with $N_A = N_B = N$, reflection symmetry $f(\phi) = f(1 - \phi)$ implies that the common tangent connecting coexisting phases $\phi'$ and $\phi'' = 1 - \phi'$ has zero slope, $f'(\phi) = 0$, giving the exact implicit symmetric binodal:
#
# $$f'(\phi) = \frac{1}{N}\ln\left(\frac{\phi}{1 - \phi}\right) + \chi(1 - 2\phi) = 0 \quad \Longrightarrow \quad \chi N = \frac{1}{2\phi - 1}\ln\left(\frac{\phi}{1 - \phi}\right). \tag{7.3}$$
#
# **Step 2 — Helfand–Tagami interfacial profile and Broseta finite-$N$ broadening.** Between strongly segregated infinite-chain homopolymers with $\chi N \gg 2$, a planar interface along $z$ balances local contact enthalpy $\chi\phi(1 - \phi)$ against the local square-gradient conformational entropy cost $\frac{b^2}{24\phi(1 - \phi)}(d\phi/dz)^2$ of loops penetrating the opposite phase. Helfand and Tagami (1972) obtained the equilibrium composition profile $\phi(z) = \frac{1}{2}[1 + \tanh(z / w_\infty)]$ with asymptotic interfacial width and tension
#
# $$w_\infty = \frac{2 b}{\sqrt{6\chi}}, \qquad \gamma_\infty = \frac{b k_B T}{v_0}\sqrt{\frac{\chi}{6}}. \tag{7.4}$$
#
# For finite chains of length $N$, translational entropy of chain ends and incomplete bulk segregation soften the interfacial barrier. Broseta, Fredrickson, Helfand, and Leibler (1990) derived the finite-chain broadened width
#
# $$w(N) = \frac{w_\infty}{\sqrt{1 - \dfrac{2\ln 2}{\chi N}}} = \frac{2 b}{\sqrt{6\chi}}\left(1 - \frac{2\ln 2}{\chi N}\right)^{-1/2}, \qquad \chi N > 2\ln 2. \tag{7.5}$$
#
# **Step 3 — de Gennes RPA blend structure factor and gradient coefficient $\kappa$.** In a homogeneous one-phase melt with $\chi < \chi_s(\phi_0)$, incompressibility where $\delta\phi_A + \delta\phi_B = 0$ couples bare ideal-chain Debye responses through the de Gennes (1979) Random-Phase Approximation (RPA):
#
# $$\frac{v_0}{S(q)} = \frac{1}{\phi_0 N_A P_{\mathrm{Debye}}(q^2 R_{g,A}^2)} + \frac{1}{(1 - \phi_0) N_B P_{\mathrm{Debye}}(q^2 R_{g,B}^2)} - 2\chi, \qquad R_{g,i}^2 = \frac{N_i b^2}{6}. \tag{7.6}$$
#
# As $q \to 0$, $P_{\mathrm{Debye}}(0) = 1$ gives $v_0 / S(0) = f''(\phi_0)$, which vanishes on the spinodal so $S(0) \to \infty$. Expanding $P_{\mathrm{Debye}}(x)^{-1} = 1 + x/3 + O(x^2)$ yields $v_0 / S(q) = f''(\phi_0) + 2\kappa q^2 + O(q^4)$, identifying the Ginzburg–Landau square-gradient functional and RPA gradient stiffness $\kappa$:
#
# $$\mathcal{F}[\phi] = \int \left[f(\phi) + \kappa \lvert\nabla\phi\rvert^2\right] d\mathbf{r}, \qquad \kappa = \frac{b^2}{36\phi_0(1 - \phi_0)}. \tag{7.7}$$
#
# **Step 4 — Cahn–Hilliard spinodal decomposition and linear dispersion relation.** Because polymer volume fraction is locally conserved, composition evolves via $\partial_t \phi = -\nabla\cdot\mathbf{J}$ with diffusive flux $\mathbf{J} = -M \nabla(\delta\mathcal{F}/\delta\phi)$ and constant Onsager mobility $M > 0$, where $\delta\mathcal{F}/\delta\phi = f'(\phi) - 2\kappa\nabla^2\phi$ is the generalized exchange chemical potential:
#
# $$\frac{\partial\phi}{\partial t} = M \nabla^2 \left[f'(\phi) - 2\kappa \nabla^2\phi\right]. \tag{7.8}$$
#
# Differentiating Eq. (7.7) along smooth solutions on a periodic domain confirms the Lyapunov dissipation identity $d\mathcal{F}/dt = -M \int \lvert\nabla(\delta\mathcal{F}/\delta\phi)\rvert^2 d\mathbf{r} \le 0$. Linearizing $\phi(\mathbf{r}, t) = \phi_0 + \sum_{\mathbf{q}} \delta\hat{\phi}_{\mathbf{q}}(t) e^{i\mathbf{q}\cdot\mathbf{r}}$ around an unstable quench state where $f''(\phi_0) < 0$ yields $\partial_t \delta\hat{\phi}_{\mathbf{q}} = R(q)\delta\hat{\phi}_{\mathbf{q}}$ with Cahn–Hilliard amplification factor
#
# $$R(q) = M q^2 \left[-f''(\phi_0) - 2\kappa q^2\right], \qquad q_m = \sqrt{\frac{-f''(\phi_0)}{4\kappa}} = \frac{q_c}{\sqrt{2}}, \qquad q_c = \sqrt{\frac{-f''(\phi_0)}{2\kappa}}. \tag{7.9}$$
#
# Modes in the band $0 < q < q_c$ grow exponentially as $S(q, t) = \lvert\delta\hat{\phi}_{\mathbf{q}}(t)\rvert^2 = S(q, 0) e^{2 R(q) t}$, peaking sharply at $q_m$ to imprint an isotropic bicontinuous spinodal pattern of initial wavelength $\lambda_m = 2\pi / q_m$.
#
# | Symbol | Physical Meaning | SI / Working Unit |
# |---|---|---|
# | $N_A, N_B, N$ | Chain lengths of homopolymers A and B in reference segments | Dimensionless |
# | $\chi, \chi_c = 2/N$ | Blend interaction parameter and symmetric critical value | Dimensionless |
# | $b, v_0$ | Statistical segment length and reference segment volume | $\mathrm{nm}$, $\mathrm{nm^3}$ |
# | $w_\infty, w(N)$ | Helfand–Tagami infinite-$N$ and Broseta finite-$N$ interfacial widths | $\mathrm{nm}$ |
# | $\gamma_\infty$ | Helfand–Tagami strong-segregation interfacial tension | $\mathrm{N\ m^{-1}}$ or $\mathrm{mN\ m^{-1}}$ |
# | $S(q)$ | de Gennes RPA static composition structure factor | $\mathrm{nm^3}$ (or $v_0$ units) |
# | $\kappa = b^2/[36\phi_0(1-\phi_0)]$ | RPA square-gradient interfacial penalty coefficient | $\mathrm{nm^2}$ |
# | $M$ | Cahn–Hilliard Onsager interdiffusion mobility | $\mathrm{nm^2\ s^{-1}}$ (scaled time) |
# | $R(q), q_m, q_c$ | Linear spinodal growth rate, fastest wavenumber, and neutral cutoff | $\mathrm{s^{-1}}$, $\mathrm{nm^{-1}}$ |
#
# ## 3. Inside the Algorithm
#
# Integrating the fourth-order Cahn–Hilliard PDE Eq. (7.8) explicitly in time suffers from a severe biharmonic stability restriction $\Delta t \le C (\Delta x)^4 / (M\kappa)$. On a doubly periodic $N_g \times N_g$ domain with $N_g = 48$, discrete 2D Fourier transforms (`np.fft.fft2` / `ifft2`) diagonalize $\nabla^2 \leftrightarrow -q^2 = -(q_x^2 + q_y^2)$. Adding and subtracting a convex linear stabilizer $A_{\mathrm{stab}}\phi$ with $A_{\mathrm{stab}} \ge \max \lvert f''(\phi) \rvert$ (Eyre convex splitting) treats both the stiff $-2\kappa\nabla^4\phi$ biharmonic operator and the stabilizing diffusion term implicitly while evaluating the nonlinear chemical potential $f'(\phi^n)$ explicitly in physical space:
#
# $$\hat{\phi}_{\mathbf{q}}^{n+1} = \frac{\hat{\phi}_{\mathbf{q}}^n - \Delta t\ M q^2 \left[\widehat{f'(\phi^n)}_{\mathbf{q}} - A_{\mathrm{stab}}\hat{\phi}_{\mathbf{q}}^n\right]}{1 + \Delta t\ M q^2 \left(A_{\mathrm{stab}} + 2\kappa q^2\right)}.$$
#
# At $\mathbf{q} = \mathbf{0}$, $q^2 = 0$ forces $\hat{\phi}_{\mathbf{0}}^{n+1} = \hat{\phi}_{\mathbf{0}}^n$ identically at every timestep, guaranteeing exact discrete mass conservation to IEEE-754 roundoff.
#
# > **Numerical Watch-Outs:**
# > - **Log-coordinate guard in Flory–Huggins $f'(\phi)$:** During late-stage coarsening on coarse grids, minor dispersive overshoots could push $\phi$ near $0$ or $1$ if $\Delta t$ is too large; clipping argument evaluations inside `(1e-12, 1 - 1e-12)` while sizing $A_{\mathrm{stab}} \ge \max f''(\phi)$ prevents `log(0)` domain faults and guarantees monotone discrete free-energy decay $\mathcal{F}(\phi^{n+1}) \le \mathcal{F}(\phi^n)$.
# > - **Periodic wavenumber ordering in `np.fft.fftfreq`:** Always construct $q_x, q_y = 2\pi\ \mathrm{fftfreq}(N_g, d=\Delta x)$ rather than centered `linspace` frequencies so the $\mathbf{q} = \mathbf{0}$ mean mode resides at index `[0, 0]` and spectral derivatives match Parseval's gradient energy $\sum_{\mathbf{q}} q^2 \lvert\hat{\phi}_{\mathbf{q}}\rvert^2 / N_g^2$.
# > - **Box sizing relative to $\lambda_m = 2\pi / q_m$:** Choosing periodic box length $L_{\mathrm{box}}$ as an integer multiple such as $5 \lambda_m$ places $q_m$ directly on an exact discrete wavenumber shell while resolving each spinodal wave with $\approx 10$ grid points on a compact $48 \times 48$ mesh.

# %%
import math
import time
from polyphys import blends
from polyphys.polymers import CHI_PARAMETERS

# 1. Cross-check blend critical threshold, symmetric binodal, Helfand-Tagami/Broseta interfaces, and RPA S(q)
N_sym, chi_sym, b_seg = 100.0, 0.030, 1.0  # chi * N = 3.0 > 2.0
assert np.isclose(blends.critical_chi(N_sym, N_sym), 2.0 / N_sym, rtol=1.0e-14)
bin_lo, bin_hi = blends.blend_binodal(N_sym, N_sym, chi_sym)
assert np.isclose(bin_lo + bin_hi, 1.0, atol=1.0e-14)
# Verify exact implicit symmetric binodal Eq. (7.3): chi * N = ln(phi / (1 - phi)) / (2 phi - 1)
lhs_eq73 = math.log(bin_hi / (1.0 - bin_hi)) / (2.0 * bin_hi - 1.0)
assert np.isclose(lhs_eq73, chi_sym * N_sym, rtol=1.0e-12)

ps_pmma = CHI_PARAMETERS[("PS", "PMMA")]
chi_450 = ps_pmma.chi(450.0)
w_inf = blends.interfacial_width(chi_450, 0.70)
w_500 = blends.finite_chain_interfacial_width(chi_450, 0.70, 500.0)
gamma_450 = blends.interfacial_tension(chi_450, 0.70, 0.17, 450.0)
assert np.isclose(w_inf, 2.0 * 0.70 / math.sqrt(6.0 * chi_450), rtol=1.0e-14)
assert np.isclose(w_500, w_inf / math.sqrt(1.0 - 2.0 * math.log(2.0) / (chi_450 * 500.0)), rtol=1.0e-14)
assert w_500 > w_inf and gamma_450 > 0.0

# Verify RPA structure factor at chi = 0.015 < chi_c = 0.020 approaches 1 / f''(phi_0) as q -> 0
chi_misc = 0.015
s_q_zero = blends.rpa_structure_factor(1.0e-7, 0.50, N_sym, N_sym, chi_misc, b_seg)
f2_misc = blends.second_derivative(0.50, N_sym, N_sym, chi_misc)
assert np.isclose(1.0 / s_q_zero, f2_misc, rtol=1.0e-8)

# 2. Compact 48x48 semi-implicit 2D Fourier-spectral Cahn-Hilliard simulation
t0_wall = time.perf_counter()
phi0 = 0.50
M_mob = 100.0
kappa = (b_seg**2) / (36.0 * phi0 * (1.0 - phi0))  # 1/9 nm^2
f2_0 = blends.second_derivative(phi0, N_sym, N_sym, chi_sym)  # -0.020 < 0
q_c = math.sqrt(-f2_0 / (2.0 * kappa))
q_m = math.sqrt(-f2_0 / (4.0 * kappa))
lam_m = 2.0 * math.pi / q_m

n_grid = 48
L_box = 5.0 * lam_m  # 5 spinodal wavelengths across periodic box -> shell 5 lands exactly on q_m
dx = L_box / n_grid
kx = 2.0 * np.pi * np.fft.fftfreq(n_grid, d=dx)
q2_mesh = kx[:, None] ** 2 + kx[None, :] ** 2
q_mag = np.sqrt(q2_mesh)


def fh_df(p: np.ndarray) -> np.ndarray:
    pc = np.clip(p, 1.0e-12, 1.0 - 1.0e-12)
    return (np.log(pc) - np.log1p(-pc)) / N_sym + chi_sym * (1.0 - 2.0 * pc)


def discrete_free_energy(p: np.ndarray, p_hat: np.ndarray) -> float:
    pc = np.clip(p, 1.0e-12, 1.0 - 1.0e-12)
    f_loc = (pc * np.log(pc) + (1.0 - pc) * np.log1p(-pc)) / N_sym + chi_sym * pc * (1.0 - pc)
    grad_sq_parseval = float(np.sum(q2_mesh * (np.abs(p_hat) ** 2))) / (n_grid**2)
    return float(np.sum(f_loc) * (dx**2) + kappa * grad_sq_parseval * (dx**2))


def radial_structure_factor(p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    dq = 2.0 * math.pi / L_box
    shell_idx = np.rint(q_mag / dq).astype(int).ravel()
    power = (np.abs(np.fft.fft2(p - np.mean(p))) ** 2).ravel() / (n_grid**2)
    counts = np.bincount(shell_idx)
    q_mean = np.bincount(shell_idx, weights=q_mag.ravel()) / np.maximum(counts, 1)
    sums = np.bincount(shell_idx, weights=power)
    return q_mean, sums / np.maximum(counts, 1)


rng_ch = np.random.default_rng(7)
noise = rng_ch.standard_normal((n_grid, n_grid))
noise -= np.mean(noise)  # zero-mean initial thermal fluctuation so <phi(0)> == phi0 identically
phi = phi0 + 5.0e-5 * noise

A_stab = 0.08  # convex-splitting constant >= max f''(phi) across developed composition profile
dt_lin, n_steps_lin = 0.02, 2400  # t in [0, 48] for exact linear dispersion and dominant q_m selection
dt_late, n_steps_late = 0.40, 640  # advance to developed bicontinuous spinodal pattern at t = 304

denom_lin = 1.0 + dt_lin * M_mob * q2_mesh * (A_stab + 2.0 * kappa * q2_mesh)
denom_late = 1.0 + dt_late * M_mob * q2_mesh * (A_stab + 2.0 * kappa * q2_mesh)

phi_hat = np.fft.fft2(phi)
F_history = [discrete_free_energy(phi, phi_hat)]
max_mass_drift = 0.0
P_t1 = P_t2 = None
S_t2 = q_shells = None
t_sim = 0.0

for step in range(1, n_steps_lin + n_steps_late + 1):
    dt = dt_lin if step <= n_steps_lin else dt_late
    denom = denom_lin if step <= n_steps_lin else denom_late
    mu_loc_hat = np.fft.fft2(fh_df(phi))
    phi_hat = (phi_hat - dt * M_mob * q2_mesh * (mu_loc_hat - A_stab * phi_hat)) / denom
    phi = np.real(np.fft.ifft2(phi_hat))
    t_sim += dt
    max_mass_drift = max(max_mass_drift, abs(float(np.mean(phi)) - phi0))
    F_history.append(discrete_free_energy(phi, phi_hat))
    if step == 800:
        t1_rec = t_sim
        P_t1 = np.abs(phi_hat) ** 2
    elif step == n_steps_lin:
        t2_rec = t_sim
        P_t2 = np.abs(phi_hat) ** 2
        q_shells, S_t2 = radial_structure_factor(phi)

wall_s = time.perf_counter() - t0_wall
F_arr = np.array(F_history)
dF_steps = np.diff(F_arr)

# Verify runtime < 2 s, mass conservation < 1e-14, monotone free-energy decay dF <= 0, and dispersion R(q)
assert wall_s < 2.0
assert max_mass_drift < 1.0e-14
assert float(np.max(dF_steps)) <= 1.0e-13

# Measure per-ring exact 2D wavenumber growth rates in the linear regime
k_int = np.rint(kx / (2.0 * math.pi / L_box)).astype(int)
ring_sq = (k_int[:, None] ** 2 + k_int[None, :] ** 2).ravel()
uniq_rings = np.unique(ring_sq[(ring_sq > 0) & (ring_sq <= 58)])
q_rings = np.sqrt(uniq_rings.astype(float)) * (2.0 * math.pi / L_box)
R_sim = np.array(
    [
        math.log(float(np.mean(P_t2.ravel()[ring_sq == r])) / float(np.mean(P_t1.ravel()[ring_sq == r])))
        / (2.0 * (t2_rec - t1_rec))
        for r in uniq_rings
    ]
)
R_exact_rings = M_mob * (q_rings**2) * (-f2_0 - 2.0 * kappa * (q_rings**2))
rel_l2_R = float(np.linalg.norm(R_sim - R_exact_rings) / np.linalg.norm(R_exact_rings))
assert rel_l2_R < 1.1e-2

# Verify circularly averaged radial structure-factor peak lands on the q_m shell (shell index 5)
dq_fund = 2.0 * math.pi / L_box
peak_shell_idx = 1 + int(np.argmax(S_t2[1:]))
assert peak_shell_idx == 5 and abs(peak_shell_idx * dq_fund - q_m) / q_m < 1.0e-12

print(
    f"48x48 spectral Cahn-Hilliard finished in {wall_s:.3f} s | "
    f"Max |<phi> - phi0| = {max_mass_drift:.2e} | Max step dF = {float(np.max(dF_steps)):.2e} | "
    f"Dispersion R(q) rel L2 error = {rel_l2_R:.3e} | Peak shell k = {peak_shell_idx} (k*dq = {peak_shell_idx * dq_fund:.4f}, q_m = {q_m:.4f} nm^-1)"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 7.1(a) displays the bicontinuous 2D composition field $\phi(x, y)$ evolved by the $48 \times 48$ semi-implicit Fourier-spectral Cahn–Hilliard solver at $t = 304$ for a symmetric blend with $N = 100$, $\chi N = 3.0$, $\phi_0 = 0.50$, and periodic box $L_{\mathrm{box}} = 5\lambda_m \approx 148\ \mathrm{nm} \approx 36.3 R_g$, rendered in the diverging `josey2024` colormap as domains approach the coexisting binodal compositions $\phi' \approx 0.071$ and $\phi'' \approx 0.929$. Figure 7.1(b) verifies the early-stage linear dispersion relation $R(q) = M q^2 [-f''(\phi_0) - 2\kappa q^2]$, comparing ring-averaged spectral growth rates from the 2D PDE simulation against Eq. (7.9) alongside the normalized radial structure factor $S(q, t_2) / S_{\mathrm{max}}$, whose peak locks onto $q_m = \sqrt{-f''(\phi_0)/(4\kappa)}$.

# %%
Rg_sym = b_seg * math.sqrt(N_sym / 6.0)
L_rg = L_box / Rg_sym
q_fine = np.linspace(0.0, 1.55 * q_c, 220)
R_fine = M_mob * (q_fine**2) * (-f2_0 - 2.0 * kappa * (q_fine**2))
R_max = M_mob * (q_m**2) * (-f2_0 - 2.0 * kappa * (q_m**2))

fig, axes = figure(1, 2)

im = axes[0].imshow(
    phi,
    cmap=JOSEY_CMAP,
    vmin=0.0,
    vmax=1.0,
    extent=(0.0, L_rg, 0.0, L_rg),
    origin="lower",
    interpolation="bicubic",
)
cbar = fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.03)
cbar.set_label(r"volume fraction $\phi$", fontsize=8.5)
cbar.ax.tick_params(labelsize=8.0)
axes[0].set(
    xlabel=r"$x / R_g$",
    ylabel=r"$y / R_g$",
)
panel_label(
    axes[0],
    "(a)",
    x=0.04,
    y=0.94,
    color="#111111",
    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.80),
)

axes[1].axhline(0.0, color="#888888", ls=":", lw=0.8)
axes[1].axvline(q_m * Rg_sym, color="#666666", ls=":", lw=1.0)
axes[1].plot(q_fine * Rg_sym, R_fine / R_max, "-", color=COLORS["cobalt"], lw=1.8, label=r"analytical $R(q) / R_{\mathrm{max}}$")
axes[1].plot(
    q_rings[::2] * Rg_sym,
    R_sim[::2] / R_max,
    "o",
    color=COLORS["crimson"],
    ms=4.2,
    label="2D spectral PDE growth",
)
mask_sq = (q_shells > 0.0) & (q_shells <= 1.50 * q_c)
s_norm = S_t2[mask_sq] / float(np.max(S_t2[mask_sq]))
axes[1].plot(q_shells[mask_sq] * Rg_sym, s_norm, "s--", color=COLORS["plum"], ms=3.8, lw=1.3, label=r"$S(q, t_2) / S_{\mathrm{max}}$")
axes[1].text(q_m * Rg_sym + 0.05, -0.48, r"$q_m R_g$", fontsize=8.0, color="#444444")
axes[1].set(
    xlabel=r"dimensionless wavenumber $q R_g$",
    ylabel=r"normalized $R(q)$ and $S(q, t_2)$",
    xlim=(0.0, 1.52 * q_c * Rg_sym),
    ylim=(-0.62, 1.16),
)
axes[1].legend(loc="lower left", fontsize=7.3)
panel_label(axes[1], "(b)", x=0.85, y=0.94)

show_figure(fig, "07_blends_and_cahn_hilliard")

# %% [markdown]
# **Figure 7.1.** (a) Bicontinuous spinodal decomposition morphology $\phi(x, y)$ from the $48 \times 48$ semi-implicit 2D Fourier-spectral Cahn–Hilliard simulation of a symmetric polymer blend with $N_A = N_B = 100$, $\chi N = 3.0$, and $\phi_0 = 0.50$ in `josey2024` diverging colors across a periodic square domain of side $5\lambda_m \approx 36.3 R_g$. (b) Early-stage linear spinodal dispersion verification comparing analytical $R(q)/R_{\mathrm{max}}$ from Eq. (7.9) (solid cobalt) against 2D spectral PDE ring growth rates (crimson circles) and normalized circularly averaged structure factor $S(q, t_2)/S_{\mathrm{max}}$ (dashed plum squares), which peaks directly on $q_m R_g = \sqrt{3(\chi N - 2)/4} \approx 0.866$.
#
# ### How to Read Figure 7.1
# - **Panel (a) bicontinuous PDE field (Tier 1 — Independent Numerical Verification):** Because $\phi_0 = 0.50$ equals the symmetric critical composition, A-rich (warm crimson/carmine) and B-rich (cool cobalt/plum) domains percolate symmetrically with equal area fractions while conserving $\langle\phi\rangle = 0.50000000000000$ to $< 10^{-14}$ and decreasing total functional $\mathcal{F}[\phi]$ monotonically at every step.
# - **Panel (b) wavenumber selection mechanism (Tier 1 — Independent Numerical Verification):** Long wavelengths as $q \to 0$ vanish as $R(q) \propto M[-f''(\phi_0)] q^2$ because conserved monomers must diffuse over distance $\sim q^{-1}$, whereas short wavelengths with $q > q_c$ decay with $R(q) < 0$ because the $-2 M\kappa q^4$ interfacial gradient penalty outweighs local thermodynamic instability. Their competition selects $q_m = q_c / \sqrt{2}$ with full-band relative $L_2$ dispersion error below $1.1 \times 10^{-2}$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Polymer blend thermodynamics and kinetics illuminate two central materials-engineering principles:
#
# 1. **Why uncompatibilized immiscible blends suffer poor interfacial adhesion:** For polystyrene / poly(methyl methacrylate) at $450\ \mathrm{K}$ with $\chi \approx 0.0367$ and $b \approx 0.70\ \mathrm{nm}$, Eq. (7.4) predicts $w_\infty \approx 2.98\ \mathrm{nm}$, significantly narrower than the entanglement tube diameter $a \approx 7.7\ \mathrm{nm}$ of PS. Because chains barely interpenetrate across $w_\infty$, fewer than one entanglement strand bridges the interface unless an A–B diblock copolymer compatibilizer stitches the two homopolymer phases together (Chapter 08).
# 2. **Spinodal bicontinuity versus metastable droplet nucleation:** Quenching into the spinodal where $f''(\phi_0) < 0$ amplifies infinitesimal thermal noise everywhere simultaneously into an interconnected percolating network, whereas quenching into the metastable binodal–spinodal gap where $f''(\phi_0) > 0$ damps small-amplitude Fourier waves so $R(q) < 0$ for all $q > 0$ and requires thermally activated localized droplets above a critical nucleation radius.
#
# > **Self-Check Question 1:** Why does the Cahn–Hilliard growth rate $R(q)$ in Eq. (7.9) vanish as $q^2$ in the long-wavelength limit $q \to 0$, even though $q = 0$ corresponds to the largest thermodynamic free-energy reduction?
# >
# > *Answer:* Total blend composition is a locally conserved order parameter obeying $\partial_t \phi = -\nabla\cdot\mathbf{J}$. Separating a composition wave of wavelength $\lambda = 2\pi / q$ requires transporting polymer chains diffusively over distance $\sim \lambda / 2 \propto q^{-1}$, which introduces one factor of $q$ from the flux gradient $\nabla\mu$ and a second factor of $q$ from the continuity divergence $\nabla\cdot\mathbf{J}$, multiplying the thermodynamic driving force $[-f''(\phi_0) - 2\kappa q^2]$ by $M q^2$.
#
# > **Self-Check Question 2:** Why does the Broseta finite-$N$ interfacial width formula Eq. (7.5) diverge at $\chi N = 2\ln 2 \approx 1.386$ rather than at the exact mean-field critical point $\chi_c N = 2$, and what physical regime restricts its validity?
# >
# > *Answer:* Broseta et al. (1990) derived Eq. (7.5) as an asymptotic strong-segregation expansion for $\chi N \gg 2$ by adding the translational free energy of chain ends, equal to $2\ln 2 / N$ per segment in the Helfand–Tagami hyperbolic-tangent profile, as a first-order perturbation around bulk compositions $\phi' \approx 0$ and $\phi'' \approx 1$. Near the weak-segregation critical region $\chi N \to 2^{+}$, bulk coexisting phases approach $\phi = 1/2$ rather than $0$ and $1$, where mean-field correlation-length divergence $w \propto (\chi N - 2)^{-1/2}$ replaces Eq. (7.5).
#
# ## 6. Exercises
#
# 1. **Verify:** For a PS/PMMA blend at $T = 450\ \mathrm{K}$ using `CHI_PARAMETERS[("PS", "PMMA")]`, $b = 0.70\ \mathrm{nm}$, and $v_0 = 0.17\ \mathrm{nm^3}$, evaluate `finite_chain_interfacial_width` across $N \in [100, 20000]$ and verify $O(1/N)$ convergence of $w(N) / w_\infty - 1 \to \ln 2 / (\chi N)$ as $\chi N \to \infty$; then evaluate `rpa_structure_factor` for a symmetric $N = 200$ blend at $\phi_0 = 0.50$ across $\chi \in [0.002, 0.0095]$ and verify linear SANS Ornstein–Zernike extrapolation $v_0 / S(0) = 2(\chi_c - \chi) \to 0$ at $\chi_c = 2/N = 0.010$.
# 2. **Diagnose:** Re-run the $48 \times 48$ 2D spectral Cahn–Hilliard solver at $\chi N = 3.0$ with $N = 100$ starting from small-amplitude noise of standard deviation $\sigma = 10^{-3}$ around a *metastable* off-critical average composition $\phi_0 = 0.15$, which lies strictly between the binodal $\phi' \approx 0.0707$ and lower spinodal $\phi_{s1} \approx 0.2113$ where $f''(\phi_0) > 0$. Prove analytically from Eq. (7.9) and verify numerically that $R(q) < 0$ for every $q > 0$, causing $\lVert\phi(t) - \phi_0\rVert_2$ to decay exponentially to zero rather than phase-separating spontaneously.
# 3. **Extend:** Sweep spinodal quench depth across $\chi N \in \{2.3, 2.8, 3.5, 4.4\}$ at $\phi_0 = 0.50$ with $N = 100$ and $b = 1.0\ \mathrm{nm}$ in the 2D Fourier-spectral Cahn–Hilliard solver, sizing $L_{\mathrm{box}} = 5\lambda_m(\chi N)$ on exact wavenumber rings, and verify the analytical quench-depth scaling $q_m R_g = \sqrt{\frac{3}{4}(\chi N - 2)}$.
#
# [Executed worked solutions](../../solutions/part2_solutions_blends/07_blends_interfaces_and_spinodal_solutions.ipynb) · [Notation](../../docs/notation.md)
