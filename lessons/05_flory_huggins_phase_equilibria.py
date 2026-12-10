# %% [markdown]
# # 05 · Flory–Huggins Lattice Thermodynamics and Phase Equilibria
#
# **Track:** Part II — Solution Thermodynamics, Characterization & Self-Assembly · **Companion Reference:** Rubinstein and Colby (2003), Ch. 4; Flory (1953), Chs. XII–XIII; Hiemenz and Lodge (2007), Ch. 7
#
# **Prerequisites:** Chapters 01–04, Helmholtz free energy of mixing, convexity and chemical potentials, 1D root finding · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# When equal volumes of two small-molecule liquids mix, translational entropy contributes $-k_B T[\phi\ln\phi + (1 - \phi)\ln(1 - \phi)]$ per lattice site and favors miscibility up to the symmetric threshold $\chi_c = 2$. Bonding $N$ monomer units covalently into a single macromolecular chain removes $N - 1$ independent translational degrees of freedom per chain while leaving pairwise monomer–solvent contact enthalpy intact. That $1/N$ entropic suppression shifts phase separation in polymer solutions to dilute polymer volume fractions $\phi_c \sim N^{-1/2}$ and drives upper or lower critical solution temperatures toward a universal long-chain limit known as the Flory theta temperature $\Theta$.
#
# A negative free energy of mixing $\Delta\bar{F}_{\mathrm{mix}}(\phi) < 0$ is frequently mistaken for single-phase stability. In fact, global phase equilibrium is governed by the lower convex hull of $\Delta\bar{F}_{\mathrm{mix}}(\phi)$: whenever $\chi > \chi_c$, a straight common-tangent chord connecting a very dilute supernatant phase $\phi'$ and a concentrated polymer-rich phase $\phi''$ lowers the total system free energy below the homogeneous curve. Computing $(\phi', \phi'')$ reliably across practical quench depths requires log-coordinate parameterization so floating-point underflow near $\phi' \to 0$ or catastrophic cancellation near $\phi'' \to 1$ cannot stall the solver.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Derive the Flory–Huggins free energy per site $f(\phi) = \Delta\bar{F}_{\mathrm{mix}}/(k_B T)$, prove from $f''(\phi) = 0$ and $f'''(\phi_c) = 0$ that $\phi_c = (1 + \sqrt{N})^{-1}$ and $\chi_c = \frac{1}{2}(1 + N^{-1/2})^2$, establish the exact equivalence between equal exchange chemical potentials and common-tangent geometry, formulate lever-rule mass conservation, and derive the Shultz–Flory $1/T_c$ critical-temperature scaling law.
# - **Algorithmic:** Implement an underflow-immune log-coordinate common-tangent solver in $u = \ln\phi'$ and $v = \ln(1 - \phi'')$ using `math.log1p` and `math.expm1`, alongside cancellation-free spinodal gap formulas and `polyphys.solutions`.
# - **Verification:** Cross-check log-coordinate binodals against `polyphys.solutions.binodal` and equal solvent/polymer exchange chemical potentials to machine precision, verify lever-rule mass and free-energy conservation, and construct multi-molar-mass UCST coexistence curves for polystyrene in cyclohexane with $v_{\mathrm{site}} = 108.7\ \mathrm{cm^3\ mol^{-1}}$ and $\Theta = 34.4\ ^{\circ}\mathrm{C}$.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider an incompressible lattice of $n_{\mathrm{tot}} = n_s + N n_p$ sites, each of molar volume $v_{\mathrm{site}} = V_1$ equal to one solvent molecule, occupied by $n_s$ single-site solvent molecules and $n_p$ monodisperse polymer chains of $N = M / (\rho_p v_{\mathrm{site}})$ connected segments.
#
# **Step 1 — Combinatorial entropy asymmetry and Flory–Huggins free energy.** Defining the polymer volume fraction $\phi = N n_p / n_{\mathrm{tot}}$ and solvent volume fraction $1 - \phi = n_s / n_{\mathrm{tot}}$, mean-field lattice counting yields the combinatorial entropy of mixing per site $\Delta\bar{S}_{\mathrm{mix}}/k_B = -(\phi/N)\ln\phi - (1 - \phi)\ln(1 - \phi)$, where the internal conformational entropy of ideal chains cancels between the pure amorphous reference state and the mixture. Adding the mean-field monomer–solvent contact enthalpy $\Delta\bar{U}_{\mathrm{mix}}/(k_B T) = \chi \phi(1 - \phi)$ gives the dimensionless Flory–Huggins free energy of mixing per site:
#
# $$f(\phi) \equiv \frac{\Delta\bar{F}_{\mathrm{mix}}(\phi)}{k_B T} = \frac{\phi}{N}\ln\phi + (1 - \phi)\ln(1 - \phi) + \chi \phi(1 - \phi), \qquad 0 < \phi < 1. \tag{5.1}$$
#
# For $N \gg 1$, the polymer translational term $(\phi/N)\ln\phi$ is reduced by $1/N$ relative to the solvent term $(1 - \phi)\ln(1 - \phi)$, breaking $\phi \leftrightarrow 1 - \phi$ symmetry.
#
# **Step 2 — Local curvature, spinodal stability limit, and critical point.** Against small spatially uniform composition fluctuations $\phi \pm \delta\phi$ conserving mean composition, the free-energy change per site is $\frac{1}{2}f''(\phi)(\delta\phi)^2 + O((\delta\phi)^4)$. A homogeneous phase is locally unstable to spontaneous spinodal decomposition whenever $f''(\phi) < 0$; setting $f''(\phi) = 0$ defines the spinodal boundary:
#
# $$f'(\phi) = \frac{\ln\phi + 1}{N} - \ln(1 - \phi) - 1 + \chi(1 - 2\phi), \qquad f''(\phi) = \frac{1}{N\phi} + \frac{1}{1 - \phi} - 2\chi = 0 \implies \chi_s(\phi) = \frac{1}{2}\left(\frac{1}{N\phi} + \frac{1}{1 - \phi}\right). \tag{5.2}$$
#
# The critical point $(\phi_c, \chi_c)$ lies at the minimum of $\chi_s(\phi)$, where $f''(\phi_c) = 0$ and $f'''(\phi_c) = -1/(N\phi_c^2) + 1/(1 - \phi_c)^2 = 0$. Solving $(1 - \phi_c)/\phi_c = \sqrt{N}$ yields
#
# $$\phi_c = \frac{1}{1 + \sqrt{N}}, \qquad \chi_c = \chi_s(\phi_c) = \frac{1}{2}\left(1 + \frac{1}{\sqrt{N}}\right)^2 = \frac{1}{2} + \frac{1}{\sqrt{N}} + \frac{1}{2N}. \tag{5.3}$$
#
# As $N \to \infty$, $\phi_c \sim N^{-1/2} \to 0$ and $\chi_c \to 1/2^{+}$, identifying $\chi = 1/2$ as the critical point of an infinitely long chain.
#
# **Step 3 — Exchange chemical potentials and common-tangent binodal equivalence.** From the extensive free energy $F_{\mathrm{mix}}/(k_B T) = (n_s + N n_p) f(\phi)$ with $\partial\phi/\partial n_s = -\phi / n_{\mathrm{tot}}$ and $\partial\phi/\partial n_p = N(1 - \phi)/n_{\mathrm{tot}}$, differentiating with respect to $n_s$ and $n_p$ produces the solvent and per-segment polymer chemical potentials relative to their pure reference states:
#
# $$\frac{\Delta\mu_s(\phi)}{k_B T} = f(\phi) - \phi f'(\phi) = \ln(1 - \phi) + \left(1 - \frac{1}{N}\right)\phi + \chi\phi^2, \tag{5.4}$$
#
# $$\frac{\Delta\mu_p(\phi)}{N k_B T} = f(\phi) + (1 - \phi) f'(\phi) = \frac{\ln\phi}{N} - \left(1 - \frac{1}{N}\right)(1 - \phi) + \chi(1 - \phi)^2. \tag{5.5}$$
#
# Geometrically, $g(\phi) \equiv f(\phi) - \phi f'(\phi)$ is the vertical intercept at $\phi = 0$ of the tangent line to $f$ at $\phi$, while $f(\phi) + (1 - \phi)f'(\phi) = g(\phi) + f'(\phi)$ is its intercept at $\phi = 1$. Therefore, two-phase coexistence between a dilute phase $\phi'$ and concentrated phase $\phi''$, requiring $\Delta\mu_s(\phi') = \Delta\mu_s(\phi'')$ and $\Delta\mu_p(\phi') = \Delta\mu_p(\phi'')$, holds if and only if both compositions share a single common tangent line:
#
# $$f'(\phi') = f'(\phi''), \qquad g(\phi') \equiv f(\phi') - \phi' f'(\phi') = f(\phi'') - \phi'' f'(\phi'') \equiv g(\phi''). \tag{5.6}$$
#
# **Step 4 — Lever rule and Shultz–Flory UCST relation.** Any overall feed composition $\phi_0 \in (\phi', \phi'')$ demixes at equilibrium into volume fraction $w'$ of dilute phase $\phi'$ and volume fraction $w'' = 1 - w'$ of concentrated phase $\phi''$ determined by polymer mass conservation $w'\phi' + w''\phi'' = \phi_0$:
#
# $$w' = \frac{\phi'' - \phi_0}{\phi'' - \phi'}, \qquad w'' = \frac{\phi_0 - \phi'}{\phi'' - \phi'}, \qquad f_{\mathrm{eq}}(\phi_0) = w' f(\phi') + w'' f(\phi'') < f(\phi_0). \tag{5.7}$$
#
# Parameterizing temperature dependence as $\chi(T) = A + B/T = \frac{1}{2} - \psi_1(1 - \Theta / T)$ with entropy-of-dilution parameter $\psi_1 = \frac{1}{2} - A$ and theta temperature $\Theta = B / (\frac{1}{2} - A)$, equating $\chi(T_c) = \chi_c$ from Eq. (5.3) yields the Shultz and Flory (1952) linear extrapolation law:
#
# $$\frac{1}{T_c} = \frac{1}{\Theta}\left[1 + \frac{1}{\psi_1}\left(\frac{1}{\sqrt{N}} + \frac{1}{2N}\right)\right]. \tag{5.8}$$
#
# For polystyrene in cyclohexane with $v_{\mathrm{site}} = 108.7\ \mathrm{cm^3\ mol^{-1}}$ and $\rho_{\mathrm{PS}} = 1.05\ \mathrm{g\ cm^{-3}}$, `CHI_PARAMETERS[("PS", "cyclohexane")]` gives $A = 0.2035$ and $B = 91.2\ \mathrm{K}$, corresponding to $\psi_1 = 0.2965$ and $\Theta \approx 307.6\ \mathrm{K}$, or $34.4\ ^{\circ}\mathrm{C}$.
#
# | Symbol | Physical Meaning | SI / Working Unit |
# |---|---|---|
# | $\phi, 1 - \phi$ | Polymer and solvent lattice volume fractions | Dimensionless |
# | $N = M / (\rho_p v_{\mathrm{site}})$ | Chain length in solvent-sized lattice sites | Dimensionless |
# | $v_{\mathrm{site}}$ | Molar volume of one lattice site (one solvent molecule) | $\mathrm{cm^3\ mol^{-1}}$ |
# | $\chi(T) = A + B/T$ | Flory monomer–solvent interaction parameter | Dimensionless |
# | $f(\phi) = \Delta\bar{F}_{\mathrm{mix}}/(k_B T)$ | Dimensionless Helmholtz free energy of mixing per site | Dimensionless |
# | $\phi_c, \chi_c$ | Critical polymer volume fraction and critical $\chi$ | Dimensionless |
# | $\phi', \phi''$ | Coexisting dilute and concentrated binodal volume fractions | Dimensionless |
# | $\phi_{s1}, \phi_{s2}$ | Lower and upper spinodal stability boundaries where $f''(\phi) = 0$ | Dimensionless |
# | $\Theta, \psi_1$ | Flory theta temperature where $\chi(\Theta) = 1/2$ and dilution entropy parameter | $\mathrm{K}$ or $^{\circ}\mathrm{C}$, Dimensionless |
#
# ## 3. Inside the Algorithm
#
# Solving Eq. (5.6) directly in $(\phi', \phi'')$ fails rapidly as chain length or quench depth increases: at $\chi = 0.85$ and $N = 200$, $\phi' \approx 3 \times 10^{-16}$ approaches IEEE-754 machine epsilon, and at $\chi = 1.6, N = 200$ it drops below $10^{-50}$, while concentrated branches in strongly segregated systems approach $1$ within $10^{-16}$ where `1.0 - phi` rounds to zero. Parameterizing the dilute branch outside the lower spinodal by $u = \ln\phi' \in (-\infty, \ln\phi_{s1})$ and the concentrated branch outside the upper spinodal by $v = \ln(1 - \phi'') \in (-\infty, \ln(1 - \phi_{s2}))$ eliminates both precision walls. For each trial $u$, `df_lower(u)` sets the target tangent slope $s = f'(\phi')$; monotonic bisection on `df_upper(v) = s` locates the unique concentrated partner $v(u)$ with $f''(\phi'') > 0$, reducing Eq. (5.6) to a 1D bracketed root search on the intercept residual $R(u) = g_{\mathrm{upper}}(v(u)) - g_{\mathrm{lower}}(u) = 0$.
#
# > **Numerical Watch-Outs:**
# > - **Log-coordinate `log1p` and `expm1` evaluation:** Computing `math.log(1.0 - math.exp(u))` loses precision when $\lvert u \rvert$ is small or moderate; always use `math.log1p(-math.exp(u))` on the dilute branch and recover $\phi'' = -\operatorname{expm1}(v) = 1 - e^v$ via `-math.expm1(v)` on the concentrated branch.
# > - **Slope-domain feasibility bracket $u_{\mathrm{min}}$:** Not every dilute $u < \ln\phi_{s1}$ has a matching slope on the concentrated branch $(\phi_{s2}, 1)$, because $f'(\phi'')$ reaches a finite minimum at the upper spinodal $v_{s2} = \ln(1 - \phi_{s2})$. Before bisecting $R(u) = 0$, first solve $f'(e^{u_{\mathrm{min}}}) = f'(\phi_{s2})$ so $v(u)$ is guaranteed well-defined throughout $(u_{\mathrm{min}}, \ln\phi_{s1})$.
# > - **Near-critical Landau conditioning:** Within $\phi_{s2} - \phi_{s1} < 10^{-5}\min(\phi_{s1}, 1 - \phi_{s2})$ of $\chi_c$, both $f'(\phi)$ and $g(\phi)$ flatten cubically; using the exact fourth-order Landau expansion $\phi'' - \phi' = \sqrt{3}(\phi_{s2} - \phi_{s1})$ avoids dividing near-zero residuals.

# %%
import math
from polyphys import FloryHuggins, solutions
from polyphys.polymers import CHI_PARAMETERS


def _bisect_1d(fn, lo: float, hi: float, tol: float = 1.0e-13) -> float:
    flo = fn(lo)
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        if hi - lo <= tol * max(1.0, abs(mid)):
            return mid
        fmid = fn(mid)
        if flo * fmid <= 0.0:
            hi = mid
        else:
            lo, flo = mid, fmid
    return 0.5 * (lo + hi)


def solve_binodal_log(N: float, chi: float) -> tuple[float, float]:
    _, chi_c = solutions.critical_point(N)
    if chi <= chi_c:
        raise ValueError("chi must exceed chi_c for two-phase coexistence.")
    phi_s1, phi_s2 = solutions.spinodal_compositions(N, chi)
    psi_s2 = 1.0 - phi_s2

    def df_low(u: float) -> float:
        p = math.exp(u)
        return (u + 1.0) / N - (math.log1p(-p) + 1.0) + chi * (1.0 - 2.0 * p)

    def df_high(v: float) -> float:
        psi = math.exp(v)
        return (math.log1p(-psi) + 1.0) / N - (v + 1.0) + chi * (2.0 * psi - 1.0)

    def g_low(u: float) -> float:
        p = math.exp(u)
        return math.log1p(-p) + (1.0 - 1.0 / N) * p + chi * p * p

    def g_high(v: float) -> float:
        p = -math.expm1(v)
        return v + (1.0 - 1.0 / N) * p + chi * p * p

    v_s2 = math.log(psi_s2)
    u_hi = math.log(phi_s1)

    def match_v(slope: float) -> float:
        v_lo = min(v_s2 - 1.0, -1.0)
        while df_high(v_lo) < slope:
            v_lo *= 2.0
        return _bisect_1d(lambda vv: df_high(vv) - slope, v_lo, v_s2)

    slope_min = df_high(v_s2)
    u_floor = min(u_hi - 1.0, -1.0)
    while df_low(u_floor) > slope_min:
        u_floor *= 2.0
    u_min = _bisect_1d(lambda uu: df_low(uu) - slope_min, u_floor, u_hi)
    eps = 1.0e-10 * max(1.0, abs(u_min))
    u_star = _bisect_1d(lambda uu: g_high(match_v(df_low(uu))) - g_low(uu), u_min + eps, u_hi - 1.0e-12)
    v_star = match_v(df_low(u_star))
    return math.exp(u_star), -math.expm1(v_star)


# Verify log-coordinate common-tangent solver against polyphys.solutions across moderate to strong segregation
for N_test, chi_test in [(10.0, 1.55), (100.0, 0.70), (250.0, 0.95), (500.0, 1.25)]:
    b_our = solve_binodal_log(N_test, chi_test)
    b_lib = solutions.binodal(N_test, chi_test)
    assert np.allclose(b_our, b_lib, rtol=1.0e-10, atol=1.0e-14)
    dmu_s1 = solutions.solvent_chemical_potential(b_our[0], N_test, chi_test)
    dmu_s2 = solutions.solvent_chemical_potential(b_our[1], N_test, chi_test)
    dmu_p1 = solutions.polymer_chemical_potential(b_our[0], N_test, chi_test) / N_test
    dmu_p2 = solutions.polymer_chemical_potential(b_our[1], N_test, chi_test) / N_test
    assert abs(dmu_s1 - dmu_s2) < 1.0e-11 and abs(dmu_p1 - dmu_p2) < 1.0e-11

# Verify lever rule mass conservation and convex-hull free energy reduction
fh_demo = FloryHuggins(N=100.0, chi=0.75)
phi0_demo = 0.12
p_lo, p_hi, w_lo, w_hi = fh_demo.phase_fractions(phi0_demo)
assert np.isclose(w_lo + w_hi, 1.0, atol=1.0e-15)
assert np.isclose(w_lo * p_lo + w_hi * p_hi, phi0_demo, atol=1.0e-15)
f_demixed = w_lo * fh_demo.free_energy(p_lo) + w_hi * fh_demo.free_energy(p_hi)
assert f_demixed < fh_demo.free_energy(phi0_demo)

# Verify PS / cyclohexane critical points and Shultz-Flory extrapolation
ps_cyc = CHI_PARAMETERS[("PS", "cyclohexane")]
rho_ps, v_site_cyc = 1.05, 108.7  # g/cm^3, cm^3/mol
theta_exact = ps_cyc.theta_temperature
psi1_exact = 0.5 - ps_cyc.A
sf_masses = np.array([4.36e4, 8.9e4, 2.5e5, 1.27e6])
sf_N = sf_masses / (rho_ps * v_site_cyc)
sf_Tc = np.array([ps_cyc.B / (solutions.critical_point(float(Nv))[1] - ps_cyc.A) for Nv in sf_N])
sf_x = 1.0 / np.sqrt(sf_N) + 1.0 / (2.0 * sf_N)
sf_slope, sf_intercept = np.polyfit(sf_x, 1.0 / sf_Tc, 1)
theta_rec = 1.0 / sf_intercept
psi1_rec = sf_intercept / sf_slope
assert np.isclose(theta_rec, theta_exact, rtol=1.0e-13)
assert np.isclose(psi1_rec, psi1_exact, rtol=1.0e-13)

print(
    f"N = 500, chi = 1.25 binodal: phi' = {solve_binodal_log(500.0, 1.25)[0]:.3e}, "
    f"phi'' = {solve_binodal_log(500.0, 1.25)[1]:.6f} | "
    f"Lever-rule Delta f = {f_demixed - fh_demo.free_energy(phi0_demo):.4e} k_B T | "
    f"PS/cyclohexane Theta = {theta_rec - 273.15:.1f} degC ({theta_rec:.2f} K), psi_1 = {psi1_rec:.4f}"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 5.1(a) illustrates the common-tangent construction directly on $\Delta\bar{F}_{\mathrm{mix}}(\phi)/(k_B T)$ for $N = 10$ and $\chi = 1.55$, well above $\chi_c \approx 0.866$, partitioning composition space into globally stable single-phase regions outside $[\phi', \phi'']$, metastable nucleation-and-growth zones where $f''(\phi) > 0$ inside the binodal, and the locally unstable spinodal zone $[\phi_{s1}, \phi_{s2}]$ where $f''(\phi) < 0$. Figure 5.1(b) maps the multi-molar-mass UCST phase diagram of polystyrene in cyclohexane with $v_{\mathrm{site}} = 108.7\ \mathrm{cm^3\ mol^{-1}}$ and $\Theta = 34.4\ ^{\circ}\mathrm{C}$ across $M \in \{43.6, 89, 250, 1270\}\ \mathrm{kg\ mol^{-1}}$, showing the critical point $(\phi_c, T_c)$ migrating toward $(0, \Theta)$ as chain length grows.

# %%
N_fig, chi_fig = 10.0, 1.55
phi_grid = np.linspace(1.0e-4, 1.0 - 1.0e-4, 600)
f_grid = np.array([solutions.free_energy_of_mixing(float(p), N_fig, chi_fig) for p in phi_grid])
b1, b2 = solve_binodal_log(N_fig, chi_fig)
s1, s2 = solutions.spinodal_compositions(N_fig, chi_fig)
fb1 = solutions.free_energy_of_mixing(b1, N_fig, chi_fig)
fb2 = solutions.free_energy_of_mixing(b2, N_fig, chi_fig)
slope_ct = (fb2 - fb1) / (b2 - b1)
tangent_line = fb1 + slope_ct * (phi_grid - b1)
fs1 = solutions.free_energy_of_mixing(s1, N_fig, chi_fig)
fs2 = solutions.free_energy_of_mixing(s2, N_fig, chi_fig)

# Verify strictly concave curvature inside spinodal and common-tangent optimality
inner_mask = (phi_grid > b1 + 1.0e-3) & (phi_grid < b2 - 1.0e-3)
assert np.all(f_grid[inner_mask] > tangent_line[inner_mask])

fig, axes = figure(1, 2)

axes[0].axvspan(b1, s1, color=COLORS["ice"], alpha=0.85, zorder=0, label="metastable")
axes[0].axvspan(s2, b2, color=COLORS["ice"], alpha=0.85, zorder=0)
axes[0].axvspan(s1, s2, color=COLORS["peach"], alpha=0.90, zorder=0, label="unstable, $f'' < 0$")
axes[0].axhline(0.0, color="#999999", ls=":", lw=0.8)
axes[0].plot(phi_grid, f_grid, "-", color=COLORS["cobalt"], lw=1.9, label=r"$\Delta\bar{F}_{\mathrm{mix}} / (k_B T)$")
axes[0].plot(phi_grid, tangent_line, "--", color=COLORS["crimson"], lw=1.5, label="common tangent")
axes[0].plot([b1, b2], [fb1, fb2], "o", color=COLORS["crimson"], ms=5.2, zorder=4)
axes[0].plot([s1, s2], [fs1, fs2], "s", mfc="white", mec=COLORS["indigo"], mew=1.3, ms=4.8, zorder=4)
axes[0].text(b1 + 0.02, fb1 - 0.024, r"$\phi'$", fontsize=8.2, color=COLORS["crimson"])
axes[0].text(b2 - 0.075, fb2 + 0.015, r"$\phi''$", fontsize=8.2, color=COLORS["crimson"])
axes[0].set(
    xlabel=r"polymer volume fraction $\phi$",
    ylabel=r"$\Delta\bar{F}_{\mathrm{mix}} / (k_B T)$",
    xlim=(0.0, 1.0),
    ylim=(-0.135, 0.072),
)
axes[0].legend(loc="upper right", fontsize=7.5)
panel_label(axes[0], "(a)", x=0.03, y=0.95)

cols_m = palette(len(sf_masses))
max_chem_pot_gap = 0.0
for M_val, N_val, Tc_val, col in zip(sf_masses, sf_N, sf_Tc, cols_m):
    phi_c_val, _ = solutions.critical_point(float(N_val))
    dT_quench = np.geomspace(0.01, 18.0, 48)
    t_arr, blo, bhi, slo, shi = [], [], [], [], []
    for dT_v in dT_quench:
        T_v = float(Tc_val - dT_v)
        chi_v = ps_cyc.chi(T_v)
        bv = solutions.binodal(float(N_val), chi_v)
        sv = solutions.spinodal_compositions(float(N_val), chi_v)
        if bv is None or sv is None:
            continue
        gap_s = abs(
            solutions.solvent_chemical_potential(bv[0], float(N_val), chi_v)
            - solutions.solvent_chemical_potential(bv[1], float(N_val), chi_v)
        )
        max_chem_pot_gap = max(max_chem_pot_gap, gap_s)
        t_arr.append(T_v - 273.15)
        blo.append(bv[0])
        bhi.append(bv[1])
        slo.append(sv[0])
        shi.append(sv[1])
    t_arr = np.array(t_arr)
    tc_c = float(Tc_val - 273.15)
    phi_bin_curve = np.r_[blo[::-1], phi_c_val, bhi]
    phi_sp_curve = np.r_[slo[::-1], phi_c_val, shi]
    t_curve = np.r_[t_arr[::-1], tc_c, t_arr]
    axes[1].plot(phi_bin_curve, t_curve, "-", color=col, lw=1.7, label=f"{M_val / 1.0e3:g} kg/mol")
    axes[1].plot(phi_sp_curve, t_curve, "--", color=col, lw=1.0)
    axes[1].plot(phi_c_val, tc_c, "o", color=col, ms=4.2, zorder=4)

assert max_chem_pot_gap < 1.0e-10
theta_c = theta_exact - 273.15
axes[1].axhline(theta_c, color="#555555", ls=":", lw=1.0)
axes[1].text(0.145, theta_c + 1.1, rf"$\Theta = {theta_c:.1f}\ ^\circ$C", fontsize=7.8, color="#444444")
axes[1].set(
    xlabel=r"PS volume fraction $\phi$",
    ylabel=r"temperature $T\ (^\circ\mathrm{C})$",
    xlim=(0.0, 0.30),
    ylim=(-22.0, 39.0),
)
axes[1].legend(loc="lower right", fontsize=7.5)
panel_label(axes[1], "(b)", x=0.03, y=0.95)

show_figure(fig, "05_flory_huggins_phase_diagram")

# %% [markdown]
# **Figure 5.1.** (a) Dimensionless Flory–Huggins free energy of mixing per site $\Delta\bar{F}_{\mathrm{mix}}(\phi)/(k_B T)$ for $N = 10$ and $\chi = 1.55$, showing the common-tangent chord connecting coexisting binodal compositions $\phi'$ and $\phi''$ (filled crimson circles), the spinodal inflection points $\phi_{s1}$ and $\phi_{s2}$ (open indigo squares), the shaded pale-ice metastable regions, and the shaded pale-peach spinodal instability region where $f''(\phi) < 0$. (b) Multi-molar-mass UCST phase diagram of polystyrene in cyclohexane with $v_{\mathrm{site}} = 108.7\ \mathrm{cm^3\ mol^{-1}}$ and $\chi(T) = 0.2035 + 91.2/T$ for $M \in \{43.6, 89, 250, 1270\}\ \mathrm{kg\ mol^{-1}}$, showing solid binodals, dashed spinodals, and critical points converging upward and leftward toward $\Theta = 34.4\ ^{\circ}\mathrm{C}$.
#
# ### How to Read Figure 5.1
# - **Panel (a) convex-hull thermodynamics (Tier 1 — Independent Numerical Verification):** Even where $\Delta\bar{F}_{\mathrm{mix}}(\phi) < 0$ around $\phi \approx 0.60$, any homogeneous state inside $(\phi', \phi'')$ lies strictly above the dashed common tangent and lowers its total free energy by phase-separating according to Eq. (5.7). Inside the pale-ice bands $[\phi', \phi_{s1})$ and $(\phi_{s2}, \phi'']$, $f''(\phi) > 0$ creates a nucleation barrier; inside the pale-peach band $(\phi_{s1}, \phi_{s2})$, $f''(\phi) < 0$ triggers barrierless spinodal decomposition.
# - **Panel (b) PS/cyclohexane UCST asymmetry (Tier 1 — Independent Numerical Verification):** Across all four molar masses and 48 quench temperatures per curve, the log-coordinate common-tangent solver satisfies $\lvert\Delta\mu_s(\phi') - \Delta\mu_s(\phi'')\rvert < 10^{-10} k_B T$. Notice how small $\phi'$ becomes just a few kelvins below $T_c$: almost pure solvent coexists with a semidilute/concentrated polymer-rich phase $\phi'' \approx 0.15\text{--}0.28$, which is the basis of polymer purification and molar-mass fractionation by nonsolvent precipitation.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Two conceptual distinctions prevent common errors when interpreting polymer solution phase diagrams:
#
# 1. **Negative $\Delta\bar{F}_{\mathrm{mix}}$ versus local and global stability:** Comparing $f(\phi_0)$ against $0$ only tests whether a homogeneous mixture has lower free energy than completely pure unmixed components at $\phi = 0$ and $\phi = 1$. Global stability tests whether $f(\phi_0)$ lies on its own lower convex hull; whenever $f(\phi)$ develops non-convex curvature, partial demixing into $(\phi', \phi'')$ beats both pure separation and homogeneous mixing.
# 2. **UCST versus LCST sign of $B$ in $\chi(T) = A + B/T$:** When $B > 0$ (net endothermic monomer–solvent contacts, as in PS/cyclohexane), cooling increases $\chi$ and causes demixing below an upper critical solution temperature (UCST). When $B < 0$ (specific hydrogen-bonding or equation-of-state free-volume effects, as in aqueous poly(ethylene oxide) or PS/PVME blends), heating increases $\chi$ and causes demixing above a lower critical solution temperature (LCST).
#
# > **Self-Check Question 1:** Why is the dilute coexisting phase $\phi'$ in a long-chain polymer solution orders of magnitude closer to pure solvent with $\phi' \ll 1$ than the concentrated phase $\phi''$ is to pure polymer where $1 - \phi'' = O(1)$?
# >
# > *Answer:* Transferring one polymer chain of $N$ segments into the dilute phase gains translational entropy $\sim k_B \ln(1/\phi')$ for the entire chain while paying an enthalpic contact penalty $\sim N \chi k_B T$ across all $N$ segments, forcing $\phi' \sim \exp[-c(\chi) N]$ to become exponentially small in $N$. Conversely, transferring a single-site solvent molecule into the polymer-rich phase gains full translational entropy $\sim k_B \ln[1/(1 - \phi'')]$ while paying only $O(\chi k_B T)$ for one site, allowing significant solvent swelling of order $1 - \phi'' \sim 0.5\text{--}0.8$ in the concentrated phase.
#
# > **Self-Check Question 2:** Why cannot local minimization of $f'(\phi) = 0$ locate the binodal compositions of an asymmetric polymer solution with $N > 1$, even though $f'(\phi) = 0$ works for a symmetric binary mixture with $N_A = N_B$?
# >
# > *Answer:* When $N_A = N_B$, $f(\phi) = f(1 - \phi)$ is symmetric about $\phi = 1/2$, so the common tangent connecting the two equal-depth minima is horizontal with $f'(\phi') = f'(\phi'') = 0$. For $N > 1$, $f(\phi)$ is tilted strongly toward $\phi''$, so the common-tangent slope $f'(\phi') = f'(\phi'')$ is strictly nonzero; points where $f'(\phi) = 0$ do not share equal tangent intercepts $f(\phi) - \phi f'(\phi)$ and therefore violate solvent chemical-potential equality Eq. (5.4).
#
# ## 6. Exercises
#
# 1. **Verify:** Perform a Shultz–Flory analysis across six polystyrene molar masses $M \in \{20, 43.6, 89, 250, 1270, 10000\}\ \mathrm{kg\ mol^{-1}}$ in cyclohexane with $v_{\mathrm{site}} = 108.7\ \mathrm{cm^3\ mol^{-1}}$ and $\rho_{\mathrm{PS}} = 1.05\ \mathrm{g\ cm^{-3}}$ by locating each critical temperature $T_c$ via independent numerical maximization of the spinodal curve $T_s(\phi)$, verifying recovery of $\Theta$ and $\psi_1$ from Eq. (5.8), and verifying the mean-field coexistence-width critical exponent $\phi'' - \phi' \propto (T_c - T)^{\beta}$ with $\beta = 1/2$ for $T_c - T \in [3\ \mathrm{mK}, 0.1\ \mathrm{K}]$.
# 2. **Diagnose:** At strong segregation $\chi = 1.40$ for $N = 200$ where $\chi N = 280$, compute $(\phi', \phi'')$ using `solutions.binodal` (log-coordinate parameterization) and demonstrate why a naive uniform linear grid search or direct evaluation of `1.0 + (phi' - 1.0)` in linear $\phi$ fails when $\phi'$ falls below IEEE-754 machine epsilon $\epsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$.
# 3. **Extend:** For polystyrene of $M = 250\ \mathrm{kg\ mol^{-1}}$ in cyclohexane at overall feed volume fraction $\phi_0 = 0.025$, track the lever-rule volume fraction $w''(T)$ of the polymer-rich phase and the fraction of total polymer mass $w''(T)\phi''(T)/\phi_0$ captured in the precipitate across quench depths $\Delta T = T_c - T \in [0.5, 15.0]\ \mathrm{K}$.
#
# [Executed worked solutions](../../solutions/part2_solutions_blends/05_flory_huggins_phase_equilibria_solutions.ipynb) · [Notation](../../docs/notation.md)
