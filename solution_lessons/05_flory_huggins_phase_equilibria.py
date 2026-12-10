# %% [markdown]
# # 05 · Worked Solutions: Flory–Huggins Lattice Thermodynamics and Phase Equilibria
#
# **Companion lesson:** [05_flory_huggins_phase_equilibria.ipynb](../../notebooks/part2_solutions_blends/05_flory_huggins_phase_equilibria.ipynb)
#
# ## 1. Verify: Shultz–Flory $\Theta$ extrapolation and mean-field critical exponent $\beta = 1/2$
#
# **Mathematical Strategy:** Maximizing the spinodal temperature $T_s(\phi) = B / [\chi_s(\phi) - A]$ numerically over $\phi \in (0, 0.5)$ without invoking Eq. (5.3) independently locates $(\phi_c, T_c)$ for each molar mass. Regressing $1/T_c$ against $x_{\mathrm{SF}} = 1/\sqrt{N} + 1/(2N)$ recovers intercept $1/\Theta$ and slope $1/(\Theta \psi_1)$. Expanding $f(\phi_c + \delta\phi)$ to fourth order in $\delta\phi$ near $T_c$ yields $\phi'' - \phi' \propto (T_c - T)^{1/2}$, giving the exact mean-field Landau order-parameter exponent $\beta = 1/2$.

# %%
import math
from polyphys import FloryHuggins, solutions
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solvers import minimize_scalar

ps_cyc = CHI_PARAMETERS[("PS", "cyclohexane")]
rho_ps, v_site = 1.05, 108.7
masses_sf = np.array([2.0e4, 4.36e4, 8.9e4, 2.5e5, 1.27e6, 1.0e7])
N_sf = masses_sf / (rho_ps * v_site)

Tc_num_list, beta_list = [], []
for N_val in N_sf:
    phi_c_exact, chi_c_exact = solutions.critical_point(float(N_val))
    Tc_exact = ps_cyc.B / (chi_c_exact - ps_cyc.A)
    phi_c_num = minimize_scalar(
        lambda p, nv=float(N_val): -(ps_cyc.B / (solutions.spinodal_chi(p, nv) - ps_cyc.A)),
        1.0e-5,
        0.5,
        tol=1.0e-12,
    )
    Tc_num = ps_cyc.B / (solutions.spinodal_chi(phi_c_num, float(N_val)) - ps_cyc.A)
    assert np.isclose(phi_c_num, phi_c_exact, rtol=1.0e-6)
    assert np.isclose(Tc_num, Tc_exact, rtol=1.0e-10)
    Tc_num_list.append(Tc_num)

    dT_near = np.geomspace(3.0e-3, 8.0e-2, 14)
    widths = []
    for dT_v in dT_near:
        bv = solutions.binodal(float(N_val), ps_cyc.chi(Tc_num - float(dT_v)))
        widths.append(bv[1] - bv[0])
    beta_est = float(np.polyfit(np.log(dT_near), np.log(widths), 1)[0])
    assert abs(beta_est - 0.5) < 4.0e-3
    beta_list.append(beta_est)

Tc_num_arr = np.array(Tc_num_list)
x_sf = 1.0 / np.sqrt(N_sf) + 1.0 / (2.0 * N_sf)
slope_sf, intercept_sf = np.polyfit(x_sf, 1.0 / Tc_num_arr, 1)
theta_fit = 1.0 / intercept_sf
psi1_fit = intercept_sf / slope_sf
assert np.isclose(theta_fit, ps_cyc.theta_temperature, rtol=1.0e-10)
assert np.isclose(psi1_fit, 0.5 - ps_cyc.A, rtol=1.0e-10)
print(
    f"Recovered Theta = {theta_fit:.3f} K ({theta_fit - 273.15:.2f} degC), psi_1 = {psi1_fit:.4f} | "
    f"Mean-field critical exponent beta across 6 masses = [{min(beta_list):.4f}, {max(beta_list):.4f}]"
)

# %% [markdown]
# ## 2. Diagnose: Overcoming IEEE-754 underflow at strong segregation $\chi N = 280$
#
# **Mathematical Strategy:** At $N = 200$ and $\chi = 1.40$, the dilute binodal volume fraction falls below $10^{-30}$, more than fourteen orders of magnitude smaller than IEEE-754 machine epsilon $\epsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$. Consequently, naive `1.0 - phi'` evaluates to `1.0` identically in floating-point subtraction, destroying any direct difference `(1.0 - phi') - 1.0`, whereas log-coordinate parameterization $u = \ln\phi'$ with `math.log1p(-phi')` preserves chemical-potential equality across forty decades of dilution.

# %%
N_strong, chi_strong = 200.0, 1.40
phi_dil, phi_conc = solutions.binodal(N_strong, chi_strong)
assert 0.0 < phi_dil < 1.0e-30
assert (1.0 - phi_dil) == 1.0  # IEEE-754 catastrophic absorption into unity

dmu_s_dil = solutions.solvent_chemical_potential(phi_dil, N_strong, chi_strong)
dmu_s_conc = solutions.solvent_chemical_potential(phi_conc, N_strong, chi_strong)
dmu_p_dil = solutions.polymer_chemical_potential(phi_dil, N_strong, chi_strong) / N_strong
dmu_p_conc = solutions.polymer_chemical_potential(phi_conc, N_strong, chi_strong) / N_strong
assert abs(dmu_s_dil - dmu_s_conc) < 1.0e-11
assert abs(dmu_p_dil - dmu_p_conc) < 1.0e-11

chi_scan = np.linspace(0.66, 1.50, 35)
log10_phi_dil = np.array([math.log10(solutions.binodal(N_strong, float(c))[0]) for c in chi_scan])
print(
    f"N = 200, chi = 1.40: phi' = {phi_dil:.3e} (1.0 - phi' == 1.0 in float64), phi'' = {phi_conc:.6f} | "
    f"|Delta mu_s| = {abs(dmu_s_dil - dmu_s_conc):.2e} k_B T, |Delta mu_p / N| = {abs(dmu_p_dil - dmu_p_conc):.2e} k_B T"
)

# %% [markdown]
# ## 3. Extend: Lever-rule polymer recovery by UCST precipitation
#
# **Mathematical Strategy:** For $M = 250\ \mathrm{kg\ mol^{-1}}$ with $N \approx 2190$ at overall feed volume fraction $\phi_0 = 0.025$, cooling by $\Delta T = T_c - T$ drives $\phi'(T) \to 0$ rapidly while concentrating the precipitate to $\phi''(T) \sim 0.15\text{--}0.33$. Although the precipitate volume fraction $w''(T) = (\phi_0 - \phi')/(\phi'' - \phi') \approx \phi_0 / \phi''$ shrinks as the gel deswells, the fraction of total polymer mass captured in the concentrated phase, $f_{\mathrm{poly}}(T) = w''(T)\phi''(T)/\phi_0$, climbs above $98.9\%$ by $\Delta T = 15\ \mathrm{K}$.

# %%
N_250 = 2.5e5 / (rho_ps * v_site)
_, chi_c_250 = solutions.critical_point(N_250)
Tc_250 = ps_cyc.B / (chi_c_250 - ps_cyc.A)
phi0_feed = 0.025
dT_grid = np.linspace(0.5, 15.0, 50)

w_conc_arr, poly_yield_arr = [], []
for dT_v in dT_grid:
    fh = FloryHuggins(N=N_250, chi=ps_cyc.chi(float(Tc_250 - dT_v)))
    plo, phi_hi, wlo, whi = fh.phase_fractions(phi0_feed)
    assert np.isclose(wlo * plo + whi * phi_hi, phi0_feed, atol=1.0e-15)
    w_conc_arr.append(whi)
    poly_yield_arr.append(whi * phi_hi / phi0_feed)

w_conc_arr = np.array(w_conc_arr)
poly_yield_arr = np.array(poly_yield_arr)
assert poly_yield_arr[-1] > 0.985
print(
    f"PS 250 kg/mol (T_c = {Tc_250 - 273.15:.2f} degC) at phi_0 = 0.025: "
    f"at Delta T = 5.0 K, w'' = {float(np.interp(5.0, dT_grid, w_conc_arr)):.3f}, "
    f"polymer recovery = {100.0 * float(np.interp(5.0, dT_grid, poly_yield_arr)):.2f}%"
)

fig, axes = figure(1, 2)
xx_line = np.linspace(0.0, float(x_sf.max()) * 1.08, 60)
axes[0].plot(x_sf, 1.0e3 / Tc_num_arr, "o", color=COLORS["crimson"], ms=5.0, label=r"spinodal maxima $T_c(M)$")
axes[0].plot(
    xx_line,
    1.0e3 * (intercept_sf + slope_sf * xx_line),
    "-",
    color=COLORS["cobalt"],
    lw=1.7,
    label=rf"Shultz–Flory fit, $\Theta = {theta_fit - 273.15:.1f}\ ^\circ$C",
)
axes[0].plot(0.0, 1.0e3 * intercept_sf, "s", color=COLORS["indigo"], ms=5.0)
axes[0].set(
    xlabel=r"$1/\sqrt{N} + 1/(2N)$",
    ylabel=r"$1000 / T_c\ (\mathrm{K^{-1}})$",
    xlim=(-0.004, float(x_sf.max()) * 1.12),
)
axes[0].legend(loc="upper left", fontsize=7.6)
panel_label(axes[0], "(a)", x=0.84, y=0.22)

axes[1].axhline(-15.65, color="#888888", ls=":", lw=0.9)
axes[1].text(0.68, -14.1, r"$\log_{10}\epsilon_{\mathrm{mach}} \approx -15.7$", fontsize=7.6, color="#555555")
for N_curve, col_c, ls_c in zip([50.0, 100.0, 200.0], palette(3), ["-", "--", "-."]):
    y_curve = np.array([math.log10(solutions.binodal(N_curve, float(c))[0]) for c in chi_scan])
    axes[1].plot(chi_scan, y_curve, ls_c, color=col_c, lw=1.7, label=rf"$N = {N_curve:.0f}$")
axes[1].set(
    xlabel=r"interaction parameter $\chi$",
    ylabel=r"dilute binodal $\log_{10}\phi'$",
    xlim=(0.66, 1.50),
    ylim=(-42.0, 0.0),
)
axes[1].legend(loc="lower left", fontsize=7.8)
panel_label(axes[1], "(b)", x=0.84, y=0.94)

show_figure(fig, "sol05_shultz_flory_and_strong_seg")

# %% [markdown]
# **Figure S5.1.** (a) Shultz–Flory critical-temperature extrapolation $1000/T_c$ versus $1/\sqrt{N} + 1/(2N)$ across six polystyrene molar masses $20\text{--}10^4\ \mathrm{kg\ mol^{-1}}$ in cyclohexane, recovering the intercept $\Theta = 34.4\ ^{\circ}\mathrm{C}$, or $307.6\ \mathrm{K}$, and dilution-entropy parameter $\psi_1 = 0.2965$. (b) Strong-segregation log-coordinate dilute binodal $\log_{10}\phi'(\chi)$ for $N \in \{50, 100, 200\}$, tracking equilibrium supernatant dilution smoothly twenty-five decades below the IEEE-754 double-precision subtraction floor $\log_{10}\epsilon_{\mathrm{mach}} \approx -15.7$.
