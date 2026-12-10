# %% [markdown]
# # 04 · Worked Solutions: Single-Chain Entropic Elasticity
#
# **Companion lesson:** [04_single_chain_elasticity_and_wlc.ipynb](../../notebooks/part1_chains_elasticity/04_single_chain_elasticity_and_wlc.ipynb)
#
# ## 1. Verify: Purely entropic thermoelasticity and Gough–Joule contraction
#
# **Mathematical Strategy:** Because $f_{\mathrm{FJC}}(x, T) = (k_B T / b)\mathcal{L}^{-1}(x / (N b))$ is strictly proportional to $T$ at fixed $x$, $(\partial f / \partial T)_x = f / T$ and the energetic tension $f_e = f - T(\partial f / \partial T)_x = 0$ identically. At fixed dead-load tension $f$, differentiating $x(f, T) = N b \mathcal{L}(y)$ with $y = f b / (k_B T)$ gives $(\partial x / \partial T)_f = -N b (y / T)\mathcal{L}'(y) < 0$. In the weak-force limit $y \ll 1$, $\mathcal{L}(y) \simeq y/3$ and $\mathcal{L}'(y) \simeq 1/3$, so the linear thermal expansion coefficient satisfies $\alpha_f = (1/x)(\partial x / \partial T)_f \to -1/T$, whereas finite extensibility reduces $\lvert\alpha_f\rvert$ below $1/T$ when $y \gtrsim 1$.

# %%
from polyphys.constants import K_B
from polyphys.single_chain import (
    fjc_extension,
    fjc_force,
    inverse_langevin,
    inverse_langevin_cohen,
    langevin,
    wlc_extension,
    wlc_force,
)

N_sol, b_sol = 100.0, 1.0
x_iso = 0.60 * N_sol * b_sol
temps_k = np.linspace(280.0, 360.0, 9)
dT = 0.25

f_iso = np.array([fjc_force(x_iso, N_sol, b_sol, float(T)) for T in temps_k])
dfdT_iso = np.array(
    [(fjc_force(x_iso, N_sol, b_sol, float(T + dT)) - fjc_force(x_iso, N_sol, b_sol, float(T - dT))) / (2.0 * dT) for T in temps_k]
)
f_energetic = f_iso - temps_k * dfdT_iso
assert np.max(np.abs(f_energetic) / f_iso) < 1.0e-13

T0 = 300.0
alpha_low = (
    (fjc_extension(0.05e-12, N_sol, b_sol, T0 + dT) - fjc_extension(0.05e-12, N_sol, b_sol, T0 - dT))
    / (2.0 * dT * fjc_extension(0.05e-12, N_sol, b_sol, T0))
)
alpha_high = (
    (fjc_extension(5.0e-12, N_sol, b_sol, T0 + dT) - fjc_extension(5.0e-12, N_sol, b_sol, T0 - dT))
    / (2.0 * dT * fjc_extension(5.0e-12, N_sol, b_sol, T0))
)
assert np.isclose(alpha_low, -1.0 / T0, rtol=1.0e-3)
assert -1.0 / T0 < alpha_high < 0.0
print(
    f"Max relative |f_e|/f across 280-360 K = {float(np.max(np.abs(f_energetic) / f_iso)):.2e} | "
    f"alpha_f(0.05 pN, 300 K) = {alpha_low:.5e} K^-1 (theory -1/T = {-1.0 / T0:.5e} K^-1) | "
    f"alpha_f(5.0 pN, 300 K) = {alpha_high:.5e} K^-1"
)

# %% [markdown]
# ## 2. Diagnose: Small-$y$ Langevin cancellation and Taylor-series failure near $u \to 1$
#
# **Mathematical Strategy:** Near $y \to 0$, IEEE-754 double precision carries $\epsilon_{\mathrm{mach}} \approx 2.22 \times 10^{-16}$, so forming $\coth y - 1/y$ loses roughly $2\log_{10}(1/y)$ significant digits and collapses completely once $y \le 10^{-8}$. Conversely, for $\mathcal{L}^{-1}(u)$ at large extension, the two-term Taylor expansion $3u + \frac{9}{5}u^3$ approaches a finite constant $24/5 = 4.8$ as $u \to 1^{-}$, underpredicting the diverging exact force by more than $90\%$ at $u = 0.98$, whereas Cohen's Padé approximant $u(3 - u^2)/(1 - u^2)$ preserves the exact $(1 - u)^{-1}$ pole with maximum relative error $4.94\%$ near $u = 0.80$.

# %%
y_tiny = np.geomspace(1.0e-9, 1.0e-1, 41)
L_ref = y_tiny / 3.0 - (y_tiny**3) / 45.0 + 2.0 * (y_tiny**5) / 945.0 - (y_tiny**7) / 4725.0
L_naive = 1.0 / np.tanh(y_tiny) - 1.0 / y_tiny
L_safe = np.array([langevin(float(yv)) for yv in y_tiny])

rel_err_naive = np.abs(L_naive - L_ref) / L_ref
rel_err_safe = np.abs(L_safe - L_ref) / L_ref
assert rel_err_naive[0] > 0.50
assert float(np.max(rel_err_safe[y_tiny < 1.0e-4])) < 1.0e-13
assert float(np.max(rel_err_safe)) < 2.0e-8

u_diag = np.linspace(0.02, 0.98, 241)
inv_exact = np.array([inverse_langevin(float(uv)) for uv in u_diag])
inv_cohen = np.array([inverse_langevin_cohen(float(uv)) for uv in u_diag])
inv_taylor2 = 3.0 * u_diag + 1.8 * (u_diag**3)

pct_cohen = 100.0 * (inv_cohen / inv_exact - 1.0)
pct_taylor2 = 100.0 * (inv_taylor2 / inv_exact - 1.0)
assert float(np.max(np.abs(pct_cohen))) < 5.0
assert pct_taylor2[-1] < -90.0
print(
    f"At y = 1e-9: naive Langevin rel error = {rel_err_naive[0]:.2e} vs guarded = {rel_err_safe[0]:.2e} | "
    f"At u = 0.98: Cohen error = {pct_cohen[-1]:+.2f}% vs 2-term Taylor error = {pct_taylor2[-1]:+.2f}%"
)

# %% [markdown]
# ## 3. Extend: Closed-form Marko–Siggia stretching work versus Gauss–Legendre quadrature
#
# **Mathematical Strategy:** Integrating Eq. (4.7) analytically with respect to $x = u L$ from $0$ to $u L$ yields the dimensionless Marko–Siggia Helmholtz free energy
#
# $$\frac{W_{\mathrm{WLC}}(u)}{k_B T} = \frac{L}{l_p}\int_0^u \left[\frac{1}{4(1 - u')^2} - \frac{1}{4} + u'\right] du' = \frac{L}{l_p}\left[\frac{1}{4(1 - u)} - \frac{1}{4} - \frac{u}{4} + \frac{u^2}{2}\right] = \frac{L}{l_p}\frac{u^2(3 - 2u)}{4(1 - u)}.$$
#
# Comparing this closed-form expression against 64-point Gauss–Legendre quadrature of `wlc_force` for $\lambda$-DNA with $L = 16.4\ \mathrm{\mu m}$, $l_p = 50\ \mathrm{nm}$, and $T = 298\ \mathrm{K}$ verifies exact work consistency across $u \in [0.05, 0.98]$.

# %%
L_dna, lp_dna, T_dna = 16400.0, 50.0, 298.0
kT_dna = K_B * T_dna
u_work = np.linspace(0.05, 0.98, 40)
gl_x, gl_w = np.polynomial.legendre.leggauss(64)

w_closed_kt = (L_dna / lp_dna) * (u_work**2) * (3.0 - 2.0 * u_work) / (4.0 * (1.0 - u_work))
w_quad_kt = []
for uv in u_work:
    xmax = float(uv * L_dna)
    pts = 0.5 * xmax * (gl_x + 1.0)
    f_pts = np.array([wlc_force(float(xp), L_dna, lp_dna, T_dna) for xp in pts])
    w_quad_kt.append(float(0.5 * xmax * 1.0e-9 * np.sum(gl_w * f_pts) / kT_dna))
w_quad_kt = np.array(w_quad_kt)

rel_l2_wlc_work = float(np.linalg.norm(w_closed_kt - w_quad_kt) / np.linalg.norm(w_closed_kt))
assert rel_l2_wlc_work < 1.0e-13
print(
    f"lambda-DNA Marko-Siggia work rel L2 error (closed-form vs 64-pt Gauss-Legendre) = {rel_l2_wlc_work:.2e} | "
    f"W(u = 0.90) = {float(np.interp(0.90, u_work, w_closed_kt)):.1f} k_B T"
)

T_sweep = np.linspace(275.0, 365.0, 100)
u_fjc_dead = np.array([fjc_extension(6.5e-12, N_sol, b_sol, float(Tv)) / (N_sol * b_sol) for Tv in T_sweep])
u_dna_dead = np.array([wlc_extension(0.12e-12, L_dna, lp_dna, float(Tv)) / L_dna for Tv in T_sweep])

fig, axes = figure(1, 2)
axes[0].axhline(0.0, color="#888888", ls=":", lw=0.9)
axes[0].plot(u_diag, pct_cohen, "-", color=COLORS["cobalt"], lw=1.8, label="Cohen Padé Eq. (4.5)")
axes[0].plot(u_diag, pct_taylor2, "--", color=COLORS["crimson"], lw=1.6, label=r"Taylor $3u + \frac{9}{5}u^3$")
axes[0].set(
    xlabel=r"fractional extension $u = x / R_{\mathrm{max}}$",
    ylabel=r"relative force error (%)",
    xlim=(0.0, 1.0),
    ylim=(-45.0, 9.5),
)
axes[0].legend(loc="lower left", fontsize=7.8)
panel_label(axes[0], "(a)", x=0.04, y=0.94)

axes[1].plot(T_sweep, u_dna_dead, "-", color=COLORS["crimson"], lw=1.8, label=r"$\lambda$-DNA WLC, $f = 0.12$ pN")
axes[1].plot(T_sweep, u_fjc_dead, "--", color=COLORS["cobalt"], lw=1.7, label=r"FJC, $b = 1$ nm, $f = 6.5$ pN")
axes[1].set(
    xlabel=r"temperature $T$ (K)",
    ylabel=r"equilibrium extension $x / L$",
    xlim=(275.0, 365.0),
    ylim=(0.38, 0.64),
)
axes[1].legend(loc="upper right", fontsize=7.8)
panel_label(axes[1], "(b)", x=0.04, y=0.94)

show_figure(fig, "sol04_cohen_and_thermoelastic")

# %% [markdown]
# **Figure S4.1.** (a) Percentage relative error of the Cohen Padé inverse-Langevin approximation $u(3 - u^2)/(1 - u^2)$ versus the two-term Taylor expansion $3u + \frac{9}{5}u^3$ benchmarked against exact bracketed bisection of $\mathcal{L}^{-1}(u)$, showing the bounded $+4.94\%$ extremum of Cohen's rational form near $u \approx 0.80$. (b) Gough–Joule negative thermal expansion $(\partial x / \partial T)_f < 0$ at constant dead-load force for $\lambda$-DNA at $f = 0.12\ \mathrm{pN}$ and a flexible FJC with $b = 1\ \mathrm{nm}$ at $f = 6.5\ \mathrm{pN}$ across $T \in [275, 365]\ \mathrm{K}$.
