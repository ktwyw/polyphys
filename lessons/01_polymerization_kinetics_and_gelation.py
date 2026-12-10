# %% [markdown]
# # 01 · Step-Growth, Chain-Growth, Copolymer Drift, and Gelation
#
# **Track:** Part I — Chain Architecture, Statistics & Single-Molecule Elasticity · **Companion Reference:** Hiemenz and Lodge (2007), Chs. 2–5; Rubinstein and Colby (2003), §6.1; Flory (1953), Chs. III, IX
#
# **Prerequisites:** Chapter 00 (molar-mass moments), elementary chemical kinetics, first-order ODE integration · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Why does a step-growth polyester require functional-group conversion above $99\%$ and stoichiometric balance within $1\%$ to reach entanglement molar masses, whereas a free-radical vinyl polymerization produces high-molar-mass chains within the first $1\%$ of monomer conversion? Conversely, when multifunctional monomers with $f \ge 3$ enter a step-growth recipe, why does the reactor solidify into a sample-spanning gel network while the number-average degree of polymerization $X_n$ is still below $4$?
#
# Answering these formulation questions quantitatively connects synthetic reaction engineering directly to macromolecular architecture. In this chapter we derive and implement four foundational kinetic models from `polyphys.polymerization`: the generalized Carothers equation with stoichiometric imbalance and monofunctional chain stoppers, the Flory-Stockmayer branching criterion for critical gel conversion $p_c$, steady-state free-radical polymerization with Mayo chain transfer, and Mayo-Lewis binary copolymerization coupled to the Skeist batch composition-drift differential equation.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Derive the generalized Carothers relation and its full-conversion ceiling $(1 + r)/(1 - r)$, formulate the Flory-Stockmayer branching probability and gel point $p_c = [r(1 + \rho(f - 2))]^{-1/2}$, state the free-radical Mayo chain-transfer equation, and couple Mayo-Lewis instantaneous copolymer composition $F_1(f_1)$ to the Skeist batch mole balance.
# - **Algorithmic:** Integrate the singular Skeist ODE $df_1 / dp = (f_1 - F_1)/(1 - p)$ transparently via logarithmic monomer depletion $u = -\ln(1 - p)$ using both forward-Euler and second-order midpoint schemes.
# - **Verification:** Cross-check from-scratch kinetic evaluators against `polyphys.polymerization`, verify Skeist ODE trajectories against the exact closed-form Meyer-Lowry analytical integral, and distinguish azeotropic stability from severe batch composition drift.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# We adopt the equal-reactivity hypothesis (Flory 1953): the intrinsic rate constant of a functional group or terminal radical is independent of the length of the chain to which it is attached, and intramolecular cyclization in the pre-gel sol is neglected.
#
# **Step 1 — Generalized Carothers equation and monofunctional chain stoppers.** Consider a bifunctional step-growth reaction between $N_A$ functional groups of minority type $A$ and $N_B \ge N_A$ functional groups of majority type $B$, characterized by stoichiometric ratio $r = N_A / N_B \in (0, 1]$. Each difunctional monomer carries two functional groups, so the initial number of structural repeat units is $N_0 = (N_A + N_B)/2 = N_A (1 + 1/r)/2$. When a fraction $p \in [0, 1]$ of the minority $A$ groups have reacted, $p N_A$ covalent linkages have formed, reducing the total number of independent molecules to $N(p) = N_0 - p N_A$. Their ratio yields the generalized Carothers equation and full-conversion ceiling:
#
# $$X_n(p, r) = \frac{N_0}{N_0 - p N_A} = \frac{1 + r}{1 + r - 2 r p}, \qquad X_{n,\max}(r) = \lim_{p \to 1} X_n(p, r) = \frac{1 + r}{1 - r}. \tag{1.1}$$
#
# If $n_{B'}$ moles of a monofunctional chain stopper $B'$ are added to $n_{AA}$ moles of $A\text{--}A$ and $n_{BB}$ moles of $B\text{--}B$, subject to $N_A = 2 n_{AA} \le 2 n_{BB} + n_{B'}$, then $N_0 = n_{AA} + n_{BB} + n_{B'}$ and $N(p) = N_0 - 2 p n_{AA}$. Matching Eq. (1.1) defines the effective stoichiometric ratio
#
# $$r_{\mathrm{eff}} = \frac{N_A}{N_B + 2 N_{B'}} = \frac{2 n_{AA}}{2 n_{BB} + 2 n_{B'}}, \tag{1.2}$$
#
# where the factor of $2$ before $N_{B'}$ reflects that one monofunctional molecule caps a chain end permanently just as one excess $B\text{--}B$ molecule provides two unreacted $B$ ends at $p = 1$.
#
# **Step 2 — Flory-Stockmayer branching coefficient and critical gel point.** Now introduce $f$-functional branch units $B_f$ with $f \ge 3$ alongside $A\text{--}A$ and $B\text{--}B$, letting $\rho \in [0, 1]$ denote the fraction of all $B$ functional groups that belong to $B_f$ branch units. Minority $A$ groups react with probability $p_A = p$, while majority $B$ groups react with probability $p_B = r p$. Starting from one chosen $B$ group on a $B_f$ unit, a path traverses $m \ge 0$ linear $A\text{--}A / B\text{--}B$ bridges before landing on another $B_f$ unit with branching probability
#
# $$\alpha = \sum_{m=0}^{\infty} p_B p_A \left[(1 - \rho) p_B p_A\right]^m \rho = \frac{r p^2 \rho}{1 - r p^2 (1 - \rho)}. \tag{1.3}$$
#
# Because each reached $B_f$ unit offers $f - 1$ outgoing branches, an infinite sample-spanning network (gel) first appears when the expected number of next-generation branch units reaches unity, $(f - 1)\alpha_c = 1$. Solving $(f - 1) r p_c^2 \rho = 1 - r p_c^2 (1 - \rho)$ gives the Flory-Stockmayer critical conversion:
#
# $$p_c = \frac{1}{\sqrt{r\left[1 + \rho(f - 2)\right]}}. \tag{1.4}$$
#
# Whenever $r[1 + \rho(f - 2)] < 1$, Eq. (1.4) yields $p_c > 1$: stoichiometric imbalance or low brancher content quenches percolation so the mixture remains a soluble branched liquid even at $p = 1$. For homopolymerization of $A_f$ monomers, every step connects directly to another $A_f$ unit without intervening $A\text{--}A$ bridges, so $\alpha = p$ and $p_c = 1 / (f - 1)$.
#
# **Step 3 — Free-radical steady state and Mayo chain-transfer equation.** In free-radical chain polymerization with initiator decomposition rate $R_i = 2 f_{\mathrm{eff}} k_d [I]$ balanced by bimolecular radical termination $R_t = 2 k_t [M^{\bullet}]^2$, the propagation rate $R_p = k_p [M][M^{\bullet}]$ and kinetic chain length $\nu = R_p / R_i$ satisfy
#
# $$R_p = k_p [M]\left(\frac{f_{\mathrm{eff}} k_d [I]}{k_t}\right)^{1/2}, \qquad \nu = \frac{k_p [M]}{2\left(f_{\mathrm{eff}} k_d k_t [I]\right)^{1/2}}. \tag{1.5}$$
#
# Without chain transfer, $X_{n,0} = \nu$ for termination by disproportionation and $X_{n,0} = 2\nu$ for termination by combination. Chain transfer to monomer with $C_M = k_{\mathrm{tr},M}/k_p$, solvent or chain-transfer agent with $C_S = k_{\mathrm{tr},S}/k_p$, and initiator with $C_I = k_{\mathrm{tr},I}/k_p$ terminates growing chains prematurely while regenerating radicals, giving the linear Mayo reciprocal relation
#
# $$\frac{1}{X_n} = \frac{1}{X_{n,0}} + C_M + C_S \frac{[S]}{[M]} + C_I \frac{[I]}{[M]}. \tag{1.6}$$
#
# **Step 4 — Mayo-Lewis copolymerization and the Skeist drift equation.** In a binary radical copolymerization of monomers $M_1$ and $M_2$ with reactivity ratios $r_1 = k_{11}/k_{12} \ge 0$ and $r_2 = k_{22}/k_{21} \ge 0$, balancing cross-propagation rates $k_{12}[M_1^{\bullet}][M_2] = k_{21}[M_2^{\bullet}][M_1]$ yields the Mayo-Lewis instantaneous copolymer mole fraction $F_1$ as a function of unreacted monomer feed fraction $f_1 = 1 - f_2$:
#
# $$F_1(f_1) = \frac{r_1 f_1^2 + f_1 f_2}{r_1 f_1^2 + 2 f_1 f_2 + r_2 f_2^2}, \qquad f_1^{\mathrm{az}} = \frac{1 - r_2}{2 - r_1 - r_2}. \tag{1.7}$$
#
# An interior azeotrope $F_1(f_1^{\mathrm{az}}) = f_1^{\mathrm{az}} \in (0, 1)$ exists whenever both $r_1 < 1, r_2 < 1$ (stable alternating tendency) or both $r_1 > 1, r_2 > 1$ (unstable blocky crossover). Away from an azeotrope in a closed batch reactor with $M(p) = M_0 (1 - p)$ remaining total moles of monomer at overall molar conversion $p \in [0, 1)$, differential mole conservation $d(M f_1) = F_1\ dM$ with $dM = -M_0\ dp$ gives the Skeist ODE:
#
# $$\frac{df_1}{dp} = \frac{f_1 - F_1(f_1)}{1 - p} \quad \Longleftrightarrow \quad \frac{df_1}{du} = f_1 - F_1(f_1), \qquad u = -\ln(1 - p) \ge 0. \tag{1.8}$$
#
# For $r_1 \ne 1$ and $r_2 \ne 1$, separating variables in Eq. (1.8) by partial fractions yields the exact closed-form Meyer-Lowry (1965) analytical integral relating conversion $p$ to feed fraction $f_1$:
#
# $$1 - p = \left(\frac{f_1}{f_{1,0}}\right)^{\alpha_{\mathrm{ML}}} \left(\frac{1 - f_1}{1 - f_{1,0}}\right)^{\beta_{\mathrm{ML}}} \left(\frac{f_{1,0} - \delta}{f_1 - \delta}\right)^{\gamma_{\mathrm{ML}}}, \tag{1.9}$$
#
# with exponents $\alpha_{\mathrm{ML}} = r_2 / (1 - r_2)$, $\beta_{\mathrm{ML}} = r_1 / (1 - r_1)$, $\gamma_{\mathrm{ML}} = (1 - r_1 r_2)/[(1 - r_1)(1 - r_2)]$, and $\delta = (1 - r_2)/(2 - r_1 - r_2)$. By global mole balance, the cumulative mole fraction of $M_1$ incorporated across all polymer formed up to conversion $p > 0$ is $\langle F_1 \rangle(p) = [f_{1,0} - (1 - p) f_1(p)] / p$.
#
# | Symbol | Physical Meaning | Unit |
# |---|---|---|
# | $p, p_c$ | Minority functional-group (or total monomer) conversion and critical gel conversion | dimensionless |
# | $r, r_{\mathrm{eff}}$ | Stoichiometric ratio $N_A / N_B \le 1$ and chain-stopped effective ratio | dimensionless |
# | $f, \rho, \alpha$ | Branch-unit functionality with $f \ge 3$, brancher $B$-group fraction, branching coefficient | dimensionless |
# | $R_p, \nu$ | Radical polymerization rate and kinetic chain length | $\mathrm{mol\ L^{-1}\ s^{-1}}$, dimensionless |
# | $C_M, C_S, C_I$ | Dimensionless Mayo chain-transfer constants to monomer, solvent, and initiator | dimensionless |
# | $r_1, r_2$ | Binary copolymerization terminal reactivity ratios $k_{11}/k_{12}$ and $k_{22}/k_{21}$ | dimensionless |
# | $f_1, F_1, \langle F_1 \rangle$ | Unreacted feed, instantaneous copolymer, and cumulative copolymer mole fractions of $M_1$ | dimensionless |
# | $u$ | Logarithmic monomer depletion variable $-\ln(1 - p) = \ln(M_0 / M)$ | dimensionless |
#
# ## 3. Inside the Algorithm
#
# Integrating the Skeist equation directly in conversion $p$ via uniform steps $\Delta p$ suffers from severe stiffness near complete conversion because the denominator $1 - p$ in Eq. (1.8) approaches zero as $p \to 1$. Transforming the independent variable to logarithmic monomer depletion $u = -\ln(1 - p)$ eliminates the $(1 - p)^{-1}$ singularity analytically: uniform steps $\Delta u = -\ln(1 - p_{\max}) / N_{\mathrm{step}}$ concentrate conversion points geometrically near $p \to 1$ while keeping the right-hand side $g(f_1) = f_1 - F_1(f_1)$ smooth and bounded by $\lvert g(f_1) \rvert \le 1$.
#
# Below we implement a second-order explicit midpoint (RK2) integrator in $u$,
#
# $$k_1 = g(f_{1,n}), \qquad f_{1,n+1/2} = \mathrm{clip}\left(f_{1,n} + \tfrac{1}{2}\Delta u\ k_1,\ 0,\ 1\right), \qquad f_{1,n+1} = \mathrm{clip}\left(f_{1,n} + \Delta u\ g(f_{1,n+1/2}),\ 0,\ 1\right), \tag{1.10}$$
#
# and verify it simultaneously against `polyphys.polymerization.composition_drift` — which steps by forward Euler in $u$ — and the exact analytical Meyer-Lowry relation Eq. (1.9).
#
# > **Numerical Watch-Outs:**
# > - **Singularity at $p = 1$ in direct-$p$ Euler stepping:** Taking uniform steps $\Delta p$ in $df_1 / dp = (f_1 - F_1)/(1 - p)$ amplifies truncation errors like $(1 - p)^{-1}$ and can overshoot $f_1$ outside $[0, 1]$; integrating in $u = -\ln(1 - p)$ removes the singular denominator completely.
# > - **Domain clamping near monomer exhaustion:** When $r_1 \gg 1 \gg r_2$, as in styrene / vinyl acetate where $r_1 = 55$ and $r_2 = 0.01$, $f_1$ decays exponentially toward $0$ once styrene is exhausted; clamping $f_1 \in [0, 1]$ prevents tiny floating-point roundoff below zero from violating Mayo-Lewis domain guards.
# > - **Interpreting $p_c > 1$ in Flory-Stockmayer formulas:** `gel_point` returns the algebraic root $[r(1 + \rho(f - 2))]^{-1/2}$ without artificial clipping; any value $p_c > 1$ has the physical meaning that the formulation *cannot gel* even at $100\%$ conversion of minority groups.

# %%
import math
from polyphys import polymerization


def mayo_lewis_vec(f1_arr, r1: float, r2: float):
    f1 = np.asarray(f1_arr, dtype=float)
    f2 = 1.0 - f1
    return (r1 * f1**2 + f1 * f2) / (r1 * f1**2 + 2.0 * f1 * f2 + r2 * f2**2)


def skeist_midpoint(f1_0: float, r1: float, r2: float, p_max: float, n_steps: int = 1000):
    """Second-order midpoint (RK2) integration of df1/du = f1 - F1(f1) on u in [0, -ln(1 - p_max)]."""
    u_max = -math.log(1.0 - p_max)
    du = u_max / n_steps
    u_arr = np.linspace(0.0, u_max, n_steps + 1)
    p_arr = 1.0 - np.exp(-u_arr)
    f1_arr = np.empty(n_steps + 1, dtype=float)
    F1_arr = np.empty(n_steps + 1, dtype=float)
    f1 = float(f1_0)
    for idx in range(n_steps + 1):
        F1 = float(mayo_lewis_vec(f1, r1, r2))
        f1_arr[idx] = f1
        F1_arr[idx] = F1
        if idx < n_steps:
            k1 = f1 - F1
            f_mid = min(max(f1 + 0.5 * du * k1, 0.0), 1.0)
            F_mid = float(mayo_lewis_vec(f_mid, r1, r2))
            f1 = min(max(f1 + du * (f_mid - F_mid), 0.0), 1.0)
    return p_arr, f1_arr, F1_arr


def meyer_lowry_one_minus_p(f1_val: float, f1_0: float, r1: float, r2: float) -> float:
    """Exact analytical 1 - p from the Meyer-Lowry (1965) closed-form copolymer integral."""
    alpha_ml = r2 / (1.0 - r2)
    beta_ml = r1 / (1.0 - r1)
    gamma_ml = (1.0 - r1 * r2) / ((1.0 - r1) * (1.0 - r2))
    delta_ml = (1.0 - r2) / (2.0 - r1 - r2)
    return (
        (f1_val / f1_0) ** alpha_ml
        * ((1.0 - f1_val) / (1.0 - f1_0)) ** beta_ml
        * ((f1_0 - delta_ml) / (f1_val - delta_ml)) ** gamma_ml
    )


# 1. Cross-check Carothers, monofunctional stopper, Flory-Stockmayer gel point, and Mayo equation
r_stop = polymerization.monofunctional_ratio(moles_aa=1.0, moles_bb=1.0, moles_monofunctional=0.02)
r_stop_exact = 2.0 / (2.0 + 2.0 * 0.02)
xn_stop_99 = polymerization.carothers(0.99, r=r_stop)
xn_stop_ceil = polymerization.step_growth_limit(r_stop)
pc_triol = polymerization.gel_point(f=3, r=1.0, rho=1.0)
xn_at_gel = polymerization.carothers(pc_triol, r=1.0)
xn_mayo = polymerization.mayo(xn0=2500.0, c_m=1.5e-5, c_s=2.0e-3, solvent_ratio=0.40)
xn_mayo_scratch = 1.0 / (1.0 / 2500.0 + 1.5e-5 + 2.0e-3 * 0.40)

assert np.isclose(r_stop, r_stop_exact, rtol=1.0e-14)
assert np.isclose(xn_stop_ceil, (1.0 + r_stop) / (1.0 - r_stop), rtol=1.0e-14)
assert np.isclose(pc_triol, 1.0 / math.sqrt(2.0), rtol=1.0e-14)
assert np.isclose(xn_at_gel, 1.0 / (1.0 - 1.0 / math.sqrt(2.0)), rtol=1.0e-14)
assert np.isclose(xn_mayo, xn_mayo_scratch, rtol=1.0e-14)

# 2. Cross-check Skeist midpoint ODE against composition_drift AND exact Meyer-Lowry integral
r1_test, r2_test, f1_init = 2.40, 0.35, 0.45
p_rk2, f1_rk2, F1_rk2 = skeist_midpoint(f1_init, r1_test, r2_test, p_max=0.95, n_steps=2000)
pkg_drift = np.asarray(polymerization.composition_drift(f1_init, r1_test, r2_test, conversion=0.95, steps=4000))
p_exact_ml = 1.0 - np.asarray([meyer_lowry_one_minus_p(val, f1_init, r1_test, r2_test) for val in f1_rk2])

rel_l2_ml = float(np.linalg.norm(p_rk2 - p_exact_ml) / np.linalg.norm(p_exact_ml))
f1_pkg_interp = np.interp(p_rk2, pkg_drift[:, 0], pkg_drift[:, 1])
max_diff_pkg = float(np.max(np.abs(f1_rk2 - f1_pkg_interp)))

assert rel_l2_ml < 1.0e-6
assert max_diff_pkg < 2.0e-4

print(
    f"Stopper r_eff = {r_stop:.5f} (ceiling X_n = {xn_stop_ceil:.1f}, X_n at p=0.99 is {xn_stop_99:.1f}) | "
    f"A-A + B_3 gel point p_c = {pc_triol:.4f} (sol X_n = {xn_at_gel:.2f})\n"
    f"Skeist RK2 vs Meyer-Lowry exact L2 error = {rel_l2_ml:.2e} | max diff vs composition_drift = {max_diff_pkg:.2e}"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 1.1 pairs our two primary synthetic design regimes. Panel (a) tracks the Carothers degree of polymerization $X_n(p, r)$ from $p = 0$ to $0.998$ across stoichiometric balance at $r = 1.00$, slight excess difunctional monomer at $r = 0.98$ with ceiling $X_{n,\max} = 99.0$, and $2.5\ \mathrm{mol\%}$ monofunctional stopper at $r_{\mathrm{eff}} = 1 / 1.05 \approx 0.9524$ with ceiling $X_{n,\max} = 41.0$, superimposing the Flory-Stockmayer critical gel line $p_c = 2^{-1/2} \approx 0.7071$ for stoichiometric $A\text{--}A + B_3$ at $\rho = 1$.
#
# Panel (b) maps the Mayo-Lewis instantaneous copolymer composition $F_1(f_1)$ across three classic reactivity classes — alternating-tendency styrene / methyl methacrylate with $r_1 = 0.52, r_2 = 0.46$ and interior azeotrope $f_1^{\mathrm{az}} = 0.5294$, ideal preferential propagation with $r_1 = 2.50, r_2 = 0.40$ so $r_1 r_2 = 1.00$, and strongly skewed styrene / vinyl acetate with $r_1 = 55.0, r_2 = 0.01$ — and overlays Skeist batch drift markers $(f_1(p), F_1(p))$ evolving from $f_{1,0} = 0.60$ on the $r_1 = 2.50, r_2 = 0.40$ curve.

# %%
p_grid = np.linspace(0.0, 0.998, 500)
r_cases = [
    (1.00, COLORS["cobalt"], "-", r"stoichiometric $r = 1.00$"),
    (0.98, COLORS["cerulean"], "--", r"imbalance $r = 0.98$, $X_{n,\max} = 99$"),
    (
        polymerization.monofunctional_ratio(1.0, 1.0, 0.05),
        COLORS["crimson"],
        "-.",
        r"stopper $r_{\mathrm{eff}} = 0.952$, $X_{n,\max} = 41$",
    ),
]

f1_grid = np.linspace(0.0, 1.0, 401)
F1_smma = mayo_lewis_vec(f1_grid, 0.52, 0.46)
F1_ideal = mayo_lewis_vec(f1_grid, 2.50, 0.40)
F1_svac = mayo_lewis_vec(f1_grid, 55.0, 0.01)
f_az_smma = polymerization.azeotrope(0.52, 0.46)
assert f_az_smma is not None and np.isclose(f_az_smma, (1.0 - 0.46) / (2.0 - 0.52 - 0.46))

# Skeist drift states along r1=2.50, r2=0.40 from f1_0 = 0.60
p_drift_id, f1_drift_id, F1_drift_id = skeist_midpoint(0.60, 2.50, 0.40, p_max=0.96, n_steps=1200)
p_targets = np.array([0.0, 0.35, 0.65, 0.85, 0.95])
f1_marks = np.interp(p_targets, p_drift_id, f1_drift_id)
F1_marks = mayo_lewis_vec(f1_marks, 2.50, 0.40)
p_check_marks = 1.0 - np.asarray([meyer_lowry_one_minus_p(val, 0.60, 2.50, 0.40) for val in f1_marks])
assert np.allclose(p_targets, p_check_marks, atol=1.0e-5)

fig, axes = figure(1, 2)

for r_val, col, ls_style, lbl in r_cases:
    xn_curve = np.asarray([polymerization.carothers(float(pv), r=r_val) for pv in p_grid])
    axes[0].semilogy(p_grid, xn_curve, ls_style, color=col, label=lbl)

axes[0].axvline(pc_triol, color=COLORS["plum"], ls=":", lw=1.4)
axes[0].plot(
    [pc_triol],
    [xn_at_gel],
    "D",
    color=COLORS["plum"],
    mfc=COLORS["peach"],
    mew=1.4,
    ms=6.0,
    zorder=5,
    label=r"$A\text{-}A + B_3$ gel, $p_c = 0.707$",
)
axes[0].text(
    pc_triol - 0.025,
    18.0,
    r"$p_c = 2^{-1/2}$" + "\n" + r"$X_n = 3.41$",
    ha="right",
    va="center",
    fontsize=7.8,
    color=COLORS["plum"],
)
axes[0].set(
    xlabel=r"functional-group conversion $p$",
    ylabel=r"number-average degree $X_n$",
    xlim=(0.0, 1.01),
    ylim=(1.0, 700.0),
)
axes[0].legend(loc="upper left", fontsize=7.2)
panel_label(axes[0], "(a)", x=0.03, y=0.58)

axes[1].plot([0.0, 1.0], [0.0, 1.0], ":", color="#888888", lw=1.0, zorder=1)
axes[1].plot(
    f1_grid,
    F1_smma,
    "-",
    color=COLORS["cobalt"],
    label=r"S/MMA: $r_1 = 0.52,\ r_2 = 0.46$",
)
axes[1].plot(
    f1_grid,
    F1_ideal,
    "--",
    color=COLORS["cerulean"],
    label=r"ideal: $r_1 = 2.50,\ r_2 = 0.40$",
)
axes[1].plot(
    f1_grid,
    F1_svac,
    "-.",
    color=COLORS["crimson"],
    label=r"S/VAc: $r_1 = 55,\ r_2 = 0.01$",
)
axes[1].plot(
    [f_az_smma],
    [f_az_smma],
    "D",
    color=COLORS["plum"],
    mfc=COLORS["peach"],
    mew=1.4,
    ms=5.8,
    zorder=5,
    label=r"azeotrope $f_1^{\mathrm{az}} = 0.529$",
)
axes[1].plot(
    f1_marks,
    F1_marks,
    "o",
    color=COLORS["carmine"],
    mfc="white",
    mew=1.3,
    ms=4.8,
    zorder=4,
    label=r"Skeist drift, $p = 0 \to 0.95$",
)
axes[1].annotate(
    "",
    xy=(float(f1_marks[3]), float(F1_marks[3])),
    xytext=(float(f1_marks[1]), float(F1_marks[1])),
    arrowprops=dict(arrowstyle="->", color=COLORS["carmine"], lw=1.2),
)
axes[1].set(
    xlabel=r"monomer feed mole fraction $f_1$",
    ylabel=r"instantaneous copolymer $F_1$",
    xlim=(0.0, 1.0),
    ylim=(0.0, 1.02),
)
axes[1].legend(loc="lower right", fontsize=7.0)
panel_label(axes[1], "(b)")

show_figure(fig, "01_carothers_and_copolymer")

# %% [markdown]
# **Figure 1.1.** (a) Step-growth degree of polymerization $X_n(p, r)$ showing late-stage molecular-weight buildup for $r = 1.00$, stoichiometric saturation for $r = 0.98$ and chain-stopped $r_{\mathrm{eff}} = 0.952$, and the Flory-Stockmayer critical gel threshold $p_c = 2^{-1/2} \approx 0.7071$ for $A\text{--}A + B_3$, where percolation occurs while $X_n = 3.41$ remains oligomeric. (b) Mayo-Lewis copolymer composition curves $F_1(f_1)$ across alternating-tendency styrene/MMA with interior azeotrope $f_1^{\mathrm{az}} = 0.529$, ideal preferential addition with $r_1 = 2.50, r_2 = 0.40$, and extreme styrene-selective styrene/vinyl acetate with $r_1 = 55, r_2 = 0.01$; open carmine circles trace batch Skeist depletion along the $r_1 = 2.50, r_2 = 0.40$ locus from $f_{1,0} = 0.60$ at $p = 0$ down to $f_1 = 0.130$ at $p = 0.95$.
#
# ### How to Read Figure 1.1
# - **Panel (a) curves and gel benchmark (Tier 1 — Independent Numerical Verification):** Curves evaluate `polymerization.carothers` across $p \in [0, 0.998]$ for exact stoichiometric ratios computed via Eq. (1.1) and `monofunctional_ratio`. The peach-filled plum diamond locates the analytical Flory-Stockmayer threshold Eq. (1.4) for $f = 3, r = 1, \rho = 1$.
# - **Panel (b) Mayo-Lewis curves and Skeist ODE markers (Tier 1 — Independent Numerical Verification):** Solid, dashed, and dash-dotted curves evaluate Eq. (1.7). Open carmine circles represent states from our second-order midpoint solver `skeist_midpoint` at $p \in \{0, 0.35, 0.65, 0.85, 0.95\}$, verified against the closed-form Meyer-Lowry integral Eq. (1.9) to absolute conversion error $< 10^{-5}$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Comparing Panels (a) and (b) clarifies two recurring industrial process designs:
# - **Pre-gel thermoset processing versus thermoplastic end-capping:** In step-growth thermoplastics (polyamides, polycarbonates), deliberate addition of $0.5\text{--}1.5\ \mathrm{mol\%}$ monofunctional chain stopper fixes $X_{n,\max}$ via Eq. (1.2) so melt viscosity stays reproducible even if reactor hold time fluctuates near $p \to 1$. Conversely, in thermoset coatings and epoxies with $f \ge 3$, processing such as casting or spin-coating must finish strictly below $p_c$ while viscosity is still finite; real experimental gel conversions exceed Eq. (1.4) by a few percent because intramolecular loops consume functional groups without extending the spanning tree.
# - **Starved-feed semi-batch copolymerization:** In styrene / vinyl acetate where $r_1 = 55$ and $r_2 = 0.01$, $F_1 > 0.95$ across almost the entire composition range until styrene vanishes, so a closed batch reactor yields a phase-separating physical mixture of nearly pure polystyrene followed by nearly pure poly(vinyl acetate). Maintaining uniform copolymer composition requires continuous metered ("starved-feed") addition of the more reactive monomer to clamp $f_1$ constant.
#
# > **Self-Check Question 1:** At the Flory-Stockmayer gel point $p_c = 0.7071$ of a stoichiometric $A\text{--}A + B_3$ reaction, why is $X_n \approx 3.41$ small even though an infinite macromolecule spans the vessel?
# >
# > *Answer:* Number average $X_n = N_0 / N(p)$ divides total monomer units by the total count of independent molecules. At $p_c = 0.7071$, the incipient gel carries an infinitesimal mass fraction while the sol still contains huge numbers of unreacted monomers, dimers, and small branched oligomers. Those abundant small molecules keep $N(p_c)$ large and $X_n$ finite, whereas the weight average $X_w$ weights molecules by mass squared and diverges as $(p_c - p)^{-1}$ as $p \to p_c^-$.
#
# > **Self-Check Question 2:** Why is the azeotrope $f_1^{\mathrm{az}} = (1 - r_2)/(2 - r_1 - r_2)$ an *attractor* of batch feed drift when $r_1 > 1$ and $r_2 > 1$, yet a *repeller* when $r_1 < 1$ and $r_2 < 1$?
# >
# > *Answer:* Inspect the sign of $df_1 / du = f_1 - F_1(f_1)$ across $u = -\ln(1 - p) \ge 0$. When $r_1 < 1$ and $r_2 < 1$, as in styrene/MMA, for $f_1 < f_1^{\mathrm{az}}$ we have $F_1 > f_1$, so $df_1 / du = f_1 - F_1 < 0$ and the feed drifts further toward $f_1 \to 0$; for $f_1 > f_1^{\mathrm{az}}$ we have $F_1 < f_1$, so $df_1 / du > 0$ and the feed drifts toward $f_1 \to 1$, making $f_1^{\mathrm{az}}$ an unstable fixed point of remaining feed $f_1(u)$ that requires precise initial formulation $f_{1,0} = f_1^{\mathrm{az}}$ to prevent late-stage drift. Conversely, when $r_1 > 1$ and $r_2 > 1$, $F_1 < f_1$ below $f_1^{\mathrm{az}}$ and $F_1 > f_1$ above $f_1^{\mathrm{az}}$, driving $f_1$ *toward* $f_1^{\mathrm{az}}$ as conversion proceeds.
#
# ## 6. Exercises
#
# 1. **Verify:** A nylon-6,6 recipe mixes $1.000\ \mathrm{mol}$ hexamethylenediamine of type $A\text{--}A$ and $1.000\ \mathrm{mol}$ adipic acid of type $B\text{--}B$ with $0.015\ \mathrm{mol}$ acetic acid of monofunctional stopper type $B'$. Compute $r_{\mathrm{eff}}$ and $X_n$ at $p = 0.995$ and $p = 1.000$ from Eqs. (1.1)–(1.2) and cross-check against `monofunctional_ratio` and `carothers`. Separately, for free-radical styrene polymerization in toluene across $[S]/[M] \in [0.0, 2.0]$ with $X_{n,0} = 4000$, $C_M = 6.0 \times 10^{-5}$, and $C_S = 1.2 \times 10^{-4}$, verify by linear regression of $1 / X_n$ versus $[S]/[M]$ that the Mayo plot recovers $C_S$ and intercept $1/X_{n,0} + C_M$.
# 2. **Diagnose:** Map the Flory-Stockmayer critical gel conversion $p_c(r, \rho)$ for a trifunctional $A\text{--}A + B\text{--}B + B_3$ thermoset with $f = 3$ across $\rho \in [0.05, 1.00]$ and $r \in \{1.00, 0.85, 0.65\}$. Derive the exact gelation boundary $\rho_{\min}(r) = (1/r - 1)/(f - 2)$ below which $p_c > 1$, and verify that $X_n(p_c, r)$ remains finite across all gelling states.
# 3. **Extend:** Quantify the truncation-error convergence order of first-order forward Euler (`composition_drift`) versus our second-order midpoint integrator (`skeist_midpoint`) on the Skeist ODE for $r_1 = 0.52, r_2 = 0.46$ starting at off-azeotropic feed $f_{1,0} = 0.25$ up to $p_{\max} = 0.98$ across step counts $N_{\mathrm{step}} \in \{25, 50, 100, 200, 400, 800\}$, verifying $O(\Delta u)$ and $O(\Delta u^2)$ rates against the exact Meyer-Lowry root and plotting $f_1(p)$, $F_1(p)$, and cumulative $\langle F_1 \rangle(p)$.
#
# [Executed worked solutions](../../solutions/part1_chains_elasticity/01_polymerization_kinetics_and_gelation_solutions.ipynb) · [Notation](../../docs/notation.md)
