# %% [markdown]
# # 15 · Worked Solutions: Polyelectrolytes and Multi-Constraint Polymer Selection Capstone
#
# **Companion lesson:** [15_polyelectrolytes_and_design_capstone.ipynb](../../notebooks/part4_transitions_design/15_polyelectrolytes_and_design_capstone.ipynb)
#
# ---
#
# ## 1. Verify: Multivalent Manning condensation $z^{-2}$ OSF scaling and Donnan asymptotics
#
# **Mathematical Strategy:** For B-DNA with $A = 0.17\ \mathrm{nm}$ in water at $298.15\ \mathrm{K}$ where $l_B \approx 0.715\ \mathrm{nm}$, $\xi = l_B / A \approx 4.21 > 1$, so $z\xi > 1$ holds for every integer valence $z \ge 1$. Counterion condensation pins effective charge spacing at $A_{\mathrm{eff}}(z) = z l_B$, causing $l_{\mathrm{OSF}}(I, z) = l_B / [4\kappa(I)^2 (z l_B)^2] = [4\kappa(I)^2 l_B]^{-1} z^{-2}$ to scale strictly as $z^{-2}$ at fixed ionic strength $I$. For Donnan pressure $\Pi_{\mathrm{Donnan}} = 10^3 R T(\sqrt{c_p^2 + 4 c_s^2} - 2 c_s)$, expanding in $\epsilon = c_s / c_p \ll 1$ gives $10^3 R T c_p(1 - 2\epsilon + 2\epsilon^2 + \dots)$, whereas expanding in $\delta = c_p / (2 c_s) \ll 1$ gives $10^3 R T (2 c_s)(\frac{1}{2}\delta^2 - \frac{1}{8}\delta^4 + \dots) = 10^3 R T c_p^2 / (4 c_s)$.

# %%
from polyphys.constants import R_GAS
from polyphys.polyelectrolytes import (
    bjerrum_length,
    condensed_fraction,
    donnan_osmotic_pressure,
    effective_charge_spacing,
    osf_persistence_length,
)

a_dna, i_fixed, t_room = 0.17, 0.005, 298.15
lb = bjerrum_length(t_room)
losf_1 = osf_persistence_length(a_dna, i_fixed, t_room, valence=1)

for z in (1, 2, 3):
    a_eff_z = effective_charge_spacing(a_dna, t_room, valence=z)
    f_z = condensed_fraction(a_dna, valence=z, temperature=t_room)
    losf_z = osf_persistence_length(a_dna, i_fixed, t_room, valence=z)
    assert np.isclose(a_eff_z, z * lb, rtol=1e-14)
    assert np.isclose(1.0 - f_z, a_dna / (z * lb), rtol=1e-14)
    assert np.isclose(losf_z, losf_1 / (z**2), rtol=1e-14)

cp_test = 0.16
cs_tiny = 1.0e-5
pi_tiny = donnan_osmotic_pressure(cp_test, cs_tiny, t_room)
pi_tiny_asymp = 1e3 * R_GAS * t_room * (cp_test - 2.0 * cs_tiny)
assert np.isclose(pi_tiny, pi_tiny_asymp, rtol=1e-6)

cs_huge = 40.0
pi_huge = donnan_osmotic_pressure(cp_test, cs_huge, t_room)
pi_huge_asymp = 1e3 * R_GAS * t_room * (cp_test**2) / (4.0 * cs_huge)
assert np.isclose(pi_huge, pi_huge_asymp, rtol=1e-5)

print(
    f"B-DNA at I = 5 mM: l_OSF(z=1,2,3) = ({losf_1:.2f}, {losf_1/4:.2f}, {losf_1/9:.2f}) nm (exact z^-2 ratios 1 : 1/4 : 1/9)\n"
    f"Donnan asymptotics (c_p = 0.16 M): low-salt rel diff = {abs(pi_tiny - pi_tiny_asymp)/pi_tiny:.2e}, "
    f"high-salt rel diff = {abs(pi_huge - pi_huge_asymp)/pi_huge:.2e}"
)

# %% [markdown]
# ## 2. Diagnose: Low-salt Donnan artifact in polyelectrolyte membrane osmometry
#
# **Mathematical Strategy:** A NaPSS chain of $M_n = 1.0 \times 10^5\ \mathrm{g\ mol^{-1}}$ and monomer repeat mass $M_0 = 206\ \mathrm{g\ mol^{-1}}$ releases $P = M_n / M_0 \approx 485$ dissociated $\mathrm{Na^+}$ counterions per macroion. At mass concentration $c$ in $\mathrm{g\ L^{-1}}$, polyion charge molarity is $c_p = c / M_0$. When $c_s \ll c_p$ — for example in low salt $c_s = 1\ \mathrm{mM}$ across $c \in [0.5, 4.0]\ \mathrm{g\ L^{-1}}$ where $c_p \in [2.4, 19.4]\ \mathrm{mM}$ — $\Pi_{\mathrm{Donnan}} \approx 10^3 R T (c / M_0)$ stays linear in $c$ rather than quadratic, inflating the extrapolated $c \to 0$ intercept from $10^3 R T / M_n$ toward $10^3 R T (M_n^{-1} + M_0^{-1}) \approx 10^3 R T / M_0$ and making a $100\ \mathrm{kg\ mol^{-1}}$ polymer masquerade as a $< 1\ \mathrm{kg\ mol^{-1}}$ oligomer. Conversely, in excess salt $c_s \gg c_p$ such as $c_s \ge 0.1\ \mathrm{M}$, $\Pi_{\mathrm{Donnan}} \approx 10^3 R T c^2 / (4 M_0^2 c_s)$ acts purely as an effective electrostatic second virial coefficient $A_{2,\mathrm{Donnan}} = (4 M_0^2 c_s)^{-1}$, leaving the $c \to 0$ intercept equal to the true macroion value $10^3 R T / M_n$.

# %%
from polyphys.solvers import linear_fit

mn_true_pss, m0_pss = 1.0e5, 206.0
concs_g_l = np.array([0.5, 1.0, 2.0, 4.0])
salt_levels = [0.001, 0.010, 0.100, 0.500]
osmometry_curves = {}

for cs_val in salt_levels:
    pi_over_c = np.array([
        (1e3 * R_GAS * t_room * (c / mn_true_pss) + donnan_osmotic_pressure(c / m0_pss, cs_val, t_room)) / c
        for c in concs_g_l
    ])
    slope_oc, intercept_oc, _ = linear_fit(concs_g_l.tolist(), pi_over_c.tolist())
    mn_apparent = 1e3 * R_GAS * t_room / intercept_oc
    osmometry_curves[cs_val] = (pi_over_c, slope_oc, intercept_oc, mn_apparent)
    print(f"c_s = {cs_val*1e3:6.1f} mM: intercept (Pi/c)_0 = {intercept_oc:8.2f} Pa L/g -> apparent M_n = {mn_apparent/1e3:6.2f} kg/mol")

assert osmometry_curves[0.001][3] < 2.0e3  # < 2 kg/mol apparent Mn in 1 mM salt
assert abs(osmometry_curves[0.500][3] - mn_true_pss) / mn_true_pss < 0.02  # within 2% of 100 kg/mol in 0.5 M salt

# %% [markdown]
# ## 3. Extend: Doi–Edwards Prony spectrum and Cox–Merz slot-die shear thinning of `PC-Over`
#
# **Mathematical Strategy:** In the Doi–Edwards reptation model, odd modes $p = 1, 3, \dots, 2K-1$ carry moduli $G_p = (8 / \pi^2) G_N^0 / p^2$ and relaxation times $\tau_p = \tau_{\mathrm{rep}} / p^2$, summing asymptotically to $\sum_{p\ \mathrm{odd}} p^{-2} = \pi^2 / 8$ and $\sum_{p\ \mathrm{odd}} p^{-4} = \pi^4 / 96$ so $\eta_0 = \sum G_p \tau_p = (\pi^2 / 12) G_N^0 \tau_{\mathrm{rep}}$. Normalizing a $15$-mode odd series slightly so $\sum_{k=1}^{15} G_k \tau_k = \eta_0$ matches the exact zero-shear viscosity of `PC-Over` with $M_n = 24.5\ \mathrm{kg\ mol^{-1}}$ and $\mathcal{D} = 1.80$ at $240\ ^{\circ}\mathrm{C}$ where $\eta_0 \approx 30.1 \times 10^3\ \mathrm{Pa\ s} > 2.5 \times 10^4\ \mathrm{Pa\ s}$, alongside `PC-Opt` at $M_n = 18.2\ \mathrm{kg\ mol^{-1}}$. Evaluating `cox_merz_viscosity` across $\dot{\gamma} \in [0.2, 400]\ \mathrm{s^{-1}}$ and bracketing $\lvert\eta^{\ast}(\dot{\gamma}_{\mathrm{crit}})\rvert = 2.5 \times 10^4\ \mathrm{Pa\ s}$ via `bisect` identifies the shear-thinning threshold $\dot{\gamma}_{\mathrm{crit}}$ while highlighting the Weissenberg number $\mathrm{Wi} = \tau_{\mathrm{rep}}\dot{\gamma}$ at which extrudate swell and sharkskin instabilities emerge.

# %%
import math
from polyphys.dynamics import plateau_modulus, viscosity_molar_mass_scaling
from polyphys.glass_transition import flory_fox_tg, wlf_log_shift
from polyphys.polymers import Polymer
from polyphys.solvers import bisect
from polyphys.viscoelasticity import GeneralizedMaxwell, cox_merz_viscosity, weissenberg_number

pc_poly = Polymer(
    "bisphenol-A polycarbonate",
    "PC",
    "-(O-C6H4-C(CH3)2-C6H4-O-CO)-",
    254.28,
    12,
    0.145,
    2.4,
    2.95,
    375.0,
    1.15,
    513.15,
    Tg=423.15,
    Tm=None,
    entanglement_mass=1780.0,
)
T_DIE, DISP_PC, ETA_LIM = 513.15, 1.80, 2.5e4
gn_pc = plateau_modulus(pc_poly.density, pc_poly.entanglement_mass, T_DIE)


def build_doi_edwards_pc(mn_val: float, n_odd: int = 15) -> tuple[GeneralizedMaxwell, float]:
    tg_m = flory_fox_tg(mn_val, pc_poly.Tg, 1.2e5)
    log_sh = wlf_log_shift(T_DIE, tg_m) - wlf_log_shift(tg_m + 90.0, tg_m)
    eta_c_t = 9.50 * (10.0**log_sh)
    eta0_target = viscosity_molar_mass_scaling(DISP_PC * mn_val, 2.0 * pc_poly.entanglement_mass, eta_c_t, 3.4)
    odds = [2 * k + 1 for k in range(n_odd)]
    raw_g = [gn_pc * 8.0 / (math.pi**2 * (p**2)) for p in odds]
    # Exact sum_{odd} G_p * (tau_rep / p^2) = eta0_target
    tau_rep = eta0_target / sum(g / (p**2) for g, p in zip(raw_g, odds))
    taus = [tau_rep / (p**2) for p in odds]
    gm = GeneralizedMaxwell(raw_g, taus)
    assert np.isclose(gm.zero_shear_viscosity, eta0_target, rtol=1e-13)
    return gm, tau_rep


gm_high, tau_rep_high = build_doi_edwards_pc(2.45e4)
gm_opt, tau_rep_opt = build_doi_edwards_pc(1.82e4)
assert gm_high.zero_shear_viscosity > ETA_LIM > gm_opt.zero_shear_viscosity

gdot_crit = bisect(lambda gd: cox_merz_viscosity(gm_high, gd) - ETA_LIM, 1.0, 400.0)
wi_crit = weissenberg_number(tau_rep_high, gdot_crit)
wi_at_150 = weissenberg_number(tau_rep_high, 150.0)
assert cox_merz_viscosity(gm_high, 150.0) < ETA_LIM and wi_at_150 > 1.0

print(
    f"PC-Over (Mn = 24.5 kg/mol) at 240 degC: eta_0 = {gm_high.zero_shear_viscosity/1e3:.2f} kPa s (> 25 kPa s), "
    f"tau_rep = {tau_rep_high*1e3:.2f} ms\n"
    f"Cox-Merz shear thinning drops |eta*| below 25.0 kPa s at gamma_dot_crit = {gdot_crit:.1f} s^-1 "
    f"(Wi_crit = {wi_crit:.2f}); at 150 s^-1, |eta*| = {cox_merz_viscosity(gm_high, 150.0)/1e3:.2f} kPa s (Wi = {wi_at_150:.2f})"
)

fig, axes = figure(1, 2)

c_line = np.linspace(0.0, 4.2, 60)
true_intercept = 1e3 * R_GAS * t_room / mn_true_pss
osm_styles = [
    (0.001, COLORS["crimson"], "-."),
    (0.010, COLORS["coral"], "--"),
    (0.100, COLORS["cerulean"], "-"),
    (0.500, COLORS["cobalt"], "-"),
]
for cs_val, col, ls in osm_styles:
    poc, sl, ic, mn_app = osmometry_curves[cs_val]
    axes[0].semilogy(concs_g_l, poc, "o", color=col, mfc="white", mew=1.2, ms=4.4)
    axes[0].semilogy(c_line, np.maximum(1.0, ic + sl * c_line), ls, color=col, lw=1.5, label=rf"$c_s = {cs_val*1e3:.0f}$ mM")

axes[0].plot([0.0], [true_intercept], "s", color="#222222", ms=5.2, zorder=5, label=r"true $RT/M_n$")
axes[0].set(
    xlabel=r"NaPSS concentration $c$ (g L$^{-1}$)",
    ylabel=r"reduced pressure $\Pi / c$ (Pa L g$^{-1}$)",
    xlim=(-0.15, 4.3),
    ylim=(14.0, 4.5e5),
)
axes[0].legend(loc="upper left", ncol=2, fontsize=6.2, columnspacing=0.8)
panel_label(axes[0], "(a)", x=0.88, y=0.94)

gdot_grid = np.geomspace(0.2, 400.0, 180)
eta_high_cm = np.array([cox_merz_viscosity(gm_high, float(gd)) for gd in gdot_grid]) / 1e3
eta_opt_cm = np.array([cox_merz_viscosity(gm_opt, float(gd)) for gd in gdot_grid]) / 1e3

axes[1].axhspan(0.0, ETA_LIM / 1e3, color=COLORS["ice"], alpha=0.65, zorder=0, label=r"$|\eta^{\ast}| \leq 25$ kPa s")
axes[1].axhline(ETA_LIM / 1e3, color=COLORS["carmine"], ls="--", lw=1.1)
axes[1].semilogx(gdot_grid, eta_high_cm, "-", color=COLORS["crimson"], lw=1.8, label="PC-Over (24.5 kg/mol)")
axes[1].semilogx(gdot_grid, eta_opt_cm, "-", color=COLORS["cobalt"], lw=1.8, label="PC-Opt (18.2 kg/mol)")
axes[1].plot([gdot_crit], [ETA_LIM / 1e3], "o", color="#222222", mfc="white", mew=1.3, ms=5.2, zorder=5)
axes[1].set(
    xlabel=r"wall shear rate $\dot{\gamma}_w$ (s$^{-1}$)",
    ylabel=r"Cox-Merz viscosity $|\eta^{\ast}(\dot{\gamma}_w)|$ (kPa s)",
    xlim=(0.2, 400.0),
    ylim=(4.0, 33.0),
)
axes[1].legend(loc="upper left", bbox_to_anchor=(0.02, 0.70), fontsize=6.7)
panel_label(axes[1], "(b)", x=0.86, y=0.94)

show_figure(fig, "sol15_shear_thinning_and_donnan")

# %% [markdown]
# **Figure S15.1.** (a) Simulated membrane osmometry $\Pi / c$ versus $c$ of $100\ \mathrm{kg\ mol^{-1}}$ NaPSS across supporting $1:1$ salt concentrations $c_s \in \{1, 10, 100, 500\}\ \mathrm{mM}$: unscreened Donnan counterions inflate the $c \to 0$ intercept by nearly three orders of magnitude in $1\ \mathrm{mM}$ salt, whereas excess salt with $c_s \ge 100\ \mathrm{mM}$ converges cleanly onto the true macroion intercept $R T / M_n$ (filled square). (b) Cox–Merz dynamic shear-thinning trajectories $\lvert\eta^{\ast}(\dot{\gamma}_w)\rvert$ at $240\ ^{\circ}\mathrm{C}$ for `PC-Over` and `PC-Opt`: shear thinning lowers `PC-Over` below the $25\ \mathrm{kPa\ s}$ viscosity ceiling above $\dot{\gamma}_{\mathrm{crit}}$, though operating at $\mathrm{Wi} = \tau_{\mathrm{rep}}\dot{\gamma}_w > 1$ introduces normal-stress extrudate swell and melt-fracture constraints requiring nonlinear viscoelastic die design.
