# %% [markdown]
# # 15 · Polyelectrolytes and Multi-Constraint Polymer Selection Capstone
#
# **Track:** Part IV — Glass Transition, Semicrystalline Solids, Polyelectrolytes & Design · **Estimated Study Time:** 75–90 minutes
#
# **Companion Reference:** Rubinstein and Colby (2003), Chs. 1–9; Dobrynin and Rubinstein (2005); Manning (1969); Odijk (1977); Skolnick and Fixman (1977)
#
# **Prerequisites:** Chapters 00–14 (Molar-Mass Distributions, Chain Conformations, Solution Osmometry, Entangled Rheology, $T_g$, and Semicrystalline Solids)
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Chapters 00 through 14 developed the core theories of uncharged flexible and semiflexible macromolecules across dilute solutions, blends, rubber networks, entangled melts, glasses, and semicrystalline solids. Before synthesizing those principles into an end-to-end engineering design calculation, we add one indispensable physical interaction missing from neutral chain statistics: **long-range Coulomb electrostatics in aqueous polyelectrolytes**. Ionizable backbones — including DNA, RNA, sodium poly(styrene sulfonate) (NaPSS), and cross-linked polyacrylate superabsorbents — behave radically differently from neutral chains because unscreened $1/r$ repulsion stretches coils into chains of electrostatic blobs, condenses mobile counterions onto highly charged backbones, stiffens persistence length inversely with ionic strength, and generates large Donnan osmotic swelling pressures.
#
# In the second half of this final chapter, we integrate molar-mass distributions (Chapter 01), entanglement networks and reptation viscosity $\eta_0 \propto M_w^{3.4}$ (Chapter 11), WLF temperature shifting (Chapters 12–13), Flory–Fox chain-end $T_g(M_n)$ depression (Chapter 13), and semicrystalline light-scattering haze constraints (Chapter 14) into a **multi-constraint polymer selection capstone with Monte Carlo uncertainty quantification**. Screening six candidate polymers (`PS`, `PMMA`, `PC`, `PET`, `PDMS`, `PE`) for a transparent $95\ ^{\circ}\mathrm{C}$ hot-fill packaging film extruded through a $240\ ^{\circ}\mathrm{C}$ slot die demonstrates how competing lower and upper molar-mass bounds define a narrow feasible processing window — and why batch-to-batch dispersity and die-temperature tolerances must be propagated probabilistically before issuing a material specification.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Formulate the Bjerrum length $l_B$, Debye screening length $\kappa^{-1} \propto I^{-1/2}$, multivalent Manning counterion condensation threshold $z\xi > 1$, Odijk–Skolnick–Fixman (OSF) electrostatic persistence length $l_{\mathrm{OSF}} = l_B / (4\kappa^2 A_{\mathrm{eff}}^2)$, ideal Donnan osmotic pressure $\Pi_{\mathrm{Donnan}}$, and competing $(M_n, M_w, T_{\mathrm{proc}})$ film-design inequalities.
# - **Algorithmic:** Verify OSF electrostatic stiffening by independent 1D Yukawa circular-arc bending quadrature in NumPy alongside `polyphys.polyelectrolytes`, map feasible $(T_{\mathrm{proc}}, M_n)$ design windows by root-bracketing WLF-shifted reptation viscosity, and propagate joint Gaussian uncertainties in $(M_n, \mathcal{D}, T_{\mathrm{proc}})$ over $500$ Monte Carlo draws.
# - **Verification:** Verify Yukawa bending-energy curvature derivatives against exact $l_{\mathrm{OSF}}$ and verify Donnan asymptotic power laws (Tier 1), audit 500-draw Monte Carlo constraint reliability across candidate resins (Tier 2), and delineate where zero-shear polymer physics hands off to non-Newtonian CFD rheometry.
#
# ---
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# ### 2.1 Bjerrum Length, Debye Screening, and Multivalent Manning Condensation
#
# In a dielectric continuum of relative permittivity $\varepsilon_r$ — with $\varepsilon_r \approx 78.4$ for liquid water at $298.15\ \mathrm{K}$ — two elementary charges $e$ separated by distance $r$ interact with bare electrostatic energy $U_{\mathrm{Coul}}(r) = e^2 / (4\pi\varepsilon_0\varepsilon_r r)$. Equating $U_{\mathrm{Coul}}(l_B) = k_B T$ defines the **Bjerrum length** $l_B$, while mobile electrolyte ions of molar concentrations $c_k$ in $\mathrm{mol\ L^{-1}}$ and integer valences $z_k$ screen the pair potential into Yukawa form $(l_B k_B T / r)\exp(-\kappa r)$ over the **Debye screening length** $\kappa^{-1}$:
#
# $$l_B = \frac{e^2}{4\pi\varepsilon_0\varepsilon_r k_B T}, \qquad I = \frac{1}{2}\sum_k c_k z_k^2, \qquad \kappa^{-1} = \left(8\pi l_B N_A \cdot 10^3\ I\right)^{-1/2}. \tag{15.1}$$
#
# Consider a rod-like polyion carrying unit charges spaced axially by contour distance $A$. Near the rod surface where $r \ll \kappa^{-1}$, radial electric field $E_r = e / (2\pi\varepsilon_0\varepsilon_r A r)$ attracts an oppositely charged $z$-valent counterion with potential $u(r) / (k_B T) = 2 z (l_B / A)\ln(r / r_0)$. Integrating the radial Boltzmann factor $\int_{r_0}^{R} 2\pi r \exp[-u(r)/(k_B T)]\ dr = 2\pi r_0^{2 z\xi}\int_{r_0}^{R} r^{1 - 2 z\xi}\ dr$ reveals a logarithmic divergence at $r \to r_0$ whenever $1 - 2 z\xi \le -1$. Defining the **Manning charge-density parameter** $\xi = l_B / A$, counterions of valence $z \ge 1$ condense onto the backbone whenever $z\xi > 1$ until the uncompensated effective charge spacing widens to $A_{\mathrm{eff}}(z) = z l_B$:
#
# $$\xi = \frac{l_B}{A}, \qquad f_{\mathrm{cond}}(z) = \max\left(0,\ 1 - \frac{1}{z\xi}\right), \qquad A_{\mathrm{eff}}(z) = \max\left(A,\ z l_B\right). \tag{15.2}$$
#
# ### 2.2 Odijk–Skolnick–Fixman Electrostatic Stiffening and Donnan Equilibrium
#
# Bending a locally straight polyelectrolyte into a circular arc of small curvature $\mathcal{C} = 1 / R_c \ll \kappa$ shortens chord distance between charges separated by arc length $s$ from $s$ to $r(s) = (2/\mathcal{C})\sin(\mathcal{C} s / 2) = s - \mathcal{C}^2 s^3 / 24 + O(\mathcal{C}^4)$. Expanding the excess screened Yukawa energy per unit contour length around $\mathcal{C} = 0$ yields the **Odijk–Skolnick–Fixman (OSF) electrostatic persistence length**:
#
# $$\frac{\Delta u_{\mathrm{elec}}(\mathcal{C})}{k_B T} = \frac{1}{A_{\mathrm{eff}}^2}\int_0^{\infty}\left[\frac{l_B}{r(s)}e^{-\kappa r(s)} - \frac{l_B}{s}e^{-\kappa s}\right]ds = \frac{l_B \mathcal{C}^2}{24 A_{\mathrm{eff}}^2}\int_0^{\infty} s(1 + \kappa s)e^{-\kappa s}\ ds + O(\mathcal{C}^4) = \frac{1}{2} l_{\mathrm{OSF}}\mathcal{C}^2 + O(\mathcal{C}^4), \tag{15.3}$$
#
# $$l_p(I, z) = l_0 + l_{\mathrm{OSF}}(I, z), \qquad l_{\mathrm{OSF}}(I, z) = \frac{l_B}{4\kappa^2 A_{\mathrm{eff}}(z)^2} = \frac{1}{32\pi\cdot 10^3 N_A I\ A_{\mathrm{eff}}(z)^2} \propto I^{-1}. \tag{15.4}$$
#
# Notice a subtle multivalent consequence of Eq. (15.2) inside Eq. (15.4): for strongly charged chains with $z\xi > 1$, $A_{\mathrm{eff}}(z) = z l_B$, so replacing monovalent salt of $z = 1$ with divalent salt of $z = 2$ at *identical ionic strength $I$* reduces $l_{\mathrm{OSF}}$ by an additional factor of $z^2 = 4$.
#
# When a semipermeable membrane or cross-linked hydrogel traps fixed polyion charges at molarity $c_p$ in $\mathrm{mol\ L^{-1}}$ in contact with a $1:1$ salt reservoir of molarity $c_s$, Donnan chemical-potential equality $c_+^{\mathrm{in}} c_-^{\mathrm{in}} = c_s^2$ combined with interior electroneutrality $c_+^{\mathrm{in}} = c_-^{\mathrm{in}} + c_p$ produces an excess mobile-ion concentration $\Delta c_{\mathrm{ion}} = c_+^{\mathrm{in}} + c_-^{\mathrm{in}} - 2 c_s = \sqrt{c_p^2 + 4 c_s^2} - 2 c_s$, exerting the **ideal Donnan osmotic pressure**:
#
# $$\Pi_{\mathrm{Donnan}}(c_p, c_s) = 10^3 R T\left(\sqrt{c_p^2 + 4 c_s^2} - 2 c_s\right) = \frac{10^3 R T\ c_p^2}{\sqrt{c_p^2 + 4 c_s^2} + 2 c_s} \sim \begin{cases} 10^3 R T\ c_p, & c_s \ll c_p, \\ \dfrac{10^3 R T\ c_p^2}{4 c_s}, & c_s \gg c_p. \end{cases} \tag{15.5}$$
#
# ### 2.3 Multi-Constraint Polymer Selection Capstone: Competing Bounds & Dispersity
#
# Consider specifying a polymer grade for a **transparent hot-fill food-packaging lid film** sterilized and filled at $T_{\mathrm{use}} = 95\ ^{\circ}\mathrm{C}$ equal to $368.15\ \mathrm{K}$ and manufactured by slot-die melt extrusion at nominal die temperature $T_{\mathrm{proc}} = 240\ ^{\circ}\mathrm{C}$ equal to $513.15\ \mathrm{K}$. Every candidate resin characterized by number-average molar mass $M_n$ and dispersity $\mathcal{D} = M_w / M_n \ge 1$ must clear four physical constraints simultaneously:
# 1. **Optical clarity (amorphous non-crystallizing morphology):** Semicrystalline spherulites scatter visible light unless quenched well below the Lauritzen–Hoffman bell curve (Chapter 14); here we require strictly amorphous candidates where $T_m$ is absent.
# 2. **Thermal dimensional stability (sub-$T_g$ creep and ageing margin of $20\ \mathrm{K}$, Chapter 13):**
#
# $$T_g(M_n) = T_{g,\infty} - \frac{K_{\mathrm{FF}}}{M_n} \ge T_{g,\min} = 388.15\ \mathrm{K} \implies M_n \ge M_{n,T_g} = \frac{K_{\mathrm{FF}}}{T_{g,\infty} - T_{g,\min}} \quad (\text{for } T_{g,\infty} > T_{g,\min}). \tag{15.6}$$
#
# 3. **Glassy craze-resistance and film toughness (entanglement network, Chapter 11):** Brittle-to-ductile craze arrest requires at least $Z_{\min} = 8$ entanglement strands per number-average chain:
#
# $$Z(M_n) = \frac{M_n}{M_e} \ge 8.0 \implies M_n \ge M_{n,\mathrm{ent}} = 8 M_e. \tag{15.7}$$
#
# 4. **Slot-die melt-extrusion viscosity ceiling (reptation + WLF, Chapters 11–13):** Entangled zero-shear melt viscosity scales with *weight-average* molar mass $M_w = \mathcal{D} M_n$ above $M_c = 2 M_e$ while shifting with temperature relative to the chain-end-adjusted $T_g(M_n)$:
#
# $$\eta_0(M_n, \mathcal{D}, T_{\mathrm{proc}}) = \eta_c^{\mathrm{ref}} \cdot 10^{\log_{10} a_T(T_{\mathrm{proc}};\ T_g(M_n)) - \log_{10} a_T(T_g^{\mathrm{ref}} + \Delta T_{\mathrm{ref}};\ T_g^{\mathrm{ref}})}\left(\frac{\mathcal{D} M_n}{2 M_e}\right)^{3.4} \le \eta_{\max} = 2.5 \times 10^4\ \mathrm{Pa\ s}. \tag{15.8}$$
#
# Observe how dispersity $\mathcal{D}$ squeezes the feasible window from both sides: end-group $T_g$ and craze toughness constrain $M_n$ from below, whereas die viscosity constrains $M_w = \mathcal{D} M_n$ from above so that $M_{n,\max} \propto \mathcal{D}^{-1}$.
#
# ### 2.4 Notation & SI Units Table
#
# | Symbol | Physical Meaning | SI / Package Unit |
# |---|---|---|
# | $l_B$, $\kappa^{-1}$, $I$ | Bjerrum length, Debye screening length, and molar ionic strength | $\mathrm{nm}$, $\mathrm{nm}$, $\mathrm{mol\ L^{-1}}$ |
# | $A$, $\xi$, $f_{\mathrm{cond}}(z)$, $A_{\mathrm{eff}}$ | Bare charge spacing, Manning $l_B/A$, condensed fraction, and effective spacing | $\mathrm{nm}$, Dimensionless, Dimensionless, $\mathrm{nm}$ |
# | $l_0$, $l_{\mathrm{OSF}}$, $l_p$ | Intrinsic, electrostatic OSF, and total chain persistence lengths | $\mathrm{nm}$ |
# | $c_p$, $c_s$, $\Pi_{\mathrm{Donnan}}$ | Fixed polyion charge molarity, reservoir $1:1$ salt molarity, and Donnan pressure | $\mathrm{mol\ L^{-1}}$, $\mathrm{mol\ L^{-1}}$, $\mathrm{Pa}$ |
# | $M_n$, $M_w$, $\mathcal{D}$, $M_e$ | Number-average, weight-average molar mass, dispersity $M_w/M_n$, and entanglement mass | $\mathrm{g\ mol^{-1}}$, $\mathrm{g\ mol^{-1}}$, Dimensionless, $\mathrm{g\ mol^{-1}}$ |
# | $T_{g,\min}$, $T_{\mathrm{proc}}$, $\eta_{\max}$ | Minimum hot-fill $T_g$ of $388.15\ \mathrm{K}$, slot-die temperature of $513.15\ \mathrm{K}$, and viscosity limit | $\mathrm{K}$, $\mathrm{K}$, $\mathrm{Pa\ s}$ |
#
# ---
#
# ## 3. Inside the Algorithm
#
# We execute and verify both parts transparently:
# 1. **Tier 1 — Independent Yukawa Circular-Arc Quadrature vs Analytical OSF Formula:** Numerically integrate Eq. (15.3) over $s \in (0, 18\kappa^{-1}]$ at small arc curvature $\mathcal{C} = 10^{-3}\ \kappa$ using composite Simpson quadrature (`integrate`) to extract $l_{\mathrm{OSF}}^{\mathrm{num}} = (2 / \mathcal{C}^2)[\Delta u_{\mathrm{elec}}(\mathcal{C})/(k_B T)]$, verifying agreement with `osf_persistence_length` for both monovalent $z = 1$ and divalent $z = 2$ counterions across four decades of ionic strength.
# 2. **Tier 1 — Capstone Window Root-Finding:** Screen `PE`, `PDMS`, `PET`, `PS`, `PMMA`, and `PC` (using `POLYMERS` entries directly and representative literature values from Fetters et al. 1994 and Hiemenz and Lodge 2007 for `PC` and `PET`), bracket $M_{n,\max}(T_{\mathrm{proc}})$ via `bisect` on Eq. (15.8), and verify window boundaries to machine precision.
# 3. **Tier 2 — 500-Draw Monte Carlo Reliability Audit:** Perturb nominal specifications by independent Gaussian manufacturing and metrology uncertainties — $\sigma_{M_n} = 0.04 M_{n,\mathrm{nom}}$ for $\pm 4\%$ GPC/reactor drift, $\sigma_{\mathcal{D}} = 0.05$ for $\pm 0.05$ dispersity variation, and $\sigma_T = 2.0\ \mathrm{K}$ for $\pm 2\ \mathrm{K}$ slot-die zone control — across $500$ draws to contrast edge-of-window specifications (`PC-Low`, `PC-High`) against a centered specification (`PC-Opt`).
#
# > **Numerical Watch-Outs:**
# > - **Catastrophic cancellation in Donnan pressure at high salt where $c_s \gg c_p$:** Naive evaluation of $\sqrt{c_p^2 + 4 c_s^2} - 2 c_s$ loses significant digits when $2 c_s \gg c_p$; multiply and divide by the conjugate $\sqrt{c_p^2 + 4 c_s^2} + 2 c_s$ as in Eq. (15.5) and `donnan_osmotic_pressure`.
# > - **Coupled $T_g(M_n)$ inside WLF melt viscosity:** Lowering $M_n$ depresses $T_g(M_n)$ via Flory–Fox, slightly increasing $T_{\mathrm{proc}} - T_g(M_n)$ and softening WLF friction; solving $\eta_0(M_n, \mathcal{D}, T_{\mathrm{proc}}) = \eta_{\max}$ by `bisect` captures this nonlinear coupling without approximation.
# > - **Scope of zero-shear $\eta_0 \le \eta_{\max}$ screening:** Capping $\eta_0$ guarantees conservative Newtonian extrudability; if a high-$M_w$ grade relies on high-Weissenberg shear thinning inside the slot die, 1D/2D non-Newtonian momentum balances must replace $\eta_0$ (see Section 5).

# %%
import math
from polyphys.dynamics import plateau_modulus, viscosity_molar_mass_scaling
from polyphys.glass_transition import flory_fox_tg, wlf_log_shift
from polyphys.polyelectrolytes import (
    bjerrum_length,
    condensed_fraction,
    debye_length,
    donnan_osmotic_pressure,
    effective_charge_spacing,
    manning_parameter,
    osf_persistence_length,
    total_persistence_length,
)
from polyphys.polymers import POLYMERS, Polymer
from polyphys.solvers import bisect, integrate


def osf_from_yukawa_arc_quadrature(charge_spacing: float, ionic_strength_m: float, valence: int = 1) -> float:
    """Tier 1 independent quadrature of Eq. (15.3) bending energy along a circular arc of curvature C."""
    lb = bjerrum_length(298.15)
    a_eff = effective_charge_spacing(charge_spacing, 298.15, valence=valence)
    inv_kappa = debye_length(ionic_strength_m, 298.15)
    kappa = 1.0 / inv_kappa
    curv = 1.0e-3 * kappa

    def integrand(s: float) -> float:
        if s == 0.0:
            return 0.0
        r_chord = (2.0 / curv) * math.sin(0.5 * curv * s)
        return (lb / r_chord) * math.exp(-kappa * r_chord) - (lb / s) * math.exp(-kappa * s)

    du_per_kt = (1.0 / (a_eff**2)) * integrate(integrand, 0.0, 18.0 * inv_kappa, n=1200)
    return 2.0 * du_per_kt / (curv**2)


# 1. Tier 1: Polyelectrolyte Manning condensation, Yukawa-arc OSF verification, and Donnan scaling
a_pss, l0_pss = 0.25, 1.0  # NaPSS monomer spacing [nm] and bare persistence length [nm]
a_dna, l0_dna = 0.17, 50.0
xi_dna = manning_parameter(a_dna)
f_cond_z = [condensed_fraction(a_dna, valence=z) for z in (1, 2, 3)]
assert xi_dna > 4.0 and f_cond_z[0] < f_cond_z[1] < f_cond_z[2]

i_check = np.geomspace(1e-4, 0.5, 9)
osf_quad_z1 = np.array([osf_from_yukawa_arc_quadrature(a_pss, float(iv), valence=1) for iv in i_check])
osf_exact_z1 = np.array([osf_persistence_length(a_pss, float(iv), valence=1) for iv in i_check])
osf_exact_z2 = np.array([osf_persistence_length(a_pss, float(iv), valence=2) for iv in i_check])
osf_rel_l2 = float(np.linalg.norm(osf_quad_z1 - osf_exact_z1) / np.linalg.norm(osf_exact_z1))
assert osf_rel_l2 < 2e-5
assert np.allclose(osf_exact_z1 / osf_exact_z2, 4.0, rtol=1e-13)  # exact z^2 = 4 condensation reduction

# Check Donnan osmotic pressure low-salt plateau and high-salt 1/c_s asymptote
cp_gel = 0.20
pi_low_salt = donnan_osmotic_pressure(cp_gel, 1e-7, 298.15)
pi_ideal_counterions = 1e3 * polyphys.R_GAS * 298.15 * cp_gel
pi_high_salt = donnan_osmotic_pressure(cp_gel, 50.0, 298.15)
pi_virial_asymptote = 1e3 * polyphys.R_GAS * 298.15 * (cp_gel**2) / (4.0 * 50.0)
assert np.isclose(pi_low_salt, pi_ideal_counterions, rtol=1e-5)
assert np.isclose(pi_high_salt, pi_virial_asymptote, rtol=1e-4)

# 2. Capstone Material Screening: PS, PMMA, PC, PET, PDMS, PE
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
    notes="amorphous engineering polycarbonate; M_e from Fetters et al. (1994)",
)
pet_poly = Polymer(
    "poly(ethylene terephthalate)",
    "PET",
    "-(O-CH2-CH2-O-CO-C6H4-CO)-",
    192.17,
    10,
    0.145,
    4.2,
    1.45,
    190.0,
    1.33,
    543.15,
    Tg=348.0,
    Tm=538.0,
    entanglement_mass=1450.0,
    notes="semicrystalline polyester",
)

candidate_db: dict[str, tuple[Polymer, float, float]] = {
    # key -> (Polymer, Flory-Fox K [K g/mol], critical-mass viscosity eta_c at Tg_inf + 90 K [Pa s])
    "PE": (POLYMERS["PE"], 4.0e4, 4.0),
    "PDMS": (POLYMERS["PDMS"], 3.5e4, 2.5),
    "PET": (pet_poly, 9.0e4, 8.0),
    "PS": (POLYMERS["PS"], 1.0e5, 3.31),
    "PMMA": (POLYMERS["PMMA"], 2.1e5, 3.57),
    "PC": (pc_poly, 1.2e5, 9.50),
}

TG_MIN_REQ = 388.15  # K (95 degC hot-fill + 20 K creep/ageing margin)
Z_MIN_REQ = 8.0
T_PROC_NOM = 513.15  # K (240 degC slot-die melt temperature)
ETA_MAX_REQ = 2.5e4  # Pa s
DISP_NOM = 1.80


def melt_zero_shear_viscosity(poly: Polymer, k_ff: float, eta_c_90: float, mn: float, disp: float, t_proc: float) -> float:
    """Zero-shear melt viscosity eta_0(M_w = D*M_n, T_proc) via reptation M^3.4 + WLF relative to Tg(M_n)."""
    assert poly.Tg is not None and poly.entanglement_mass is not None
    tg_mn = flory_fox_tg(mn, poly.Tg, k_ff)
    mc = 2.0 * poly.entanglement_mass
    # Corresponding-states WLF shift from Tg(M_n) + 90 K to T_proc
    log_shift = wlf_log_shift(t_proc, tg_mn) - wlf_log_shift(tg_mn + 90.0, tg_mn)
    eta_c_t = eta_c_90 * (10.0**log_shift)
    return viscosity_molar_mass_scaling(disp * mn, mc, eta_c_t, exponent=3.4)


print("STEP 1 - Deterministic Screening of 6 Candidate Polymers (95 degC hot-fill, Tg >= 388.15 K):")
screening_verdicts = {}
for key, (poly, _k_ff, _eta_c90) in candidate_db.items():
    amorphous = poly.Tm is None
    tg_ok = (poly.Tg is not None) and (poly.Tg > TG_MIN_REQ)
    if not amorphous:
        verdict = "eliminated (crystallizes -> optical haze)"
    elif not tg_ok:
        verdict = f"eliminated (Tg,inf = {poly.Tg:.1f} K < {TG_MIN_REQ:.2f} K)"
    else:
        verdict = "qualifies for (Mn, T_proc) window sizing"
    screening_verdicts[key] = (amorphous and tg_ok, verdict)
    print(f"  {key:>4}: Tg,inf = {poly.Tg:6.1f} K, M_e = {poly.entanglement_mass:7.0f} g/mol -> {verdict}")

assert [k for k, (ok, _) in screening_verdicts.items() if ok] == ["PC"]

# Size exact deterministic PC operating window at T_proc = 513.15 K, D = 1.80
mn_tg_pc = 1.2e5 / (pc_poly.Tg - TG_MIN_REQ)
mn_ent_pc = Z_MIN_REQ * pc_poly.entanglement_mass
mn_lower_pc = max(mn_tg_pc, mn_ent_pc)
mn_upper_pc = bisect(
    lambda mn: melt_zero_shear_viscosity(pc_poly, 1.2e5, 9.50, mn, DISP_NOM, T_PROC_NOM) - ETA_MAX_REQ,
    5.0e3,
    6.0e4,
)
assert mn_lower_pc < mn_upper_pc
assert np.isclose(
    melt_zero_shear_viscosity(pc_poly, 1.2e5, 9.50, mn_upper_pc, DISP_NOM, T_PROC_NOM),
    ETA_MAX_REQ,
    rtol=1e-11,
)
mn_opt_pc = math.sqrt(mn_lower_pc * mn_upper_pc)

# Map upper bound M_n,max(T_proc) across T_proc in [493.15, 543.15] K (220 to 270 degC)
t_proc_sweep = np.linspace(493.15, 543.15, 101)
mn_max_curve = np.array([
    bisect(
        lambda mn, tp=float(tv): melt_zero_shear_viscosity(pc_poly, 1.2e5, 9.50, mn, DISP_NOM, tp) - ETA_MAX_REQ,
        4.0e3,
        1.2e5,
    )
    for tv in t_proc_sweep
])

# 3. Tier 2: 500-Draw Monte Carlo UQ (+-4% Mn, +-0.05 D, +-2 K T_proc) across candidates and PC grades
rng15 = np.random.default_rng(202615)
N_MC = 500
mc_specs = [
    ("PS", "PS", 1.25e5),
    ("PMMA", "PMMA", 1.30e5),
    ("PET", "PET", 1.80e4),
    ("PC-Low", "PC", 1.46e4),
    ("PC-Opt", "PC", mn_opt_pc),
    ("PC-High", "PC", 2.27e4),
]

mc_summary = {}
for label, db_key, mn_nom in mc_specs:
    poly, k_ff, ec90 = candidate_db[db_key]
    mn_draws = mn_nom * (1.0 + 0.04 * rng15.standard_normal(N_MC))
    d_draws = np.maximum(1.02, DISP_NOM + 0.05 * rng15.standard_normal(N_MC))
    t_draws = T_PROC_NOM + 2.0 * rng15.standard_normal(N_MC)

    pass_clear = np.full(N_MC, poly.Tm is None, dtype=bool)
    tg_draws = np.array([flory_fox_tg(float(m), poly.Tg, k_ff) for m in mn_draws])
    pass_tg = tg_draws >= TG_MIN_REQ
    pass_z = (mn_draws / poly.entanglement_mass) >= Z_MIN_REQ
    eta_draws = np.array([
        melt_zero_shear_viscosity(poly, k_ff, ec90, float(m), float(d), float(tp))
        for m, d, tp in zip(mn_draws, d_draws, t_draws)
    ])
    pass_eta = eta_draws <= ETA_MAX_REQ
    pass_joint = pass_clear & pass_tg & pass_z & pass_eta

    mc_summary[label] = {
        "p_tg": float(np.mean(pass_clear & pass_tg)) * 100.0,
        "p_z": float(np.mean(pass_z)) * 100.0,
        "p_eta": float(np.mean(pass_eta)) * 100.0,
        "p_joint": float(np.mean(pass_joint)) * 100.0,
        "eta_ci": np.percentile(eta_draws, [2.5, 97.5]),
    }

assert mc_summary["PS"]["p_joint"] == 0.0 and mc_summary["PMMA"]["p_joint"] == 0.0 and mc_summary["PET"]["p_joint"] == 0.0
assert mc_summary["PC-Opt"]["p_joint"] > 96.0
assert mc_summary["PC-Opt"]["p_joint"] > mc_summary["PC-Low"]["p_joint"] + 15.0
assert mc_summary["PC-Opt"]["p_joint"] > mc_summary["PC-High"]["p_joint"] + 20.0

gn_pc_die = plateau_modulus(pc_poly.density, pc_poly.entanglement_mass, T_PROC_NOM)
print(
    f"\n[Tier 1 Polyelectrolytes] Yukawa-arc quadrature vs OSF rel L2 = {osf_rel_l2:.2e} | "
    f"DNA condensed fraction (z=1,2,3) = ({f_cond_z[0]:.3f}, {f_cond_z[1]:.3f}, {f_cond_z[2]:.3f})\n"
    f"[Tier 1 PC Design Window at 240 degC, D=1.80] Mn_min = {mn_lower_pc/1e3:.2f} kg/mol (8*M_e), "
    f"Mn_max = {mn_upper_pc/1e3:.2f} kg/mol (eta_0 = 25 kPa s), Mn_opt = {mn_opt_pc/1e3:.2f} kg/mol "
    f"(G_N^0 = {gn_pc_die/1e6:.2f} MPa)\n"
    f"[Tier 2 500-Draw Monte Carlo Joint Reliability] "
    + ", ".join(f"{k}: {v['p_joint']:.1f}%" for k, v in mc_summary.items())
)

# %% [markdown]
# ---
#
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 15.1 illustrates charged-chain electrostatics: panel (a) verifies Manning-renormalized OSF stiffening $l_{\mathrm{OSF}} \propto I^{-1}$ for NaPSS across four decades of ionic strength in monovalent $z = 1$ versus divalent $z = 2$ salt against independent Yukawa bending-energy quadrature, while panel (b) tracks the Donnan osmotic-pressure crossover from trapped-counterion plateau $R T c_p$ to screened $c_s^{-1}$ decay. Figure 15.2 presents the engineering film-selection capstone: panel (a) maps polycarbonate's feasible $(T_{\mathrm{proc}}, M_n)$ slot-die extrusion window between the entanglement craze-toughness floor $8 M_e$ and the WLF+reptation melt-viscosity ceiling, and panel (b) compares 500-draw Monte Carlo constraint pass rates across candidate polymers and polycarbonate specifications.

# %%
fig, axes = figure(1, 2)

i_dense = np.geomspace(1e-4, 1.0, 200)
losf_z1 = np.array([osf_persistence_length(a_pss, float(iv), valence=1) for iv in i_dense])
losf_z2 = np.array([osf_persistence_length(a_pss, float(iv), valence=2) for iv in i_dense])
lp_tot_z1 = np.array([total_persistence_length(l0_pss, a_pss, float(iv), valence=1) for iv in i_dense])

axes[0].loglog(i_dense, lp_tot_z1, "--", color=COLORS["cerulean"], lw=1.4, label=r"NaPSS $l_0 + l_{\mathrm{OSF}}$ ($z=1$)")
axes[0].loglog(i_dense, losf_z1, "-", color=COLORS["cobalt"], lw=1.7, label=r"$l_{\mathrm{OSF}}$ ($z=1$)")
axes[0].loglog(
    i_check,
    osf_quad_z1,
    "o",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label="Yukawa arc quadrature",
)
axes[0].loglog(i_dense, losf_z2, "-.", color=COLORS["crimson"], lw=1.7, label=r"$l_{\mathrm{OSF}}$ ($z=2$, $4\times$ lower)")
slope_triangle(axes[0], 5.5e-3, 2.2e1, -1.0, width_decades=0.70, label=r"$I^{-1}$", above=True)
axes[0].set(
    xlabel=r"ionic strength $I$ (mol L$^{-1}$)",
    ylabel=r"persistence length (nm)",
    xlim=(8e-5, 1.3),
    ylim=(4e-3, 8e2),
)
axes[0].legend(loc="lower left", fontsize=6.4)
panel_label(axes[0], "(a)", x=0.86, y=0.94)

cs_dense = np.geomspace(1e-4, 2.0, 220)
for cp_val, col, ls in [(0.20, COLORS["cobalt"], "-"), (0.05, COLORS["crimson"], "--")]:
    pi_curve = np.array([donnan_osmotic_pressure(cp_val, float(cs), 298.15) for cs in cs_dense]) / 1e3
    axes[1].loglog(cs_dense, pi_curve, ls, color=col, lw=1.7, label=rf"$c_p = {cp_val:.2f}$ mol L$^{{-1}}$")
    axes[1].axvline(0.5 * cp_val, color=col, ls=":", lw=0.9)

slope_triangle(axes[1], 0.30, 65.0, -1.0, width_decades=0.55, label=r"$c_s^{-1}$", above=True)
axes[1].set(
    xlabel=r"reservoir $1:1$ salt $c_s$ (mol L$^{-1}$)",
    ylabel=r"Donnan pressure $\Pi_{\mathrm{Donnan}}$ (kPa)",
    xlim=(8e-5, 2.4),
    ylim=(1.5, 1.2e3),
)
axes[1].legend(loc="lower left", fontsize=6.9)
panel_label(axes[1], "(b)", x=0.86, y=0.94)

show_figure(fig, "15_polyelectrolytes_and_screening")

# %%
import matplotlib.ticker as mticker

fig, axes = figure(1, 2)

t_proc_c = t_proc_sweep - 273.15
mn_max_kg = mn_max_curve / 1e3
mn_floor_kg = mn_lower_pc / 1e3
mn_tg_kg = mn_tg_pc / 1e3

feasible_mask = mn_max_kg >= mn_floor_kg
axes[0].fill_between(
    t_proc_c,
    np.full_like(t_proc_c, mn_floor_kg),
    np.maximum(mn_floor_kg, mn_max_kg),
    where=feasible_mask,
    color=COLORS["ice"],
    alpha=0.80,
    label="feasible PC window",
)
axes[0].plot(t_proc_c, mn_max_kg, "-", color=COLORS["crimson"], lw=1.8, label=r"$\eta_0 \leq 25$ kPa s ceiling")
axes[0].axhline(mn_floor_kg, color=COLORS["cobalt"], ls="--", lw=1.6, label=r"toughness $Z = M_n/M_e \geq 8$")
axes[0].axhline(mn_tg_kg, color=COLORS["plum"], ls=":", lw=1.3, label=r"$T_g(M_n) \geq 115\ ^\circ$C")
axes[0].errorbar(
    [T_PROC_NOM - 273.15],
    [mn_opt_pc / 1e3],
    xerr=[4.0],
    yerr=[2.0 * 0.04 * mn_opt_pc / 1e3],
    fmt="o",
    color="#222222",
    mfc="white",
    mew=1.3,
    ms=5.0,
    capsize=2.5,
    lw=1.1,
    label=r"PC-Opt ($\pm 2\sigma$)",
)
axes[0].set(
    xlabel=r"slot-die temperature $T_{\mathrm{proc}}$ ($^\circ$C)",
    ylabel=r"number-average $M_n$ (kg mol$^{-1}$)",
    xlim=(220.0, 270.0),
    ylim=(2.0, 42.0),
)
axes[0].legend(loc="upper left", fontsize=6.4)
panel_label(axes[0], "(a)", x=0.86, y=0.18)

labels_mc = list(mc_summary.keys())
x_idx = np.arange(len(labels_mc))
w_bar = 0.25
p_tg_arr = [mc_summary[k]["p_tg"] for k in labels_mc]
p_z_arr = [mc_summary[k]["p_z"] for k in labels_mc]
p_eta_arr = [mc_summary[k]["p_eta"] for k in labels_mc]
p_joint_arr = [mc_summary[k]["p_joint"] for k in labels_mc]

axes[1].axhspan(95.0, 102.0, color=COLORS["ice"], alpha=0.60, zorder=0)
axes[1].axhline(95.0, color=COLORS["carmine"], ls="--", lw=1.0, label="95% target")
axes[1].bar(x_idx - w_bar, p_z_arr, width=w_bar, color=COLORS["cerulean"], label=r"$Z \geq 8$")
axes[1].bar(x_idx, p_eta_arr, width=w_bar, color=COLORS["salmon"], label=r"$\eta_0 \leq 25$ kPa s")
axes[1].bar(x_idx + w_bar, p_joint_arr, width=w_bar, color=COLORS["cobalt"], label="joint pass (all 4)")

axes[1].xaxis.set_minor_locator(mticker.NullLocator())
axes[1].set(
    xticks=x_idx,
    xticklabels=labels_mc,
    xlim=(-0.6, len(labels_mc) - 0.4),
    ylim=(0.0, 136.0),
    yticks=[0, 20, 40, 60, 80, 100],
    ylabel="500-draw MC pass rate (%)",
)
axes[1].tick_params(axis="x", labelsize=7.4)
axes[1].legend(loc="upper left", ncol=2, fontsize=6.2, columnspacing=0.9)
panel_label(axes[1], "(b)", x=0.89, y=0.95)

show_figure(fig, "15_capstone_design_window")

# %% [markdown]
# **Figure 15.1.** (a) Manning-renormalized Odijk–Skolnick–Fixman electrostatic persistence length $l_{\mathrm{OSF}}(I)$ and total persistence length $l_0 + l_{\mathrm{OSF}}(I)$ of NaPSS with $A = 0.25\ \mathrm{nm}$ and $l_0 = 1.0\ \mathrm{nm}$ in aqueous electrolyte at $25\ ^{\circ}\mathrm{C}$: open circles show independent 1D Yukawa circular-arc bending quadrature matching Eq. (15.4) across $I^{-1}$, while divalent counterions of valence $z = 2$ lower $l_{\mathrm{OSF}}$ fourfold at fixed ionic strength via stronger Manning condensation to $A_{\mathrm{eff}} = 2 l_B$. (b) Ideal Donnan osmotic swelling pressure $\Pi_{\mathrm{Donnan}}(c_s)$ for fixed polyion charge concentrations $c_p \in \{0.05, 0.20\}\ \mathrm{mol\ L^{-1}}$, marking the $c_s = c_p / 2$ crossover (vertical dotted lines) between the salt-free trapped-counterion plateau $R T c_p$ and the screened $c_s^{-1}$ decay.
#
# **Figure 15.2.** (a) Competing molar-mass bounds for amorphous bisphenol-A polycarbonate at $\mathcal{D} = 1.80$ in a $95\ ^{\circ}\mathrm{C}$ hot-fill lid film extruded through a slot die: WLF softening opens the upper viscosity ceiling $M_{n,\max}(T_{\mathrm{proc}})$ above the entanglement craze-toughness floor $8 M_e = 14.24\ \mathrm{kg\ mol^{-1}}$ once $T_{\mathrm{proc}} > 224\ ^{\circ}\mathrm{C}$, with the centered nominal grade `PC-Opt` at $240\ ^{\circ}\mathrm{C}$ and $M_n = 18.2\ \mathrm{kg\ mol^{-1}}$ with $\pm 2\sigma$ crossbars safely buffered inside the shaded feasible window. (b) Five-hundred-draw Monte Carlo constraint reliability under $\pm 4\%\ M_n$, $\pm 0.05\ \mathcal{D}$, and $\pm 2\ \mathrm{K}$ die-temperature scatter: `PS`, `PMMA`, and `PET` fail optical clarity or $T_g \ge 115\ ^{\circ}\mathrm{C}$ with $0\%$ joint pass, edge grades `PC-Low` and `PC-High` suffer craze-floor or viscosity-ceiling rejections, and `PC-Opt` exceeds the $95\%$ joint reliability target.
#
# ### How to Read Figures 15.1 and 15.2
# - **Figure 15.1(a)–(b) curves and markers (Tier 1 — Independent Numerical Quadrature & Exact Asymptotics):** Open circles in panel (a) evaluate composite Simpson quadrature of the screened Yukawa curvature integrand Eq. (15.3) to relative $L_2$ error $< 2 \times 10^{-5}$ against `osf_persistence_length`; panel (b) evaluates conjugate-stabilized `donnan_osmotic_pressure` verified against both $c_s \to 0$ and $c_s \to \infty$ analytical limits.
# - **Figure 15.2(a) window boundaries (Tier 1 Root-Finding on Tier 3 Representative Polymer Constants):** Horizontal lines evaluate analytical lower bounds Eqs. (15.6)–(15.7), while the crimson curve brackets Eq. (15.8) via `bisect` to relative residual $< 10^{-11}$ across $101$ die temperatures.
# - **Figure 15.2(b) reliability bars (Tier 2 — Synthetic Monte Carlo UQ & Decision Adequacy):** Grouped bars report empirical pass percentages over $500$ joint Gaussian perturbations in $(M_n, \mathcal{D}, T_{\mathrm{proc}})$, demonstrating why nominal deterministic feasibility — satisfied by both `PC-Low` and `PC-High` — is insufficient without uncertainty margins.
#
# ---
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# - **Conditional nature of the `PC-Opt` recommendation:** Recommending `PC-Opt` at $M_n \approx 18.2\ \mathrm{kg\ mol^{-1}}$ and $\mathcal{D} \approx 1.80$ extruded at $240\ ^{\circ}\mathrm{C}$ is conditioned on dry resin handling: polycarbonate ester-carbonate linkages hydrolyze rapidly in the melt if residual moisture exceeds $0.02\ \mathrm{wt}\%$, driving $M_n$ downward toward the $8 M_e = 14.24\ \mathrm{kg\ mol^{-1}}$ craze-brittleness cliff during extrusion. Pre-drying resin hoppers at $120\ ^{\circ}\mathrm{C}$ and verifying post-die sheet $M_n$ by SEC/GPC are therefore mandatory commissioning checks.
# - **Bridge forward to the *Computational Rheology* trilogy:** Equation (15.8) caps *zero-shear* viscosity $\eta_0 \le 2.5 \times 10^4\ \mathrm{Pa\ s}$, which holds strictly when the slot-die Weissenberg number $\mathrm{Wi} = \tau_{\mathrm{rep}}\dot{\gamma}_w \ll 1$. At commercial line speeds, wall shear rates $\dot{\gamma}_w \sim 50\ \text{to}\ 300\ \mathrm{s^{-1}}$ exceed $\tau_{\mathrm{rep}}^{-1}$, entering the nonlinear shear-thinning regime where apparent viscosity falls substantially below $\eta_0$:
#   - **[Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** develops 1D Carreau–Yasuda and power-law viscometric slot/pipe balances, wall-slip diagnostics, and residual-bootstrap throughput intervals.
#   - **[Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** extends linear Generalized Maxwell spectra into 3D frame-indifferent differential constitutive equations (Giesekus, PTT, FENE-P, Rolie-Poly) predicting extrudate die swell and normal-stress differences $N_1, N_2$.
#   - **[Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** introduces log-conformation and DEVSS-G mixed finite-element solvers for 2D/3D coat-hanger slot-die manifold CFD at high Weissenberg number.
#
# > **Self-Check Question 1:** For B-DNA with $A = 0.17\ \mathrm{nm}$ in water at $25\ ^{\circ}\mathrm{C}$ where $l_B \approx 0.715\ \mathrm{nm}$, why does replacing $10\ \mathrm{mM}$ $\mathrm{NaCl}$ at $I = 0.010\ \mathrm{M}$ and $z = 1$ with $3.33\ \mathrm{mM}$ $\mathrm{MgCl_2}$ — or any divalent buffer adjusted to the *exact same* ionic strength $I = 0.010\ \mathrm{M}$ and Debye length $\kappa^{-1}$ — still cut the OSF electrostatic persistence length by a factor of four?
# >
# > *Answer:* Although $\kappa^{-1}$ depends only on ionic strength $I$, Manning counterion condensation depends on counterion valence $z$ through the instability threshold $z\xi > 1$. Divalent counterions with $z = 2$ condense until effective axial charge spacing reaches $A_{\mathrm{eff}}(2) = 2 l_B$ rather than $A_{\mathrm{eff}}(1) = l_B$, halving the uncompensated linear charge density along the DNA backbone and reducing $l_{\mathrm{OSF}} = l_B / (4\kappa^2 A_{\mathrm{eff}}^2)$ by $2^2 = 4$.
#
# > **Self-Check Question 2:** Suppose two polycarbonate suppliers offer resins with identical weight-average molar mass $M_w = 32.8\ \mathrm{kg\ mol^{-1}}$: Supplier A provides $\mathcal{D} = 1.80$ giving $M_n = 18.2\ \mathrm{kg\ mol^{-1}}$, whereas Supplier B blends low- and high-$M$ fractions giving $\mathcal{D} = 2.60$ and $M_n = 12.6\ \mathrm{kg\ mol^{-1}}$. How do their slot-die melt viscosities and solid-film craze toughnesses compare?
# >
# > *Answer:* Because $\eta_0 \propto M_w^{3.4}$ is governed primarily by weight-average molar mass aside from a small $< 3\ \mathrm{K}$ Flory–Fox shift in $T_g(M_n)$, both resins exhibit nearly the same slot-die melt viscosity at $240\ ^{\circ}\mathrm{C}$. However, Supplier B's broad low-molar-mass tail depresses $M_n$ to $12.6\ \mathrm{kg\ mol^{-1}} < 8 M_e = 14.24\ \mathrm{kg\ mol^{-1}}$ with $Z = 7.08 < 8$, leaving the cooled glassy film vulnerable to brittle crazing and fracture.
#
# ---
#
# ## 6. Exercises
#
# 1. **Verify:** For strongly charged B-DNA with $A = 0.17\ \mathrm{nm}$ at $25\ ^{\circ}\mathrm{C}$ and $I = 5\ \mathrm{mM}$, verify across valences $z \in \{1, 2, 3\}$ that `effective_charge_spacing(A, valence=z) == z * bjerrum_length()`, confirm that `osf_persistence_length` scales exactly as $z^{-2}$ at fixed $I$, and verify that `donnan_osmotic_pressure(c_p, c_s)` matches $10^3 R T c_p [1 - 2(c_s/c_p) + \dots]$ as $c_s / c_p \to 0$ and $10^3 R T c_p^2 / (4 c_s)$ as $c_s / c_p \to \infty$.
# 2. **Diagnose:** Simulate membrane osmometry of NaPSS with $M_n = 1.0 \times 10^5\ \mathrm{g\ mol^{-1}}$ and monomer molar mass per sulfonate charge $M_0 = 206\ \mathrm{g\ mol^{-1}}$ across polymer mass concentrations $c \in \{0.5, 1.0, 2.0, 4.0\}\ \mathrm{g\ L^{-1}}$ where total measured pressure is $\Pi(c) = 10^3 R T (c / M_n) + \Pi_{\mathrm{Donnan}}(c / M_0, c_s)$. Fit $\Pi(c)/c$ linearly versus $c$ to extrapolate $(\Pi/c)_{c \to 0} = 10^3 R T / M_{n,\mathrm{app}}$ across supporting salt molarities $c_s \in \{10^{-3}, 10^{-2}, 10^{-1}, 0.5\}\ \mathrm{mol\ L^{-1}}$, explaining why low-salt osmometry yields a severely underestimated apparent molar mass $M_{n,\mathrm{app}} \ll M_n$ whereas excess salt recovers $M_n$.
# 3. **Extend:** Construct a 15-mode Doi–Edwards reptation Prony spectrum (`GeneralizedMaxwell`) for an over-ceiling polycarbonate grade `PC-Over` with $M_n = 24.5\ \mathrm{kg\ mol^{-1}}$ and $\mathcal{D} = 1.80$ at $T_{\mathrm{proc}} = 513.15\ \mathrm{K}$ matching its zero-shear viscosity $\eta_0 = \frac{\pi^2}{12}G_N^0 \tau_{\mathrm{rep}} > 25\ \mathrm{kPa\ s}$, and evaluate its Cox–Merz shear-thinning viscosity curve $\eta(\dot{\gamma}) \approx \lvert\eta^{\ast}(\omega = \dot{\gamma})\rvert$ (`cox_merz_viscosity`) across $\dot{\gamma} \in [0.2, 400]\ \mathrm{s^{-1}}$. Determine the critical wall shear rate $\dot{\gamma}_{\mathrm{crit}}$ above which `PC-Over` drops below the $2.5 \times 10^4\ \mathrm{Pa\ s}$ die viscosity limit, and state what additional viscoelastic instabilities limit slot-die operation at high Weissenberg number.
#
# [Executed worked solutions](../../solutions/part4_transitions_design/15_polyelectrolytes_and_design_capstone_solutions.ipynb) · [Notation](../../docs/notation.md)
