"""Elementary Polymer Physics - Week 15 - Example 1: integrated design problem - a transparent hot-fill lid film.

Brief: choose a polymer and a molar mass for a transparent, stiff film used up to 70 degC (hot-filled food
trays). The film is made either by melt extrusion (melt viscosity <= 1e4 Pa s at the die) or by solvent
casting (a 10 wt% solution must be well below the semidilute-entangled viscosity limit). The problem ties
together Week 1 (molar mass), Weeks 2-3 (chain size), Weeks 5-6 (solution thermodynamics, [eta], c*),
Week 12 (entanglements, eta ~ M^3.4, plateau modulus) and Week 13 (Tg, Flory-Fox, WLF).
All viscosity reference values are illustrative order-of-magnitude numbers; the logic is the point.
Reading: R&C Chapters 1, 2, 5 and 9; Hiemenz & Lodge Chapters 9 and 12.
"""

import math

from polyphys.dynamics import plateau_modulus, viscosity_molar_mass_scaling
from polyphys.glass_transition import flory_fox_tg, wlf_log_shift
from polyphys.polymers import CHI_PARAMETERS, MARK_HOUWINK, POLYMERS

T_USE = 273.15 + 70.0  # K, maximum service temperature
TG_MARGIN = 20.0  # K, Tg must exceed the service temperature by this much (creep, ageing)
Z_MIN = 8.0  # entanglements per chain for craze resistance / toughness (rule of thumb M > ~8 M_e)
ETA_MAX = 1.0e4  # Pa s, extrusion limit at the die
DT_PROC = 100.0  # K, die temperature = Tg + 100 K (below degradation)
# Flory-Fox constants K [K g/mol] (approximate literature values) and glassy Young's moduli [GPa]
FLORY_FOX_K = {"PS": 1.0e5, "PMMA": 2.1e5}
E_GLASS = {"PS": 3.2, "PMMA": 3.1}
# Illustrative melt-viscosity reference: eta_0 = 1e4 Pa s at M = 200 kg/mol, 90 K above Tg (same as w13_11),
# assumed to hold at the same T - Tg for both polymers (corresponding-states estimate).
ETA_REF, M_REF, DT_REF = 1.0e4, 2.0e5, 90.0

print("STEP 1 - Screen the database: amorphous (transparent) and Tg >= T_use + margin")
print(f"{'polymer':>7} {'Tg [degC]':>10} {'Tm [degC]':>10}  verdict")
candidates = []
for key, p in POLYMERS.items():
    amorphous = p.Tm is None
    hot_enough = p.Tg >= T_USE + TG_MARGIN
    verdict = "candidate" if amorphous and hot_enough else ("crystallises (hazy)" if not amorphous else "Tg too low")
    tm = "-" if p.Tm is None else f"{p.Tm - 273.15:.0f}"
    print(f"{key:>7} {p.Tg - 273.15:>10.0f} {tm:>10}  {verdict}")
    if amorphous and hot_enough:
        candidates.append(key)
print(f"Candidates: {', '.join(candidates)} (polycarbonate would also qualify but is not in the database)\n")

results = {}
for key in candidates:
    p = POLYMERS[key]
    print(f"=== {p.name} ({key}) ===")
    K = FLORY_FOX_K[key]
    # STEP 2 - lower bounds on M
    m_tg = K / 2.0  # Tg within 2 K of Tg,inf
    m_ent = Z_MIN * p.entanglement_mass
    m_min = max(m_tg, m_ent)
    print(f"STEP 2  Flory-Fox: Tg within 2 K of Tg,inf needs M_n > K/2 = {m_tg / 1e3:.0f} kg/mol")
    print(
        f"        Toughness: Z = M/M_e >= {Z_MIN:.0f} needs M > {m_ent / 1e3:.0f} kg/mol (M_e = {p.entanglement_mass / 1e3:.1f} kg/mol)"
    )
    # STEP 3 - upper bound from melt viscosity at the die (Tg + 100 K)
    mc = 2.0 * p.entanglement_mass
    eta_c_ref = ETA_REF * (mc / M_REF) ** 3.4  # eta at M_c, T = Tg + DT_REF
    shift = 10 ** (wlf_log_shift(p.Tg + DT_PROC, p.Tg) - wlf_log_shift(p.Tg + DT_REF, p.Tg))
    eta_c = eta_c_ref * shift
    m_max = mc * (ETA_MAX / eta_c) ** (1.0 / 3.4)
    print(
        f"STEP 3  Die at {p.Tg + DT_PROC - 273.15:.0f} degC: eta_0(M) = eta_c (M/M_c)^3.4 with M_c = {mc / 1e3:.0f} kg/mol, "
        f"eta_c = {eta_c:.1f} Pa s"
    )
    print(f"        eta_0 <= {ETA_MAX:.0e} Pa s  ->  M < {m_max / 1e3:.0f} kg/mol")
    if m_min >= m_max:
        print("        NO WINDOW - raise the die temperature or accept a lower toughness\n")
        continue
    m_design = math.sqrt(m_min * m_max)  # geometric middle of the window
    eta_design = viscosity_molar_mass_scaling(m_design, mc, eta_c)
    print(
        f"        Window {m_min / 1e3:.0f}-{m_max / 1e3:.0f} kg/mol -> choose M = {m_design / 1e3:.0f} kg/mol "
        f"(eta_0 = {eta_design:.1e} Pa s, Z = {m_design / p.entanglement_mass:.0f})"
    )
    # STEP 4 - properties at the design M
    tg = flory_fox_tg(m_design, p.Tg, K)
    gn = plateau_modulus(p.density, p.entanglement_mass, p.Tg + DT_PROC)
    r0 = p.end_to_end_distance(m_design)
    print(
        f"STEP 4  Tg = {tg - 273.15:.1f} degC ({tg - T_USE:.0f} K above the service temperature); E_glass ~ {E_GLASS[key]} GPa"
    )
    print(f"        Melt: plateau modulus G_N = {gn / 1e6:.2f} MPa (die swell, melt strength); R_0 = {r0:.0f} nm")
    # STEP 5 - solvent casting alternative
    solvent = "toluene" if key == "PS" else "THF"
    mh = MARK_HOUWINK[(key, solvent)]
    eta_int = mh.intrinsic_viscosity(m_design)  # mL/g
    c_star = 1.0 / eta_int * 1e3  # g/L, c* ~ 1/[eta]
    chi_note = ""
    if (key, solvent) in CHI_PARAMETERS:
        chi = CHI_PARAMETERS[(key, solvent)].chi(298.15)
        chi_note = f", chi = {chi:.2f} < 0.5 (good solvent)"
    c_cast = 100.0  # g/L (~10 wt%)
    wet = 200.0  # um wet film
    print(f"STEP 5  Casting from {solvent}{chi_note}: [eta] = {eta_int:.0f} mL/g, c* ~ 1/[eta] = {c_star:.1f} g/L")
    print(
        f"        A 10 wt% solution is c/c* = {c_cast / c_star:.0f} (semidilute, entangled); a {wet:.0f} um wet film dries to "
        f"{wet * c_cast / (1e3 * p.density):.0f} um"
    )
    results[key] = (m_design, tg, eta_design, E_GLASS[key])
    print()

print("STEP 6 - Summary")
print(f"{'polymer':>7} {'M [kg/mol]':>11} {'Tg [degC]':>10} {'eta_die [Pa s]':>15} {'E [GPa]':>8}")
for key, (m, tg, eta, e) in results.items():
    print(f"{key:>7} {m / 1e3:>11.0f} {tg - 273.15:>10.1f} {eta:>15.1e} {e:>8.1f}")
print("Both work; PMMA gives the larger margin above 70 degC and better UV/weather resistance, PS is cheaper.")
print("\nReflection questions")
print("  1. How does the window change if the film must survive 85 degC (sterilisation)?")
print("  2. A broad distribution (D = 3) has the same M_w: which bound (Flory-Fox on M_n, entanglement, viscosity")
print("     on M_w) moves, and in which direction?")
print("  3. Why is solvent casting of a 10 wt% solution at the design M still practical, although c >> c*?")
print("  4. Estimate how much a 5 wt% residual-toluene content would lower Tg (Fox, Tg,toluene ~ 117 K).")
