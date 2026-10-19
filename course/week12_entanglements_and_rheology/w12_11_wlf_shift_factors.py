"""Elementary Polymer Physics - Week 12 - Example 11: time-temperature superposition and WLF shift factors.

All relaxation times of a polymer melt are proportional to the monomer friction zeta(T), so changing the
temperature shifts the whole viscoelastic response along the time axis by a factor a_T (and slightly in modulus,
b_T = rho_ref T_ref / rho T). Above T_g the shift factor follows the Williams-Landel-Ferry equation
    log10 a_T = -C_1 (T - T_ref) / (C_2 + T - T_ref),
with 'universal' C_1 = 17.44, C_2 = 51.6 K at T_ref = T_g (PS-specific: C_1 = 13.7, C_2 = 50 K, Ferry Table 11-II).
Reading: R&C Section 8.6 (Eq. 8.161-8.163); Ferry "Viscoelastic Properties of Polymers" Ch. 11; Williams, Landel & Ferry, JACS 77, 3701 (1955).
"""

import math

from polyphys.dynamics import EntangledMelt
from polyphys.glass_transition import fragility, wlf_log_shift, wlf_reference_shift
from polyphys.polymers import POLYMERS
from polyphys.viscoelasticity import arrhenius_shift, vertical_shift

ps = POLYMERS["PS"]
Tg, T_ref = ps.Tg, 413.15  # 100 degC and 140 degC
c1_u, c2_u = wlf_reference_shift(17.44, 51.6, Tg, T_ref)  # universal constants moved to T_ref = 140 degC
c1_ps, c2_ps = wlf_reference_shift(13.7, 50.0, Tg, T_ref)  # PS-specific constants (Ferry)
print(
    f"WLF constants at T_ref = {T_ref - 273.15:.0f} degC: universal C_1 = {c1_u:.2f}, C_2 = {c2_u:.1f} K;"
    f" PS (Ferry) C_1 = {c1_ps:.2f}, C_2 = {c2_ps:.1f} K\n"
)

zeta_ref, M = 1e-6, 2e5  # Kuhn friction at 140 degC (Week 11) and a 200 kg/mol melt
print(
    f"{'T [degC]':>9} {'log a_T univ.':>14} {'log a_T PS':>11} {'b_T':>6} {'zeta [kg/s]':>12} {'tau_rep [s]':>12} {'eta_0 [Pa s]':>13}"
)
for tc in [110, 120, 140, 160, 180, 200, 220]:
    T = tc + 273.15
    la_u = wlf_log_shift(T, T_ref, c1_u, c2_u) + 0.0  # + 0.0 turns -0.0 into 0.0
    la_ps = wlf_log_shift(T, T_ref, c1_ps, c2_ps) + 0.0
    rho = ps.density * (1 - 6e-4 * (T - T_ref))  # melt thermal expansion
    b_t = vertical_shift(T, T_ref, rho, ps.density)
    zeta = zeta_ref * 10**la_ps  # all friction-controlled times scale with a_T
    melt = EntangledMelt(ps, M, T, zeta)
    print(
        f"{tc:>9} {la_u:>14.2f} {la_ps:>11.2f} {b_t:>6.3f} {zeta:>12.2e} {melt.tau_rep:>12.3g} {melt.viscosity:>13.3g}"
    )
print(
    "(zeta, tau_rep and eta_0 use the PS-specific constants; b_T = rho_ref T_ref / (rho T) shifts moduli vertically.)"
)

print("\nApparent activation energy E_a = 2.303 R d(log a_T)/d(1/T) - WLF is far from Arrhenius:")
print(f"{'T [degC]':>9} {'E_a [kJ/mol]':>13}")
for tc in [110, 140, 180, 220]:
    T = tc + 273.15
    e_a = math.log(10) * 8.314 * c1_ps * c2_ps * T**2 / (c2_ps + T - T_ref) ** 2 / 1e3
    print(f"{tc:>9} {e_a:>13.0f}")
a_arr = arrhenius_shift(453.15, T_ref, 150e3)
print(
    f"An Arrhenius law with a constant 150 kJ/mol would give log a_T(180 degC) = {math.log10(a_arr):.2f}"
    f" instead of {wlf_log_shift(453.15, T_ref, c1_ps, c2_ps):.2f}."
)
print(f"Fragility of PS from WLF: m = C_1 T_g / C_2 = {fragility(Tg, 13.7, 50.0):.0f} (a 'fragile' glass former).")
print(
    "\nInterpretation: 20 K of heating at T_g + 40 K speeds up every relaxation (and lowers eta_0) 25-60x, depending on"
)
print("the WLF constants (near T_g it is 100-1000x per 10 K). Measure C_1, C_2 for your material;")
print("time-temperature superposition then stretches a 3-decade frequency sweep into a ~8-decade master curve")
print("(Lab Assignment #3), and explains why processing temperatures must be controlled to a few kelvin.")
