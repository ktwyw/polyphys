"""Elementary Polymer Physics - Week 12 - Example 1: entanglement molar mass and the rubbery plateau modulus.

Long chains in a melt cannot cross each other. On time scales shorter than their reptation time the
entanglements act like temporary cross-links and the melt is a rubber with modulus (rubber elasticity, Week 8)
    G_N^0 = (4/5) rho R T / M_e   (about one kT per entanglement strand of molar mass M_e).
Measuring the plateau modulus therefore gives M_e. The factor 4/5 comes from Doi-Edwards theory and is the convention
of Fetters et al., R&C and polyphys; Ferry's older convention omits it. The two differ by 25 % in M_e, so always
quote which one you use.
Reading: R&C Sections 7.2 and 9.1 (Eq. 7.47, Table 7.1); Fetters et al., Macromolecules 27, 4639 (1994).
"""

from polyphys.dynamics import entanglement_mass_from_plateau, plateau_modulus
from polyphys.polymers import POLYMERS

print("Plateau modulus from the database entanglement molar masses, G_N = (4/5) rho R T / M_e:")
print(
    f"{'polymer':>7} {'T [K]':>7} {'rho [g/cm3]':>12} {'M_e [g/mol]':>12} {'N_e':>6} {'G_N [MPa]':>10} {'Ferry form':>10}"
)
for abbr, p in POLYMERS.items():
    T = p.density_temperature
    g = plateau_modulus(p.density, p.entanglement_mass, T)
    print(
        f"{abbr:>7} {T:>7.1f} {p.density:>12.3f} {p.entanglement_mass:>12,.0f} {p.entanglement_segments:>6.1f}"
        f" {g / 1e6:>10.3f} {g / 0.8 / 1e6:>10.3f}"
    )
print("Polymers with bulky side groups (PS, PMMA) have large M_e and soft plateaus; PE and PEO, thin flexible")
print("chains, entangle every ~1-2 kg/mol and have plateau moduli of ~2 MPa.")

# Inverse problem: M_e from a measured plateau (PS, G_N^0 = 0.20 MPa at 140 degC)
ps = POLYMERS["PS"]
T, g_meas = 413.15, 0.20e6
me_fetters = entanglement_mass_from_plateau(ps.density, g_meas, T)  # (4/5) convention
me_ferry = entanglement_mass_from_plateau(ps.density, g_meas, T, factor=1.0)
print(f"\nMeasured PS plateau modulus {g_meas / 1e6:.2f} MPa at {T - 273.15:.0f} degC (from the minimum of tan delta):")
print(f"  M_e = rho R T / G_N           = {me_ferry:,.0f} g/mol   (Ferry)")
print(
    f"  M_e = (4/5) rho R T / G_N     = {me_fetters:,.0f} g/mol   (Doi-Edwards / Fetters; database value {ps.entanglement_mass:,.0f})"
)
print(f"  entanglements in a 300 kg/mol chain: Z = M / M_e = {300e3 / ps.entanglement_mass:.0f}")

print("\nTemperature dependence: G_N^0 ~ rho T (entropic), so it changes only by ~10 % over 100 K:")
print(f"{'T [degC]':>9} {'G_N(PS) [MPa]':>14}")
for tc in [120, 160, 200, 240]:
    tk = tc + 273.15
    rho = ps.density * (1 - 6e-4 * (tk - 413.15))  # thermal expansion ~ 6e-4 per K (melt)
    print(f"{tc:>9} {plateau_modulus(rho, ps.entanglement_mass, tk) / 1e6:>14.3f}")
print("\nInterpretation: an entangled melt is a temporary rubber with one 'cross-link' every M_e. The plateau")
print("height is a material constant (independent of M); only its length in time depends on M (Example 3).")
