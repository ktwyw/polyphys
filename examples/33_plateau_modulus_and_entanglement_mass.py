"""Example 33 - Plateau modulus, entanglement molar mass and tube diameter across polymers.

Entanglements make a polymer melt behave like a temporary rubber with one 'crosslink' per
entanglement strand of mass M_e: its plateau modulus is G_N = (4/5) rho R T / M_e, of order 0.2-3 MPa
and independent of the chain length. The strand is an ideal coil of N_e = M_e / M_K Kuhn monomers,
so the tube diameter is a = b sqrt(N_e). Fetters et al. found that a is roughly 20 packing lengths
p = v_K / b^2 for all flexible polymers: thick, bulky chains (large p) entangle less.

Reading: R&C Sections 7.3 and 9.1; Fetters, Lohse, Richter, Witten & Zirkel, Macromolecules 27,
4639 (1994).
"""

from polyphys.dynamics import entanglement_mass_from_plateau, plateau_modulus
from polyphys.polymers import POLYMERS

print(
    f"{'polymer':<6} {'T [K]':>6} {'rho':>6} {'M_e':>7} {'N_e':>6} {'b [nm]':>7} {'a [nm]':>7} {'p [nm]':>7} "
    f"{'a/p':>5} {'G_N [MPa]':>10} {'Z (1e5)':>8} {'M_c~2M_e':>9}"
)
ratios = []
rows = sorted((p for p in POLYMERS.values() if p.entanglement_mass), key=lambda p: p.entanglement_mass)
for p in rows:
    T = p.density_temperature
    gn = plateau_modulus(p.density, p.entanglement_mass, T)
    ratio = p.tube_diameter / p.packing_length
    ratios.append(ratio)
    print(
        f"{p.abbreviation:<6} {T:>6.0f} {p.density:>6.3f} {p.entanglement_mass:>7,.0f} {p.entanglement_segments:>6.1f} "
        f"{p.kuhn_length:>7.2f} {p.tube_diameter:>7.2f} {p.packing_length:>7.3f} {ratio:>5.1f} {gn / 1e6:>10.2f} "
        f"{1e5 / p.entanglement_mass:>8.1f} {2 * p.entanglement_mass:>9,.0f}"
    )
mean = sum(ratios) / len(ratios)
spread = (sum((r - mean) ** 2 for r in ratios) / (len(ratios) - 1)) ** 0.5
print(f"\na/p = {mean:.1f} +- {spread:.1f} across {len(ratios)} polymers, while M_e itself varies 12-fold:")
print("the packing length (a measure of chain thickness) predicts where entanglements start.\n")

# From a measured plateau modulus back to M_e - and the factor 4/5
print("Inverting measured plateau moduli (Fetters et al. 1994, 413 K):")
print(f"{'polymer':<6} {'G_N [MPa]':>10} {'M_e = rho R T / G_N':>20} {'M_e = (4/5) rho R T / G_N':>26} {'database':>9}")
for abbr, gn in (("PE", 2.6e6), ("PS", 0.20e6)):
    p = POLYMERS[abbr]
    me = entanglement_mass_from_plateau(p.density, gn, 413.15, factor=1.0)  # Ferry
    print(f"{abbr:<6} {gn / 1e6:>10.2f} {me:>20,.0f} {0.8 * me:>26,.0f} {p.entanglement_mass:>9,.0f}")
print("Two conventions are in use: Ferry's G_N = rho R T / M_e and the 'Gaussian-strand' G_N = (4/5) rho R T / M_e")
print("(Fetters, Graessley). They differ by 25 % in M_e, so check which one a table uses before mixing values.")
print("polyphys and its database use the 4/5 convention throughout (as do Fetters et al. and R&C).\n")

print("Temperature dependence at fixed M_e (entropic: G_N ~ rho T):")
p = POLYMERS["PS"]
for T in (413.15, 453.15, 493.15):
    rho = p.density * (1 - 6e-4 * (T - p.density_temperature))  # approximate melt expansion
    print(
        f"  PS at {T - 273.15:.0f} degC: rho = {rho:.3f} g/cm^3, G_N = {plateau_modulus(rho, p.entanglement_mass, T) / 1e6:.3f} MPa"
    )

print("\nWhat this means: a 100 kg/mol chain carries 7 entanglements if it is PS but 90 if it is PE, which is")
print("why PE melts are far more elastic and why PS needs M > ~30 kg/mol (M_c) before it shows a rubbery")
print("plateau. Tube diameters are all 4-8 nm (3-8 Kuhn lengths), while a 100 kg/mol chain is 140-900 Kuhn")
print("lengths long: the tube is a narrow but very long corridor.")
