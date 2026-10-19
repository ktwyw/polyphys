"""Elementary Polymer Physics - Week 1 - Example 2: number, weight and z averages of a mixture.

Synthetic polymers are mixtures of chains of different lengths. Different experiments
weight the chains differently, so we need several averages:
    M_n = sum n_i M_i          (counts molecules - osmometry, end groups)
    M_w = sum w_i M_i          (counts mass - light scattering)
    M_z = sum n_i M_i^3 / sum n_i M_i^2   (sedimentation)
and the dispersity D = M_w / M_n >= 1 measures the width of the distribution.
Reading: R&C Chapter 1 (molar mass distributions); Hiemenz & Lodge Section 1.7.
"""

from polyphys.molar_mass import Distribution

# A mixture of five monodisperse polystyrene standards (illustrative), given as moles of chains
masses = [1.0e4, 3.0e4, 1.0e5, 3.0e5, 1.0e6]  # g/mol
moles = [5.0, 3.0, 1.5, 0.4, 0.1]  # relative numbers of chains
d = Distribution(masses, moles)

print(f"{'M_i [g/mol]':>12} {'n_i':>7} {'w_i':>7}   comment")
for m, n, w in zip(d.molar_masses, d.number_fractions, d.weight_fractions):
    note = "most molecules" if n == max(d.number_fractions) else ("most mass" if w == max(d.weight_fractions) else "")
    print(f"{m:>12.0e} {n:>7.3f} {w:>7.3f}   {note}")

print(f"\nM_n = {d.Mn:>10,.0f} g/mol   (number average)")
print(f"M_w = {d.Mw:>10,.0f} g/mol   (weight average)")
print(f"M_z = {d.Mz:>10,.0f} g/mol   (z average)")
print(f"M_v = {d.Mv(0.7):>10,.0f} g/mol   (viscosity average, Mark-Houwink a = 0.7, between M_n and M_w)")
print(f"D   = {d.dispersity:>10.2f}         (M_w / M_n)")
print("\nAlways M_n <= M_v <= M_w <= M_z; the heavier chains dominate the higher averages.")
print("A few 1e6 g/mol chains (2 % of molecules) carry 30 % of the mass and pull M_w far above M_n.")

# the same mixture built from weight fractions instead of moles gives the same averages
d2 = Distribution(masses, weight_fractions=d.weight_fractions)
print(f"\nRebuilt from weight fractions: M_n = {d2.Mn:,.0f} g/mol (same), because 1/M_n = sum w_i / M_i.")

# removing the lightest component (e.g. by precipitation fractionation)
d3 = Distribution(masses[1:], moles[1:])
print(f"Without the 1e4 g/mol fraction: M_n = {d3.Mn:,.0f}, M_w = {d3.Mw:,.0f} g/mol, D = {d3.dispersity:.2f}")
print("Removing short chains raises M_n much more than M_w - M_n is sensitive to the low end.")
