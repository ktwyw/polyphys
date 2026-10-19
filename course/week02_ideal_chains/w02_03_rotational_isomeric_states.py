"""Elementary Polymer Physics - Week 2 - Example 3: hindered rotation and rotational isomeric states.

The torsion angle phi of a C-C bond is not free: the trans state (phi = 0 in the polymer
convention) is lowest, and the two gauche states (phi = +-120 deg) lie about dE = 2.1 kJ/mol
(500 cal/mol) higher for polyethylene. The Boltzmann trans fraction is 1 / (1 + 2 exp(-dE/RT)).
With independent torsions C_inf = [(1 + cos theta)/(1 - cos theta)] [(1 + <cos phi>)/(1 - <cos phi>)].
The chain becomes stiffer on cooling - its size depends on temperature even with no solvent effects.
Reading: R&C Section 2.3.2; Flory, Statistical Mechanics of Chain Molecules, Chapter 3.
"""

from polyphys.constants import N_A
from polyphys.ideal_chain import hindered_rotation_characteristic_ratio, mean_cos_torsion, trans_fraction
from polyphys.units import kT_in

d_e_mol = 2.1e3  # J/mol, E_gauche - E_trans for polyethylene
d_e = d_e_mol / N_A  # J per bond

print(f"PE torsions: E_gauche - E_trans = {d_e_mol / 1e3:.1f} kJ/mol = {d_e_mol / 4184:.2f} kcal/mol\n")
print(f"{'T [K]':>8} {'RT [kJ/mol]':>12} {'f_trans':>8} {'f_gauche':>9} {'<cos phi>':>10} {'C_inf (indep.)':>15}")
for t in (200.0, 300.0, 413.0, 500.0, 1000.0, 1.0e6):
    ft = trans_fraction(d_e, t)
    c = mean_cos_torsion(ft)
    print(
        f"{t:>8.0f} {kT_in('kJ/mol', t):>12.2f} {ft:>8.3f} {1 - ft:>9.3f} {c:>10.3f} {hindered_rotation_characteristic_ratio(c):>15.2f}"
    )

print("\nAt very high T all three states are equally likely, <cos phi> = 0 and C_inf falls back to the")
print("freely rotating value 2.2. At 413 K (140 degC, where C_inf = 7.4 is measured) the independent-")
print("torsion model gives only ~3.4: neighbouring torsions are NOT independent. The g+g- sequence is")
print("forbidden by a steric clash (the 'pentane effect'), which the full RIS model of Flory includes.\n")

# What <cos phi> would reproduce the measured C_inf = 7.4?
target = 7.4
lo, hi = 0.0, 0.99
for _ in range(60):
    mid = 0.5 * (lo + hi)
    lo, hi = (mid, hi) if hindered_rotation_characteristic_ratio(mid) < target else (lo, mid)
print(f"An effective <cos phi> = {lo:.3f} would be needed to reach C_inf = {target} with independent torsions,")
print(f"i.e. an effective trans fraction of {(lo + 0.5) / 1.5:.2f} - the pentane effect suppresses gauche pairs.")
print("Measured d ln<R^2>/dT of PE is about -1e-3 1/K: the coil shrinks slightly as T rises, as predicted.")
