"""Example 9 - Local chain models: freely jointed, freely rotating and hindered rotation.

The characteristic ratio C_inf = <R^2>/(n l^2) measures how much local correlations between
bonds stiffen the chain. A freely jointed chain has C_inf = 1; fixing the bond angle (freely
rotating chain, theta = 68 degrees for carbon) gives C_inf = (1 + cos theta)/(1 - cos theta) ~ 2.2;
restricting torsions to trans and gauche states with a trans preference raises it further,
C_inf = 2.2 (1 + <cos phi>)/(1 - <cos phi>). Because the trans fraction depends on T, C_inf of
real chains falls slowly with temperature.

Reading: R&C Sections 2.2-2.3; Flory, Statistical Mechanics of Chain Molecules (1969).
"""

from polyphys.constants import C_C_BOND, N_A
from polyphys.ideal_chain import (
    characteristic_ratio_finite,
    freely_rotating_characteristic_ratio,
    hindered_rotation_characteristic_ratio,
    kuhn_length,
    mean_cos_torsion,
    trans_fraction,
)
from polyphys.polymers import POLYMERS

n_bonds = 2000  # backbone bonds
ell = C_C_BOND  # nm
print(f"Chain of n = {n_bonds} C-C bonds (l = {ell} nm), R_max (all trans) = {n_bonds * ell * 0.83:.0f} nm\n")

c_fj = 1.0
c_fr = freely_rotating_characteristic_ratio()
print(f"{'model':<34} {'C_inf':>6} {'R_0 [nm]':>9} {'b [nm]':>7}")
print(f"{'freely jointed':<34} {c_fj:>6.2f} {(c_fj * n_bonds) ** 0.5 * ell:>9.2f} {kuhn_length(c_fj):>7.2f}")
print(
    f"{'freely rotating (theta = 68 deg)':<34} {c_fr:>6.2f} {(c_fr * n_bonds) ** 0.5 * ell:>9.2f} {kuhn_length(c_fr):>7.2f}"
)

# Hindered rotation: three-state RIS with E_gauche - E_trans = dE
for de_kj in (0.0, 2.1, 4.0):  # kJ/mol; polyethylene ~ 2.1 kJ/mol (0.5 kcal/mol)
    de = de_kj * 1e3 / N_A  # J per bond
    p_t = trans_fraction(de, 300.0)
    c_hr = hindered_rotation_characteristic_ratio(mean_cos_torsion(p_t))
    label = f"hindered, dE = {de_kj:.1f} kJ/mol, p_t = {p_t:.2f}"
    print(f"{label:<34} {c_hr:>6.2f} {(c_hr * n_bonds) ** 0.5 * ell:>9.2f} {kuhn_length(c_hr):>7.2f}")
print(f"{'polyethylene, measured (Table 2.1)':<34} {POLYMERS['PE'].characteristic_ratio:>6.2f}")
print("The three-state model with dE ~ 2 kJ/mol underestimates C_inf of PE: the pentane effect")
print("(forbidden g+g- pairs) adds further stiffness that only the full RIS matrix captures.\n")

print("Temperature dependence of the hindered-rotation C_inf (dE = 2.1 kJ/mol):")
print(f"{'T [K]':>6} {'p_trans':>8} {'C_inf':>6} {'d ln C / d T [1/K]':>19}")
de = 2.1e3 / N_A
prev = None
for T in (250, 300, 350, 400, 450):
    c = hindered_rotation_characteristic_ratio(mean_cos_torsion(trans_fraction(de, T)))
    dlog = "" if prev is None else f"{(c - prev[1]) / (0.5 * (c + prev[1])) / (T - prev[0]):>19.2e}"
    print(f"{T:>6} {trans_fraction(de, T):>8.3f} {c:>6.2f} {dlog:>19}")
    prev = (T, c)
print("(experiment for PE: d ln<R^2>/dT ~ -1.1e-3 1/K, the sign and order agree)\n")

print("Approach of C_n to C_inf for the freely rotating chain:")
for n in (1, 2, 5, 10, 50, 100, 1000):
    print(f"  n = {n:>5}: C_n = {characteristic_ratio_finite(n):.3f}  (C_inf = {c_fr:.3f})")
print("A few tens of bonds suffice for a chain to 'forget' its direction: this is the Kuhn length.")
