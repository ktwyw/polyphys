"""Elementary Polymer Physics - Week 2 - Example 12: C_inf, b and M_K from measured R_g (inverse problem).

In a theta solvent (or by SANS in the melt) chains are ideal, so R_g^2 = <R^2> / 6 is proportional
to M. A plot of R_g^2 versus M gives the slope R_g^2 / M, and from it
    C_inf = 6 (R_g^2/M) M_mon / (n_b l^2),    b = C_inf l / cos(theta/2),    M_K = M b^2 / <R^2>.
We analyse illustrative theta-solvent light-scattering data for polystyrene in cyclohexane at 34.5 degC.
Reading: R&C Sections 2.4 and 2.7 (Table 2.1); Hiemenz & Lodge Sections 6.5 and 8.8.
"""

import math

from polyphys._solvers import linear_fit
from polyphys.constants import C_C_BOND
from polyphys.polymers import POLYMERS, kuhn_length_from_characteristic_ratio

# Illustrative data: PS in cyclohexane at the theta temperature; R_g [nm] from static light scattering
data = [(5.0e4, 6.1), (1.1e5, 8.8), (2.0e5, 12.1), (4.2e5, 17.2), (8.6e5, 25.1), (1.8e6, 35.6), (3.8e6, 52.8)]
ms = [m for m, _ in data]
rg2 = [rg**2 for _, rg in data]

# (1) log-log fit: is the chain ideal (exponent 1/2)?
slope_log, icpt_log, r2_log = linear_fit([math.log(m) for m in ms], [math.log(r) for _, r in data])
print(f"{'M [g/mol]':>10} {'R_g [nm]':>9} {'R_g^2/M [nm^2 mol/g]':>21}")
for m, rg in data:
    print(f"{m:>10.2e} {rg:>9.1f} {rg**2 / m:>21.3e}")
print(
    f"\nlog-log fit: R_g = {math.exp(icpt_log):.4f} M^{slope_log:.3f} nm (r^2 = {r2_log:.4f}) -> ideal (theta) chains"
)

# (2) slope of R_g^2 vs M through the origin (least squares)
k = sum(m * r for m, r in zip(ms, rg2)) / sum(m * m for m in ms)  # nm^2 mol/g
ps = POLYMERS["PS"]
c_inf = 6.0 * k * ps.monomer_mass / (ps.bonds_per_monomer * C_C_BOND**2)
b = kuhn_length_from_characteristic_ratio(c_inf, C_C_BOND)
m_k = b**2 / (6.0 * k)  # from N_K b^2 = 6 R_g^2 with N_K = M / M_K
print(f"\nR_g^2 / M = {k:.3e} nm^2 mol/g  ->  <R^2>/M = {6 * k:.3e} nm^2 mol/g")
print(f"{'quantity':<26} {'from data':>10} {'R&C Table 2.1':>14}")
print(f"{'C_inf':<26} {c_inf:>10.2f} {ps.characteristic_ratio:>14.2f}")
print(f"{'Kuhn length b [nm]':<26} {b:>10.2f} {ps.kuhn_length:>14.2f}")
print(f"{'Kuhn mass M_K [g/mol]':<26} {m_k:>10.0f} {ps.kuhn_mass:>14.0f}")
print(f"{'monomers per Kuhn length':<26} {m_k / ps.monomer_mass:>10.1f} {ps.kuhn_mass / ps.monomer_mass:>14.1f}")

print("\nThe whole local chemistry of PS is condensed into one number, C_inf ~ 9.5, measured from a")
print("straight line. Pitfalls: only theta-solvent (or melt) data give unperturbed sizes - in a good solvent")
print("R_g^2/M grows with M (Week 3); and light scattering gives the z-average R_g, so polydisperse")
print("samples must be paired with M_z-like averages or corrected.")
