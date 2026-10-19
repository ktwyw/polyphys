"""Elementary Polymer Physics - Week 2 - Example 4: Kuhn monomers and contour lengths of common polymers.

Any ideal chain can be replaced by an equivalent freely jointed chain of N Kuhn monomers of
length b with the same <R^2> and the same maximum extension R_max:
    N b^2 = C_inf n l^2   and   N b = R_max = n l cos(theta/2)   ->   b = C_inf l / cos(theta/2).
The Kuhn length measures stiffness (1-2 nm for flexible synthetic polymers), and the Kuhn mass
M_K tells how many Kuhn monomers a chain of molar mass M has, N = M / M_K.
Reading: R&C Section 2.4 and Table 2.1.
"""

from polyphys.polymers import POLYMERS, kuhn_length_from_characteristic_ratio

M = 1.0e5  # g/mol
print(f"Database (R&C Table 2.1 values) and derived sizes for M = {M:,.0f} g/mol chains\n")
print(
    f"{'polymer':<5} {'C_inf':>6} {'b [nm]':>7} {'b from C_inf':>12} {'M_K [g/mol]':>12} {'mon./Kuhn':>9} "
    f"{'N_K':>6} {'R_max [nm]':>11} {'R_0 [nm]':>9} {'R_max/R_0':>10}"
)
for key, p in POLYMERS.items():
    n_k = p.kuhn_segments(M)
    b_calc = kuhn_length_from_characteristic_ratio(p.characteristic_ratio, p.bond_length)
    print(
        f"{key:<5} {p.characteristic_ratio:>6.1f} {p.kuhn_length:>7.2f} {b_calc:>12.2f} {p.kuhn_mass:>12.0f} "
        f"{p.kuhn_mass / p.monomer_mass:>9.1f} {n_k:>6.0f} {p.contour_length(M):>11.0f} "
        f"{p.end_to_end_distance(M):>9.1f} {p.contour_length(M) / p.end_to_end_distance(M):>10.1f}"
    )

print("\nb = C_inf l / cos(34 deg) reproduces the tabulated b within ~5 %. It is exact only for backbones of")
print("identical tetrahedral C-C bonds; for PDMS (Si-O), PEO (C-O) and the 1,4-dienes (C=C) it is an estimate.")
print("A Kuhn monomer contains several chemical monomers (2-7 here), so even 'flexible' chains are")
print("locally stiff. Bulky side groups (PS, PMMA) give the largest C_inf and b.")
print("R_max / R_0 = sqrt(N_K) ~ 10-30: a fully stretched chain is ten times longer than the relaxed coil,")
print("which is why rubbers can be stretched by several hundred percent.")
