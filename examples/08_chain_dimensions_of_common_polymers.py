"""Example 8 - Unperturbed chain dimensions of common polymers at several molar masses.

In a melt or theta solvent a flexible chain is ideal: <R^2> = N_K b^2 and R_g = R_0 / sqrt(6).
The fully stretched length R_max = N_K b is much larger, so the coil occupies only a tiny
fraction N_K^(-1/2) of its own pervaded volume - the rest is filled by other chains (melt) or
solvent. This script tabulates R_0, R_g and R_max for the database polymers.

Reading: R&C Sections 2.3-2.4 and Table 2.1.
"""

from polyphys.ideal_chain import ideal_chain
from polyphys.polymers import POLYMERS

MASSES = (1.0e4, 1.0e5, 1.0e6)  # g/mol

for M in MASSES:
    print(f"M = {M:,.0f} g/mol")
    print(
        f"{'polymer':>8} {'N_mon':>7} {'N_K':>7} {'R_0 [nm]':>9} {'R_g [nm]':>9} {'R_max [nm]':>11} {'R_max/R_0':>10} {'phi_self':>9}"
    )
    for key, p in POLYMERS.items():
        ch = ideal_chain(p, M)
        print(
            f"{key:>8} {p.degree_of_polymerization(M):>7.0f} {ch.N:>7.1f} {ch.end_to_end:>9.1f} "
            f"{ch.radius_of_gyration:>9.1f} {ch.contour_length:>11.0f} {ch.contour_length / ch.end_to_end:>10.1f} "
            f"{ch.internal_volume_fraction:>9.3f}"
        )
    print()

ps = POLYMERS["PS"]
print("Scaling check for PS: R_0 grows as M^1/2, R_max as M")
for M in MASSES:
    print(f"  M = {M:>9,.0f}: R_0 = {ps.end_to_end_distance(M):6.1f} nm, R_max = {ps.contour_length(M):7.0f} nm")
print(f"  R_0(1e6)/R_0(1e4) = {ps.end_to_end_distance(1e6) / ps.end_to_end_distance(1e4):.1f} (= sqrt(100))")

print("\nInterpretation:")
print("  - A 100 kg/mol PS coil is ~27 nm across but would stretch to 250 nm: a loose random coil.")
print("  - phi_self ~ N_K^(-1/2) ~ 0.1 at 100 kg/mol: in a melt, ~10 other chains share the coil's volume.")
print("  - PE has the smallest M_K, so for the same M it has the most Kuhn segments and the largest R_max/R_0.")
