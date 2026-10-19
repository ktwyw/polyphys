"""Elementary Polymer Physics - Week 2 - Example 9: pervaded volume, self-concentration and overlap.

The pervaded volume of a coil, V ~ R^3, is the volume its conformation spans. The chain itself
occupies only N v_K of it, so the self-concentration (volume fraction of its own monomers inside
the coil) is phi* ~ N b^3 / R^3 ~ N^(-1/2) for an ideal chain. At the overlap concentration
c* = M / (N_A R^3) the coils fill space: above c* chains must interpenetrate - the dilute-to-
semidilute crossover discussed in Week 6. In a melt each coil shares its volume with ~N^(1/2) others.
Reading: R&C Sections 1.6 and 2.2 (pervaded volume); Hiemenz & Lodge Section 6.4.
"""

from polyphys.constants import N_A
from polyphys.ideal_chain import ideal_chain
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
print(
    f"Polystyrene (theta conditions, ideal coil): b = {ps.kuhn_length} nm, M_K = {ps.kuhn_mass:.0f} g/mol, "
    f"v_K = {ps.kuhn_volume:.2f} nm^3\n"
)
print(
    f"{'M [g/mol]':>10} {'N_K':>7} {'R_0 [nm]':>9} {'V = R_0^3 [nm^3]':>17} {'phi* (own)':>11} "
    f"{'c* [g/L]':>9} {'chains sharing V in melt':>25}"
)
for m in (1.0e4, 1.0e5, 1.0e6, 1.0e7):
    ch = ideal_chain(ps, m)
    v = ch.pervaded_volume  # nm^3
    phi_self = ch.N * ps.kuhn_volume / v  # volume fraction of own monomers
    c_star = m / N_A / (v * 1e-21) * 1000.0  # g/cm^3 (1 nm^3 = 1e-21 cm^3) -> g/L
    overlap = 1.0 / phi_self  # in the melt the coil volume is shared by 1/phi* chains
    print(f"{m:>10.0e} {ch.N:>7.0f} {ch.end_to_end:>9.1f} {v:>17.3g} {phi_self:>11.4f} {c_star:>9.3g} {overlap:>25.0f}")

print("\nphi* falls as N^(-1/2): a 10^7 g/mol coil is 99.8 % solvent. Its overlap concentration is only")
print("~2 g/L (0.2 wt%), so 'dilute' solutions of high polymers are very dilute indeed.")
print("(Using R_g or the swollen good-solvent size instead of R_0 changes c* by a constant factor -")
print("definitions vary, e.g. c* = 3M / (4 pi N_A R_g^3) - but never the N^(-1/2) scaling.)")
print("In the melt, each coil's pervaded volume is shared with hundreds of other chains: the origin of")
print("entanglements and of the screening of excluded volume (Flory theorem, Week 3).")
