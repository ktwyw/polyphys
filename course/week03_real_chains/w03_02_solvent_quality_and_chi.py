"""Elementary Polymer Physics - Week 3 - Example 2: solvent quality and the Flory chi parameter.

On a lattice the excluded volume of a Kuhn monomer is v = (1 - 2 chi) b^3: chi = 0 is an athermal
solvent (v = b^3), chi < 1/2 a good solvent, chi = 1/2 the theta solvent (v = 0) and chi > 1/2 a poor
solvent. We take chi(T) = A + B/T from the polyphys database and classify the size of a 10^6 g/mol
chain in each case: swollen coil, ideal coil or globule, with its thermal blob size xi_T = b^4 / |v|.
Reading: R&C Sections 3.1-3.3 and 4.1; Hiemenz & Lodge Section 7.3.
"""

from polyphys.polymers import CHI_PARAMETERS, POLYMERS
from polyphys.real_chain import polymer_chain_size, solvent_quality

M = 1.0e6
cases = [
    ("PS", "cyclohexane", 288.15, "15 degC"),
    ("PS", "cyclohexane", 307.65, "34.5 degC (theta)"),
    ("PS", "cyclohexane", 318.15, "45 degC"),
    ("PS", "cyclohexane", 343.15, "70 degC"),
    ("PS", "toluene", 298.15, "25 degC"),
    ("PEO", "water", 298.15, "25 degC"),
]

print(f"Chains of M = {M:,.0f} g/mol; v = (1 - 2 chi) b^3 per Kuhn monomer\n")
print(
    f"{'system':<26} {'chi':>6} {'quality':>8} {'v/b^3':>7} {'regime':>20} {'R [nm]':>7} {'R_0 [nm]':>8} "
    f"{'R/R_0':>6} {'xi_T [nm]':>9} {'g_T':>8}"
)
for poly, solvent, t, label in cases:
    p = POLYMERS[poly]
    chi = CHI_PARAMETERS[(poly, solvent)].chi(t)
    cs = polymer_chain_size(p, M, chi)
    r0 = p.end_to_end_distance(M)
    print(
        f"{poly + '/' + solvent + ', ' + label:<26.26} {chi:>6.3f} {solvent_quality(chi):>8} {cs.excluded_volume / p.kuhn_length**3:>7.3f} "
        f"{cs.regime:>20} {cs.size:>7.1f} {r0:>8.1f} {cs.size / r0:>6.2f} {cs.thermal_blob_size:>9.3g} {cs.thermal_blob_monomers:>8.3g}"
    )

print("\nchi > 1/2: the chain collapses into a globule; chi = 1/2: it is ideal (R = R_0); chi < 1/2: it swells.")
print("The thermal blob sets where swelling begins: inside xi_T the chain is ideal, beyond it the blobs")
print("form a self-avoiding walk. At 45 degC xi_T (91 nm) exceeds the coil itself, so this chain is still")
print("ideal; at 70 degC it holds ~5 blobs and swells by ~20 %. In toluene each blob holds ~70 Kuhn")
print("monomers and the coil is clearly swollen (real toluene is even better than this lattice estimate).")
print("(The lattice v = (1 - 2 chi) b^3 is only an estimate; measured chi values carry ~0.02 uncertainty.)")
