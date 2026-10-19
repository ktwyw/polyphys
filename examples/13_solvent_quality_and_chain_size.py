"""Example 13 - Solvent quality: excluded volume, thermal blobs and the size of a real chain.

The net monomer-monomer interaction is summarised by the excluded volume v = b^3 (1 - 2 chi).
In a good solvent (v > 0) the coil swells to the Flory size R_F = b (v/b^3)^(1/5) N^(3/5),
but only on scales larger than the thermal blob xi_T = b^4/v, which contains g_T = b^6/v^2
monomers; chains shorter than g_T stay ideal. At chi = 1/2 (theta) v = 0 and R = b N^(1/2);
in a poor solvent (v < 0) the chain collapses into a globule R ~ N^(1/3).

Reading: R&C Sections 3.1-3.3 (Flory theory, thermal blobs).
"""

from polyphys.polymers import POLYMERS
from polyphys.real_chain import chain_size, polymer_chain_size, solvent_quality, swelling_ratio

ps = POLYMERS["PS"]
M = 1.0e5  # g/mol
N, b = ps.kuhn_segments(M), ps.kuhn_length
print(f"Polystyrene M = {M:,.0f} g/mol: N = {N:.0f} Kuhn monomers, b = {b} nm, ideal R_0 = {b * N**0.5:.1f} nm\n")

print(
    f"{'chi':>6} {'quality':>8} {'v/b^3':>7} {'xi_T [nm]':>10} {'g_T':>8} {'regime':<20} {'R [nm]':>7} {'R/R_0':>6} {'R_g [nm]':>9}"
)
for chi in (0.0, 0.2, 0.4, 0.45, 0.49, 0.5, 0.51, 0.55, 0.6, 0.8):
    cs = polymer_chain_size(ps, M, chi)
    xi = f"{cs.thermal_blob_size:.1f}" if cs.thermal_blob_size < 1e6 else "inf"
    g = f"{cs.thermal_blob_monomers:.0f}" if cs.thermal_blob_monomers < 1e9 else "inf"
    print(
        f"{chi:>6.2f} {solvent_quality(chi):>8} {cs.excluded_volume / b**3:>7.2f} {xi:>10} {g:>8} {cs.regime:<20} "
        f"{cs.size:>7.1f} {cs.size / (b * N**0.5):>6.2f} {cs.radius_of_gyration:>9.1f}"
    )

print("\nNear the theta point (chi = 0.49, v = 0.02 b^3) the thermal blob holds 2500 monomers,")
print("more than the whole chain: a 100 kg/mol PS chain in cyclohexane a few degrees above theta is still ideal.")
print("In toluene (chi ~ 0.44, v = 0.12 b^3) g_T ~ 70 and the chain is a swollen coil of thermal blobs.\n")

print("Chain-length dependence in a marginal solvent (chi = 0.45, v = 0.1 b^3):")
print(f"{'N':>7} {'regime':<20} {'R [nm]':>7} {'R/R_0':>6} {'Flory swelling (v/b^3)^(1/5) N^(1/10)':>38}")
for n in (10, 100, 1000, 10000, 100000):
    cs = chain_size(n, b, 0.45)
    sw = swelling_ratio(n, b, cs.excluded_volume)
    print(f"{n:>7} {cs.regime:<20} {cs.size:>7.1f} {cs.size / (b * n**0.5):>6.2f} {sw:>38.2f}")
print("Swelling grows only as N^(1/10): a good solvent expands a long chain by a factor of 2-3, never 10.")
