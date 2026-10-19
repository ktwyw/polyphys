"""Example 11 - Worm-like chain: from rigid rod to random coil, with DNA as the example.

Semiflexible polymers such as double-stranded DNA (persistence length l_p = 50 nm) are
described by the Kratky-Porod worm-like chain: <R^2> = 2 l_p L - 2 l_p^2 [1 - exp(-L/l_p)].
For L << l_p the molecule is a rod (R = L); for L >> l_p it is a Gaussian coil with Kuhn
length b = 2 l_p and <R^2> = 2 l_p L. The crossover happens near L ~ l_p, i.e. ~150 base pairs.

Reading: R&C Section 2.3.3; Marko & Siggia, Macromolecules 28, 8759 (1995).
"""

import math

from polyphys.ideal_chain import (
    DNA_MASS_PER_BASE_PAIR,
    DNA_PERSISTENCE_LENGTH,
    dna_contour_length,
    wlc_mean_square_end_to_end,
    wlc_radius_of_gyration_squared,
    wlc_rigidity_regime,
)

lp = DNA_PERSISTENCE_LENGTH
print(f"dsDNA: l_p = {lp} nm, Kuhn length b = 2 l_p = {2 * lp} nm, 0.34 nm per base pair\n")

print(
    f"{'DNA':<22} {'bp':>9} {'L [nm]':>9} {'L/l_p':>7} {'R_rms [nm]':>11} {'R_g [nm]':>9} {'R/L':>6} {'regime':<15} {'M [g/mol]':>10}"
)
samples = [
    ("short oligo", 20),
    ("nucleosome wrap", 147),
    ("1 persistence length", 147),
    ("1 kbp fragment", 1000),
    ("plasmid pUC19", 2686),
    ("lambda phage", 48502),
    ("T4 phage", 168903),
    ("E. coli genome", 4.6e6),
    ("human chromosome 1", 2.49e8),
]
for name, bp in samples:
    L = dna_contour_length(bp)
    r = math.sqrt(wlc_mean_square_end_to_end(L, lp))
    rg = math.sqrt(wlc_radius_of_gyration_squared(L, lp))
    print(
        f"{name:<22} {bp:>9,.0f} {L:>9.4g} {L / lp:>7.3g} {r:>11.4g} {rg:>9.4g} {r / L:>6.3f} "
        f"{wlc_rigidity_regime(L, lp):<15} {bp * DNA_MASS_PER_BASE_PAIR:>10.2e}"
    )

print("\nLimits:")
print(f"{'L/l_p':>6} {'exact <R^2>/L^2':>16} {'rod (1)':>8} {'coil 2 l_p/L':>13}")
for ratio in (0.01, 0.1, 0.5, 1, 2, 5, 10, 100):
    L = ratio * lp
    exact = wlc_mean_square_end_to_end(L, lp) / L**2
    print(f"{ratio:>6} {exact:>16.4f} {1.0:>8.1f} {2 * lp / L:>13.4f}")
print("Below L ~ 0.1 l_p the DNA is a rod; above ~10 l_p it is a coil with R_g = sqrt(l_p L / 3).")

L_lambda = dna_contour_length(48502)
print(
    f"\nLambda DNA: contour 16.5 um, but R_g = {math.sqrt(wlc_radius_of_gyration_squared(L_lambda, lp)) / 1e3:.2f} um:"
)
print("  the coil is 30x smaller than the stretched molecule - it fits comfortably in a 1 um phage head")
print("  only because it is packed much more tightly than a random coil (by motors and condensation).")
