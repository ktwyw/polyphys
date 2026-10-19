"""Elementary Polymer Physics - Week 2 - Example 7: the worm-like chain and the persistence length.

Stiff polymers (DNA, actin, microtubules) bend smoothly instead of at discrete joints. In the
Kratky-Porod worm-like chain the tangent correlation decays as exp(-s / l_p) along the contour,
which gives <R^2> = 2 l_p L - 2 l_p^2 [1 - exp(-L / l_p)]: a rod (R = L) for L << l_p and a
Gaussian coil with Kuhn length b = 2 l_p for L >> l_p. The persistence length is set by the
bending rigidity, l_p = kappa / k_B T.
Reading: R&C Section 2.3.3; Phillips et al., Physical Biology of the Cell, Chapter 10.
"""

import math

from polyphys.constants import K_B
from polyphys.ideal_chain import (
    DNA_PERSISTENCE_LENGTH,
    dna_contour_length,
    persistence_length_from_kuhn,
    wlc_mean_square_end_to_end,
    wlc_radius_of_gyration_squared,
    wlc_rigidity_regime,
)
from polyphys.polymers import POLYMERS

T = 298.15
kT_pn_nm = K_B * T * 1e21  # pN nm
ps = POLYMERS["PS"]
# (name, persistence length [nm], typical contour length [nm])
cases = [
    ("polystyrene, 100 kg/mol", persistence_length_from_kuhn(ps.kuhn_length), ps.contour_length(1.0e5)),
    ("dsDNA, 147 bp (nucleosome)", DNA_PERSISTENCE_LENGTH, dna_contour_length(147)),
    ("dsDNA, 2 kbp plasmid fragment", DNA_PERSISTENCE_LENGTH, dna_contour_length(2000)),
    ("dsDNA, lambda phage 48.5 kbp", DNA_PERSISTENCE_LENGTH, dna_contour_length(48502)),
    ("F-actin filament, 10 um", 17.0e3, 10.0e3),
    ("microtubule, 20 um", 5.0e6, 20.0e3),
]

print(f"Worm-like chains at {T:.0f} K (k_B T = {kT_pn_nm:.2f} pN nm)\n")
print(
    f"{'polymer':<30} {'l_p [nm]':>9} {'L [nm]':>9} {'L/l_p':>8} {'R_rms [nm]':>11} {'R_rms/L':>8} "
    f"{'R_g [nm]':>9} {'kappa [pN nm^2]':>16}  regime"
)
for name, lp, length in cases:
    r = math.sqrt(wlc_mean_square_end_to_end(length, lp))
    rg = math.sqrt(wlc_radius_of_gyration_squared(length, lp))
    kappa = lp * kT_pn_nm
    print(
        f"{name:<30} {lp:>9.3g} {length:>9.3g} {length / lp:>8.3g} {r:>11.4g} {r / length:>8.3f} "
        f"{rg:>9.4g} {kappa:>16.3g}  {wlc_rigidity_regime(length, lp)}"
    )

print("\nCrossover for DNA: R^2 / (2 l_p L) -> 1 only for L >> l_p; R^2 / L^2 -> 1 for L << l_p")
print(f"{'L / l_p':>8} {'R^2 / L^2':>10} {'R^2 / (2 l_p L)':>16}")
for x in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0, 1000.0):
    big_l = x * DNA_PERSISTENCE_LENGTH
    r2 = wlc_mean_square_end_to_end(big_l, DNA_PERSISTENCE_LENGTH)
    print(f"{x:>8g} {r2 / big_l**2:>10.4f} {r2 / (2 * DNA_PERSISTENCE_LENGTH * big_l):>16.4f}")

print("\nPolystyrene is a coil already a few nm from any point; a nucleosome's 147 bp of DNA (L = 1 l_p)")
print("must be bent hard by the histones; lambda DNA is a floppy coil of ~165 Kuhn segments (b = 100 nm);")
print("actin is nearly straight over a cell, and microtubules are rods on every cellular scale.")
print("The same formula covers nearly 7 orders of magnitude of stiffness: only L / l_p matters.")
