"""Elementary Polymer Physics - Week 12 - Example 2: tube diameter and packing length.

The topological constraints of the neighbours confine a chain to a tube of diameter a = b sqrt(N_e), the size
of an entanglement strand. The primitive path (tube axis) has length L = a Z = N b^2 / a, shorter than the
contour length N b but longer than the coil size b sqrt(N). Why is N_e what it is? The packing length
p = M_K / (rho N_A b^2) = v_K / b^2 measures how 'thick' a chain is; entanglements form when ~20 other strands
share the volume of one strand, which gives a ~ 20 p and G_N ~ kT / p^3 (Fetters-Lohse-Witten-Milner).
Reading: R&C Sections 7.2.1 and 9.2 (Eq. 9.3, 9.11; Table 7.1); Fetters et al., Macromolecules 27, 4639 (1994).
"""

import math

from polyphys.constants import kT
from polyphys.dynamics import plateau_modulus, tube_length
from polyphys.polymers import POLYMERS

print(
    f"{'polymer':>7} {'b [nm]':>7} {'N_e':>6} {'a [nm]':>7} {'p [nm]':>7} {'a / p':>6} {'G_N p^3 / kT':>13} {'n_t':>5}"
)
ratios = []
for abbr, poly in POLYMERS.items():
    T = poly.density_temperature
    a, p = poly.tube_diameter, poly.packing_length
    g = plateau_modulus(poly.density, poly.entanglement_mass, T)
    x = g * (p * 1e-9) ** 3 / kT(T)  # dimensionless plateau modulus
    ratios.append(a / p)
    print(
        f"{abbr:>7} {poly.kuhn_length:>7.2f} {poly.entanglement_segments:>6.1f} {a:>7.2f} {p:>7.3f} {a / p:>6.1f} {x:>13.4f} {1 / math.sqrt(x):>5.1f}"
    )
mean = sum(ratios) / len(ratios)
print(
    f"\na / p = {mean:.0f} +/- {(sum((r - mean) ** 2 for r in ratios) / len(ratios)) ** 0.5:.0f} across very different chemistries;"
)
print("n_t = (kT / G_N p^3)^(1/2) ~ 20 is the number of strands that must overlap in one tube segment to entangle")
print("(with a = b N_e^1/2 and G_N = kT / (v_K N_e), n_t = a / p identically - two views of the same rule).")
print("Thin chains (small p: PE, PEO) entangle at low M_e; bulky ones (PS, PDMS) at high M_e.")

ps = POLYMERS["PS"]
print("\nPolystyrene chain of 100 kg/mol: three lengths compared")
M = 1e5
N, n_e = ps.kuhn_segments(M), ps.entanglement_segments
L_tube = tube_length(N, n_e, ps.kuhn_length)
print(f"  contour length        N b          = {N * ps.kuhn_length:7.0f} nm")
print(
    f"  primitive path        L = a Z      = {L_tube:7.0f} nm   (Z = {N / n_e:.1f} tube segments of a = {ps.tube_diameter:.1f} nm)"
)
print(f"  coil size             R = b N^1/2  = {ps.end_to_end_distance(M):7.0f} nm")
print("\nInterpretation: the chain is a random walk of Z tube segments; to escape its tube it must slide (reptate)")
print("along a path Z^(1/2) ~ 3 times longer than its own size, at the Rouse speed of the whole chain - which is")
print("why entangled dynamics is so slow (tau_rep = 3 Z tau_R, Example 3).")
