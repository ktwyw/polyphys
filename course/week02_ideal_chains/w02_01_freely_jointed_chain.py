"""Elementary Polymer Physics - Week 2 - Example 1: the freely jointed chain.

The simplest chain model: n bonds of fixed length l pointing in independent random directions.
Because <cos theta_ij> = 0 for i != j, all cross terms vanish and <R^2> = sum_i sum_j <r_i . r_j> = n l^2.
The chain size grows as the square root of its length, so a long chain is a loose coil that is
far smaller than its fully stretched (contour) length n l. We apply the model naively to
polyethylene - and see why real chains need a correction (C_inf, next example).
Reading: R&C Sections 2.1-2.3; Hiemenz & Lodge Section 6.2.
"""

import math

from polyphys.constants import C_C_BOND
from polyphys.ideal_chain import freely_jointed_mean_square
from polyphys.polymers import POLYMERS

pe = POLYMERS["PE"]
bond = C_C_BOND  # nm, backbone bond length l

print(f"Polyethylene treated as a freely jointed chain of C-C bonds, l = {bond} nm\n")
print(f"{'M [g/mol]':>10} {'n bonds':>9} {'n l [nm]':>10} {'R_FJC [nm]':>11} {'R / (n l)':>10} {'R_real [nm]':>12}")
for m in (1.0e3, 1.0e4, 1.0e5, 1.0e6, 1.0e7):
    n = pe.backbone_bonds(m)
    r_fjc = math.sqrt(freely_jointed_mean_square(n, bond))
    r_real = pe.end_to_end_distance(m)  # uses C_inf = 7.4 from the database
    print(f"{m:>10.0e} {n:>9,.0f} {n * bond:>10,.1f} {r_fjc:>11.2f} {r_fjc / (n * bond):>10.4f} {r_real:>12.2f}")

print("\nR ~ n^(1/2): 100x more bonds make the coil only 10x larger, so long chains are very")
print("sparse. The measured PE size is sqrt(C_inf) = sqrt(7.4) = 2.7x the FJC estimate: real bonds")
print("have fixed angles and preferred torsions, which stiffen the chain locally.")

# Where does n l^2 come from? <R^2> = n l^2 + l^2 sum_{i != j} <cos theta_ij>; check a correlated case.
print("\nIf successive bonds were correlated with <cos> = c (and c^k at separation k), the cross terms")
print("add up to <R^2> -> n l^2 (1 + c) / (1 - c) for long chains:")
print(f"{'c':>6} {'<R^2> / n l^2':>14}")
for c in (0.0, 0.2, 0.333, 0.5, 0.8):
    print(f"{c:>6.3f} {(1 + c) / (1 - c):>14.2f}")
print("Correlations only renormalise the prefactor; the n^(1/2) law survives (central-limit theorem).")
