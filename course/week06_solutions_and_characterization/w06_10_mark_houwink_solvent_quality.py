"""Elementary Polymer Physics - Week 6 - Example 10: Mark-Houwink exponents and solvent quality.

Empirically [eta] = K M^a over a range of molar masses. Combining Flory-Fox ([eta] ~ R^3 / M) with
R ~ M^nu gives a = 3 nu - 1: a = 0.5 in a theta solvent, ~0.7-0.8 in a good solvent, 0 for compact
spheres (globules, dendrimers, proteins) and up to ~1.8-2 for rigid rods. So the exponent alone tells
the solvent quality and the shape of the molecule. The PMMA calibration data are *illustrative*.
Reading: R&C Chapter 8; Hiemenz & Lodge Chapter 9; Brandrup & Immergut, Polymer Handbook.
"""

import random

from polyphys.characterization import fit_mark_houwink, mark_houwink_exponent_from_flory
from polyphys.polymers import MARK_HOUWINK

print("Exponent a = 3 nu - 1 for chain shapes")
for label, nu in [
    ("compact globule / sphere", 1 / 3),
    ("ideal coil (theta)", 0.5),
    ("swollen coil (good)", 0.588),
    ("rigid rod", 1.0),
]:
    print(f"  {label:<26} nu = {nu:.3f}  ->  a = {mark_houwink_exponent_from_flory(nu):.2f}")

print("\nLibrary Mark-Houwink constants ([eta] in mL/g, M in g/mol)")
print(
    f"{'polymer/solvent':<20} {'T [K]':>7} {'K [mL/g]':>9} {'a':>6} {'nu = (a+1)/3':>13} {'[eta] @ 1e5':>12}  quality"
)
for (poly, solv), mh in MARK_HOUWINK.items():
    nu = (mh.a + 1) / 3
    quality = "theta" if abs(mh.a - 0.5) < 0.02 else "good" if mh.a > 0.6 else "marginal"
    print(
        f"{poly + '/' + solv:<20} {mh.temperature:>7.2f} {mh.K:>9.4f} {mh.a:>6.3f} {nu:>13.3f}"
        f" {mh.intrinsic_viscosity(1e5):>12.1f}  {quality}"
    )
print("K and a are strongly correlated: a larger a comes with a smaller K. Compare [eta] at a common M")
print("rather than comparing K values.\n")

# fitting a calibration from narrow fractions (illustrative PMMA in THF data, 2 % scatter)
rng = random.Random(3)
true = MARK_HOUWINK[("PMMA", "THF")]
Ms = [2.5e4, 5e4, 1e5, 2.5e5, 5e5, 1e6, 2e6]
etas = [true.intrinsic_viscosity(m) * (1 + rng.gauss(0, 0.02)) for m in Ms]
print("Illustrative narrow PMMA fractions in THF at 25 degC")
print(f"{'M [kg/mol]':>10} {'[eta] [mL/g]':>13}")
for m, e in zip(Ms, etas):
    print(f"{m / 1e3:>10.0f} {e:>13.1f}")
K, a = fit_mark_houwink(Ms, etas)
print(f"Log-log fit: K = {K:.4f} mL/g, a = {a:.3f}  (library: K = {true.K}, a = {true.a})")
print(f"-> nu = (a + 1)/3 = {(a + 1) / 3:.3f}: a good but not athermal solvent.")
print("A few per cent scatter in [eta] can move a by ~0.01 and K by ~10 %: always quote K, a and the M range together.")
