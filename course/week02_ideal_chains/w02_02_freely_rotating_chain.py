"""Elementary Polymer Physics - Week 2 - Example 2: the freely rotating chain and Flory's C_inf.

Real backbone bonds keep a fixed bond angle (tetrahedral carbon: the angle between successive
bond vectors is theta = 180 - 112 = 68 degrees) but rotate freely about the bond. Bond
correlations decay as <cos theta_ij> = (cos theta)^|i-j|, which gives the characteristic ratio
C_n = <R^2> / (n l^2) -> C_inf = (1 + cos theta) / (1 - cos theta) for long chains.
Reading: R&C Section 2.3.1; Flory, Statistical Mechanics of Chain Molecules, Chapter 1.
"""

import math

from polyphys.ideal_chain import characteristic_ratio_finite, freely_rotating_characteristic_ratio

print(f"{'angle between bonds theta [deg]':>32} {'cos theta':>10} {'C_inf':>7}   example")
examples = {0.0: "", 60.0: "", 68.0: "C-C backbone (tetrahedral)", 90.0: "", 109.5: "", 120.0: ""}
for theta, note in examples.items():
    if theta == 0.0:
        print(f"{theta:>32.1f} {1.0:>10.3f} {'inf':>7}   rigid rod (all bonds parallel)")
        continue
    print(
        f"{theta:>32.1f} {math.cos(math.radians(theta)):>10.3f} {freely_rotating_characteristic_ratio(theta):>7.3f}   {note}"
    )

print("\ntheta = 90 deg gives C_inf = 1 (as freely jointed); larger angles fold the chain back (C_inf < 1).")
print("For the tetrahedral backbone C_inf = 2.2, still far below the measured 7.4 for polyethylene:")
print("free rotation is not enough - torsional preferences matter (next example).\n")

c_inf = freely_rotating_characteristic_ratio(68.0)
print("Approach of C_n to C_inf for the tetrahedral freely rotating chain:")
print(f"{'n bonds':>8} {'C_n':>7} {'C_n / C_inf':>11}")
for n in (1, 2, 5, 10, 20, 50, 100, 1000):
    cn = characteristic_ratio_finite(n, 68.0)
    print(f"{n:>8} {cn:>7.3f} {cn / c_inf:>11.3f}")
cos68 = math.cos(math.radians(68.0))
print(
    f"\nBond correlations die off as cos(68)^k = {cos68:.3f}^k, i.e. over ~{-1 / math.log(cos68):.1f} bond, yet C_n reaches"
)
print("90 % of C_inf only after ~10 bonds: the deficit is an end effect that decays as 1/n. Short")
print("oligomers are therefore relatively more compact than long chains on a per-bond basis.")
