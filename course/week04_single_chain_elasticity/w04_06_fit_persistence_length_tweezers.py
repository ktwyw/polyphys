"""Elementary Polymer Physics - Week 4 - Example 6: fitting the persistence length to optical-tweezers data.

An optical trap holds a bead tethered by one DNA molecule; moving the stage records force versus
extension. Two ways to extract l_p: (i) at high force 1 - x/L = sqrt(k T / (4 l_p f)) is a straight
line in f^(-1/2) with slope sqrt(k T / (4 l_p)) - a linear fit; (ii) a one-parameter least-squares
search over l_p with the full Marko-Siggia formula. The data below are illustrative (generated from
l_p = 50 nm with 3 % noise); replace them with your own.
Reading: R&C Section 2.6.3; Bustamante et al., Science 265, 1599 (1994).
"""

import math
import random

from polyphys.constants import K_B
from polyphys.single_chain import wlc_force
from polyphys.solvers import linear_fit, minimize_scalar

L, T = 16400.0, 298.0  # contour length [nm] of lambda-DNA, temperature [K]
kT_pn_nm = K_B * T * 1e21  # k T in pN nm (1 J = 1e12 pN x 1e9 nm)

# illustrative "measurement": force [pN] at prescribed extensions, with 3 % multiplicative noise
rng = random.Random(4)
fractions = [0.30, 0.45, 0.60, 0.70, 0.78, 0.84, 0.88, 0.91, 0.93, 0.95, 0.96, 0.97]
forces_pn = [wlc_force(fr * L, L, 50.0, T) * 1e12 * (1 + 0.03 * rng.gauss(0, 1)) for fr in fractions]
print(f"{'x/L':>5} {'f [pN]':>7}")
for fr, f in zip(fractions, forces_pn):
    print(f"{fr:>5.2f} {f:>7.3f}")

# (i) high-force linear fit: y = 1 - x/L versus f^(-1/2), slope = sqrt(k T / (4 l_p))
hi = [(fr, f) for fr, f in zip(fractions, forces_pn) if f > 1.0]  # keep points with f > 1 pN (f l_p >> k T)
slope, intercept, r2 = linear_fit([f**-0.5 for _, f in hi], [1 - fr for fr, _ in hi])
lp_linear = kT_pn_nm / (4 * slope**2)
print(f"\n(i) Linear fit of 1 - x/L vs f^(-1/2) on {len(hi)} high-force points:")
print(f"    slope = {slope:.4f} pN^(1/2), intercept = {intercept:+.4f} (should be ~0), r^2 = {r2:.4f}")
print(f"    l_p = k T / (4 slope^2) = {lp_linear:.1f} nm")


# (ii) least squares in log(force) over all points with the full Marko-Siggia formula
def residual(lp: float) -> float:
    return sum((math.log(wlc_force(fr * L, L, lp, T) * 1e12) - math.log(f)) ** 2 for fr, f in zip(fractions, forces_pn))


lp_fit = minimize_scalar(residual, 10.0, 200.0)
print(f"\n(ii) One-parameter search on the full Marko-Siggia curve: l_p = {lp_fit:.1f} nm")
print(f"     rms deviation in force = {math.sqrt(residual(lp_fit) / len(forces_pn)):.1%}")

print("\nBoth routes recover l_p ~ 50 nm, the textbook value for dsDNA in ~100 mM salt. In practice the")
print("contour length L is a second fit parameter (bead size, linkers), and l_p falls with added salt")
print("because electrostatic repulsion along the backbone is screened (Week 14).")
