"""Elementary Polymer Physics - Week 3 - Example 9: measuring nu from R_g versus M.

Light or neutron scattering on a series of narrow fractions gives R_g(M). A log-log fit gives the
apparent exponent nu: 1/2 in a theta solvent, 0.588 asymptotically in a good solvent. Real
good-solvent data rarely reach the asymptote, so the local slope d ln R_g / d ln M creeps up with M.
We fit illustrative data for polystyrene in toluene (consistent with the two-parameter theory, with
~1.5 % scatter) over different molar-mass windows, and cross-check with the Mark-Houwink exponent.
Reading: R&C Sections 3.2-3.3; Hiemenz & Lodge Section 8.8; Fetters et al., J. Phys. Chem. Ref. Data 23, 619 (1994).
"""

import math

from polyphys._solvers import linear_fit
from polyphys.polymers import MARK_HOUWINK

# Illustrative R_g [nm] of PS fractions in toluene at 25 degC (good solvent) and in cyclohexane at theta
good = [
    (1.0e4, 3.3),
    (2.2e4, 5.2),
    (5.0e4, 8.0),
    (1.1e5, 13.0),
    (2.4e5, 19.9),
    (5.2e5, 31.2),
    (1.1e6, 49.7),
    (2.5e6, 78.3),
    (5.5e6, 124.0),
    (1.2e7, 198.6),
]
theta = [(m, 0.0269 * math.sqrt(m)) for m, _ in good]  # R_g^2/M = 7.24e-4 nm^2 mol/g (Week 2, Example 12)


def fit(data, lo=0.0, hi=math.inf):
    pts = [(m, r) for m, r in data if lo <= m <= hi]
    slope, icpt, r2 = linear_fit([math.log(m) for m, _ in pts], [math.log(r) for _, r in pts])
    # standard error of the slope from the residuals
    xs = [math.log(m) for m, _ in pts]
    res = [math.log(r) - (icpt + slope * x) for x, (_, r) in zip(xs, pts)]
    xbar = sum(xs) / len(xs)
    se = math.sqrt(sum(e * e for e in res) / max(len(xs) - 2, 1) / sum((x - xbar) ** 2 for x in xs))
    return slope, se, math.exp(icpt), len(pts)


print(f"{'M [g/mol]':>10} {'R_g good [nm]':>14} {'R_g theta [nm]':>15} {'alpha_g = R_g/R_g0':>19}")
for (m, rg), (_, rg0) in zip(good, theta):
    print(f"{m:>10.1e} {rg:>14.1f} {rg0:>15.1f} {rg / rg0:>19.2f}")

print(f"\n{'fit window [g/mol]':<24} {'n':>3} {'nu (good solvent)':>18} {'+-':>6} {'prefactor [nm]':>15}")
for lo, hi in [(0, math.inf), (1e4, 1.2e5), (1e5, 1.2e6), (1e6, 1.3e7)]:
    nu, se, a, n = fit(good, lo, hi)
    window = f"{lo:.0e} - {hi:.1e}" if hi < math.inf else "all data"
    print(f"{window:<24} {n:>3} {nu:>18.3f} {se:>6.3f} {a:>15.4f}")
nu_t, se_t, a_t, _ = fit(theta)
print(f"{'theta solvent, all':<24} {len(theta):>3} {nu_t:>18.3f} {se_t:>6.3f} {a_t:>15.4f}")

mh = MARK_HOUWINK[("PS", "toluene")]
print(
    f"\nMark-Houwink PS/toluene: a = {mh.a}. Since [eta] ~ R^3 / M, a = 3 nu - 1 -> nu = (a + 1)/3 = {(mh.a + 1) / 3:.3f}"
)
print("\nThe global fit gives nu ~ 0.58, consistent with Mark-Houwink. The low-M window gives a smaller")
print("apparent exponent (short chains contain few thermal blobs), and even at 10^7 g/mol the local slope is")
print("still below the asymptotic 0.588: the crossover from 1/2 is slow. A single 'nu' from a narrow range")
print("of M can mislead - always quote the window. Note how the prefactor drifts with the window too.")
