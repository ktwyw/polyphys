"""Elementary Polymer Physics - Week 9 - Example 11: lamellar period - strong versus weak segregation.

Strong segregation (chi N >> 10): narrow interfaces cost gamma per area, and each block is stretched
like a brush. Per chain (symmetric diblock, period d, segment volume v):
    F/kT = 2 N b sqrt(chi/6) / d  (interface: area per chain 2 N v / d)  +  pi^2 d^2 / (32 N b^2)  (stretching)
Minimising gives d = (32/pi^2)^(1/3) 6^(-1/6) b N^(2/3) chi^(1/6) = 1.10 b N^(2/3) chi^(1/6): chains are
stretched beyond their Gaussian size. Near the ODT (weak segregation) d = 2 pi / q* = 3.23 R_g ~ N^(1/2).
Reading: R&C Section 4.7 (problems); Semenov, Sov. Phys. JETP 61, 733 (1985); Hashimoto et al. Macromolecules 1980.
"""

import math

from polyphys._solvers import linear_fit, minimize_scalar
from polyphys.blends import Diblock, lamellar_period, weak_segregation_period

b, chi = 0.65, 0.10  # segment length [nm] and a strongly incompatible pair (e.g. PS-PI near room temperature)


def free_energy_per_chain(d: float, N: float) -> float:
    """Strong-segregation free energy per chain [kT] of a symmetric lamellar phase with period d [nm]."""
    return 2.0 * N * b * math.sqrt(chi / 6.0) / d + math.pi**2 * d**2 / (32.0 * N * b**2)


print(f"Strong segregation, b = {b} nm, chi = {chi}: minimise F(d) numerically and compare with the formula")
print(f"{'N':>6} {'chi N':>6} {'d_min [nm]':>11} {'1.1 b N^2/3 chi^1/6':>20} {'F_min [kT]':>11} {'d / R_0':>8}")
rows = []
for n in (200, 500, 1000, 2000, 5000):
    d_min = minimize_scalar(lambda d, n=n: free_energy_per_chain(d, n), 1.0, 1000.0)
    r0 = b * math.sqrt(n)
    rows.append((n, d_min))
    print(
        f"{n:>6} {chi * n:>6.0f} {d_min:>11.2f} {lamellar_period(n, chi, b):>20.2f} "
        f"{free_energy_per_chain(d_min, n):>11.2f} {d_min / r0:>8.2f}"
    )
slope, _, _ = linear_fit([math.log(n) for n, _ in rows], [math.log(d) for _, d in rows])
print(f"log-log slope d ~ N^{slope:.3f}  (theory 2/3). d/R_0 grows as N^(1/6): blocks are stretched.\n")

print("Period of a symmetric diblock as the chain length crosses from weak to strong segregation:")
print(f"{'N':>6} {'chi N':>6} {'regime':>20} {'d weak [nm]':>12} {'d strong [nm]':>14} {'Diblock.period':>15}")
for n in (120, 200, 400, 800, 2000):
    blk = Diblock(N=n, f=0.5, chi=chi, b=b)
    print(
        f"{n:>6} {blk.chi_n:>6.0f} {blk.regime:>20} {weak_segregation_period(n, b):>12.1f} "
        f"{lamellar_period(n, chi, b):>14.1f} {blk.period:>15.1f}"
    )
print("\nWhat this means: SAXS on PS-PI or PS-PMMA lamellae finds d ~ M^0.64-0.67 (Hashimoto, Hadziioannou),")
print("the 2/3 law, and periods of 10-100 nm for M = 10-500 kg/mol - the length scale used in block-copolymer")
print("lithography. The jump in Diblock.period at chi N = 50 is an artefact of switching formulas: the real")
print("crossover is smooth. Near the ODT mean field predicts d ~ N^(1/2); experiments find ~N^0.8 (fluctuations).")
