"""Elementary Polymer Physics - Week 3 - Example 3: Flory theory of a swollen chain by free-energy minimisation.

Flory's estimate of the free energy of a chain of size R combines the entropic (elastic) cost of
stretching and the mean-field repulsion between its monomers:
    F(R) / kT = (3/2) R^2 / (N b^2)  +  v N^2 / R^3 .
Minimising gives R_F^5 = v b^2 N^3, i.e. R_F = b (v/b^3)^(1/5) N^(3/5) with nu = 3/5 (exact 0.588).
We minimise F numerically, compare with the formula, and add the ideal-chain compression term
(3/2) N b^2 / R^2, which gives Flory's alpha^5 - alpha^3 equation and the theta-side crossover.
Reading: R&C Section 3.2; de Gennes, Scaling Concepts, Section I.3; Flory (1949) J. Chem. Phys. 17, 303.
"""

import math

from polyphys._solvers import minimize_scalar
from polyphys.real_chain import flory_radius


def free_energy(r, N, b, v, compression=False):
    f = 1.5 * r**2 / (N * b**2) + v * N**2 / r**3
    if compression:
        f += 1.5 * N * b**2 / r**2
    return f


b = 1.0  # nm
N, v = 1000, 1.0  # athermal solvent, v = b^3
print(f"F(R) for N = {N}, v = b^3 (athermal), b = 1 nm  [units of k_B T]\n")
print(f"{'R [nm]':>7} {'elastic':>9} {'repulsion':>10} {'F total':>9}")
r_opt = minimize_scalar(lambda r: free_energy(r, N, b, v), 1.0, 10.0 * N**0.6)
for r in (20.0, 31.6, 50.0, 0.8 * r_opt, r_opt, 1.2 * r_opt, 120.0, 200.0):
    el = 1.5 * r**2 / (N * b**2)
    rep = v * N**2 / r**3
    mark = "  <- minimum" if r == r_opt else ("  <- ideal R_0" if abs(r - 31.6) < 0.1 else "")
    print(f"{r:>7.1f} {el:>9.2f} {rep:>10.2f} {el + rep:>9.2f}{mark}")
print("\nAt the minimum the two terms are comparable (elastic = 3/2 x repulsion): F_min ~ N^(1/5) kT.")

print(
    f"\n{'N':>8} {'v/b^3':>6} {'R_min numeric':>14} {'R_F formula':>12} {'R_0':>8} {'R/R_0':>6} {'R/R_0 with compression':>23}"
)
for N, v in [(100, 1.0), (1000, 1.0), (10000, 1.0), (100000, 1.0), (1000, 0.1), (1000, 0.01), (1000, 0.001)]:
    r0 = b * math.sqrt(N)
    r_num = minimize_scalar(lambda r, N=N, v=v: free_energy(r, N, b, v), 0.1 * r0, 10 * r0 * N**0.1)
    r_cmp = minimize_scalar(lambda r, N=N, v=v: free_energy(r, N, b, v, compression=True), 0.1 * r0, 10 * r0 * N**0.1)
    print(
        f"{N:>8} {v:>6.3f} {r_num:>14.2f} {flory_radius(N, b, v):>12.2f} {r0:>8.1f} {r_num / r0:>6.2f} {r_cmp / r0:>23.2f}"
    )

print("\nThe numerical minimum reproduces R_F = b (v/b^3)^(1/5) N^(3/5) exactly. Without the compression term")
print("Flory theory predicts R < R_0 for weak excluded volume (v = 0.001 b^3) - unphysical; the extra")
print("term keeps R >= R_0 and makes alpha = R/R_0 obey alpha^5 - alpha^3 ~ (v/b^3) N^(1/2) = z.")
print("Flory theory works through a lucky cancellation of errors: both terms are overestimated.")
