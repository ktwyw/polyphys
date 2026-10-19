"""Elementary Polymer Physics - Week 3 - Example 4: the Flory exponent nu = 3/(d+2) in d dimensions.

In d dimensions the Flory free energy is F/kT ~ R^2 / (N b^2) + v N^2 / R^d, and its minimum gives
R ~ N^nu with nu = 3/(d+2). The mean-field estimate is exact in d = 1 and 2 and very close in
d = 3 (0.600 vs 0.588). At d = 4 it equals the ideal value 1/2: an ideal chain has v N^2 / R^d ~ N^(2 - d/2)
pairwise contacts, which vanish for d > 4 - the upper critical dimension above which chains are ideal.
Reading: R&C Section 3.2 (Flory theory in d dimensions); de Gennes, Scaling Concepts, Section I.3.
"""

from polyphys._solvers import minimize_scalar
from polyphys.simulation import fit_exponent  # pure-Python fit, no numpy needed


def flory_size(N, d, b=1.0, v=1.0):
    """Minimise F(R) = R^2/(N b^2) + v N^2 / R^d numerically."""
    return minimize_scalar(lambda r: r**2 / (N * b**2) + v * N**2 / r**d, 0.1, 10.0 * N)


exact = {
    1: (1.0, "exact (rod-like: a 1D SAW can only go straight)"),
    2: (0.75, "exact (Nienhuis 1982)"),
    3: (0.588, "renormalisation group / simulation"),
    4: (0.5, "ideal, with logarithmic corrections"),
}
Ns = [10**k for k in range(2, 7)]
print(
    f"{'d':>2} {'nu numeric':>11} {'3/(d+2)':>8} {'best known':>11}  {'contacts of an ideal coil ~ N^(2-d/2)':>38}   source"
)
for d in (1, 2, 3, 4):
    sizes = [flory_size(n, d) for n in Ns]
    nu, _ = fit_exponent(Ns, sizes)
    nu_best, src = exact[d]
    print(f"{d:>2} {nu:>11.4f} {3 / (d + 2):>8.4f} {nu_best:>11.3f}  {'N^' + format(2 - d / 2, '.1f'):>38}   {src}")

print(f"\n{'d':>2} {'N':>8} {'R_Flory / b':>12} {'R_ideal / b':>12} {'swelling':>9}")
for d in (1, 2, 3, 4, 5):
    for n in (100, 10000):
        r_f, r_0 = flory_size(n, d), n**0.5
        note = "" if d < 5 else "  (d > 4: the 'minimum' would be < R_0; chain stays ideal)"
        print(f"{d:>2} {n:>8} {r_f:>12.1f} {r_0:>12.1f} {r_f / r_0:>9.2f}{note}")

print("\nThe lower the dimension, the more a chain is forced to meet itself and the stronger it swells:")
print("in d = 1 a self-avoiding walk is a rod (nu = 1), on a surface nu = 3/4 (adsorbed chains, 2D films),")
print("in 3D nu ~ 3/5. For d >= 4 random walks rarely self-intersect and excluded volume is irrelevant.")
print("That is also why chains in a melt are ideal: excluded volume is screened (Flory theorem).")
