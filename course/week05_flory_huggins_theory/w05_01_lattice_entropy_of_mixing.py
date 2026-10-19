"""Elementary Polymer Physics - Week 5 - Example 1: the lattice model and the entropy of mixing.

Place n_A molecules of A and n_B of B on a lattice of n sites. For small molecules (one site each)
the number of arrangements is Omega = n! / (n_A! n_B!), and Stirling's formula gives the ideal
entropy of mixing per site dS/k = -[phi ln phi + (1 - phi) ln(1 - phi)]. Flory's result for chains
of N_A and N_B connected sites only divides each term by the chain length:
    dS / (k per site) = -[(phi / N_A) ln phi + ((1 - phi) / N_B) ln(1 - phi)].
Connecting monomers into chains removes almost all of the translational entropy of mixing.
Reading: R&C Sections 4.1-4.2; Hiemenz & Lodge Chapter 7; Flory (1953) Chapter XII.
"""

import math

from polyphys.constants import R_GAS
from polyphys.solutions import free_energy_of_mixing

# 1. exact counting versus Stirling for small molecules at phi = 1/2
print("Small molecules (N_A = N_B = 1) at phi = 0.5: exact ln(Omega)/n versus Stirling")
print(f"{'sites n':>9} {'ln Omega / n (exact)':>21} {'ln 2 (Stirling)':>16} {'error':>8}")
for n in (10, 100, 1000, 10**4, 10**6):
    ln_omega = math.lgamma(n + 1) - 2 * math.lgamma(n / 2 + 1)
    print(f"{n:>9d} {ln_omega / n:>21.5f} {math.log(2):>16.5f} {ln_omega / n - math.log(2):>+8.1e}")
print("For a macroscopic sample (n ~ 1e23) Stirling's formula is exact for all practical purposes.\n")


def entropy_per_site(phi: float, n_a: float, n_b: float) -> float:
    """Mixing entropy per lattice site in units of k (chi = 0 free energy with the sign changed)."""
    return -free_energy_of_mixing(phi, n_a, 0.0, n_b)


# 2. entropy of mixing for small molecules, polymer solutions and polymer blends
print("Entropy of mixing per lattice site at phi = 0.5 (units of k; x R for J/(mol of sites K))")
print(f"{'system':<34} {'N_A':>6} {'N_B':>6} {'dS/k':>9} {'dS [J/mol K]':>13} {'vs. small':>10}")
s_small = entropy_per_site(0.5, 1, 1)
for label, na, nb in [
    ("two small-molecule liquids", 1, 1),
    ("oligomer in solvent", 10, 1),
    ("polymer solution", 100, 1),
    ("polymer solution", 10000, 1),
    ("oligomer blend", 10, 10),
    ("polymer blend", 100, 100),
    ("polymer blend", 10000, 10000),
]:
    s = entropy_per_site(0.5, na, nb)
    print(f"{label:<34} {na:>6d} {nb:>6d} {s:>9.5f} {s * R_GAS:>13.4f} {s / s_small:>10.4f}")

print("\nA polymer solution keeps about half of the small-molecule entropy (the solvent still mixes freely),")
print("but a blend of two long polymers keeps only ~1/N of it: 1e-4 of the small-molecule value for N = 1e4.")
print("This tiny entropy is why almost any unfavourable contact energy (chi > 0) makes polymers immiscible.\n")

# 3. composition dependence for a polymer solution: asymmetry of the entropy
N = 1000
print(f"Polymer solution with N = {N}: who contributes the entropy?")
print(f"{'phi':>6} {'polymer term':>13} {'solvent term':>13} {'total dS/k':>11}")
for phi in (0.001, 0.01, 0.05, 0.1, 0.3, 0.5, 0.8):
    sp = -phi / N * math.log(phi)
    ss = -(1 - phi) * math.log(1 - phi)
    print(f"{phi:>6.3f} {sp:>13.2e} {ss:>13.2e} {sp + ss:>11.4f}")
print("At every composition the solvent term dominates (the polymer term is ~1/N smaller): the entropy")
print("of a polymer solution is the")
print("entropy of the solvent molecules exploring the volume vacated by the chains.")
