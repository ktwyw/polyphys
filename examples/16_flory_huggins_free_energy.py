"""Example 16 - Flory-Huggins free energy of mixing: why long chains are hard to dissolve.

On a lattice, the free energy of mixing per site (in k_B T) of a polymer of N segments with a
small-molecule solvent is f(phi) = (phi/N) ln phi + (1 - phi) ln(1 - phi) + chi phi (1 - phi).
The translational entropy of the polymer is divided by N: a chain of N segments gains only as
much entropy as one solvent molecule. The interaction term chi phi (1 - phi) does not shrink,
so the critical chi_c = (1 + N^-1/2)^2 / 2 falls from 2 (N = 1) towards 1/2 as N grows.

Reading: R&C Sections 4.1-4.4; Hiemenz & Lodge Chapter 7.
"""

import math

from polyphys.solutions import binodal, critical_point, free_energy_of_mixing, spinodal_compositions

chain_lengths = (1, 10, 100, 1000)
phis = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)

# 1. The entropic part alone (chi = 0): divided by N for the polymer
print("Entropy of mixing per site, -Delta S / k_B = (phi/N) ln phi + (1-phi) ln(1-phi)   [chi = 0]")
print(f"{'phi':>6}" + "".join(f"{'N = ' + str(n):>11}" for n in chain_lengths) + f"{'polymer part (N=1000)':>23}")
for phi in phis:
    row = "".join(f"{free_energy_of_mixing(phi, n, 0.0):>11.4f}" for n in chain_lengths)
    print(f"{phi:>6.2f}{row}{phi / 1000 * math.log(phi):>23.2e}")
print("For N = 1000 almost all the mixing entropy comes from the solvent; the polymer's own share is ~1e-4 kT/site.\n")

# 2. Full free-energy curves at several chi
for chi in (0.4, 0.55, 0.7, 1.0):
    print(f"f_mix(phi) [kT per site] at chi = {chi}")
    print(f"{'phi':>6}" + "".join(f"{'N = ' + str(n):>11}" for n in chain_lengths))
    for phi in phis:
        print(f"{phi:>6.2f}" + "".join(f"{free_energy_of_mixing(phi, n, chi):>11.4f}" for n in chain_lengths))
    print()

# 3. Critical points and phase separation
print("Critical point and coexisting phases (common tangent)")
print(f"{'N':>6} {'phi_c':>7} {'chi_c':>7}  " + "  ".join(f"{'chi = ' + str(c):>23}" for c in (0.55, 0.7, 1.0)))
for n in chain_lengths:
    phi_c, chi_c = critical_point(n)
    cells = []
    for chi in (0.55, 0.7, 1.0):
        b = binodal(n, chi)
        cells.append(f"{'one phase':>23}" if b is None else f"{b[0]:>10.2e} / {b[1]:>10.3f}")
    print(f"{n:>6} {phi_c:>7.4f} {chi_c:>7.4f}  " + "  ".join(cells))
print("(entries: dilute / concentrated binodal volume fractions)\n")

sp = spinodal_compositions(1000, 0.55)
print(f"N = 1000, chi = 0.55: spinodal at phi = {sp[0]:.4f} and {sp[1]:.3f}; between the binodal and the spinodal the")
print("solution is metastable and separates only by nucleation.\n")
print("What this means: a solvent with chi = 0.55 dissolves its own dimer or decamer at any composition, but")
print("not a 1000-mer, whose dilute phase holds almost no polymer. Because chi_c -> 1/2 for long chains, a")
print("high polymer needs a solvent with chi < ~0.5 - a 'good' or theta solvent - to dissolve at all.")
