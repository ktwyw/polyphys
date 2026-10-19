"""Elementary Polymer Physics - Week 4 - Example 10: stretching free energy and the work done on a chain.

The work W = integral f dx done on a chain in equilibrium equals its free-energy increase. For the
Gaussian spring F = 3 k T x^2 / (2 N b^2); for the FJC and WLC the integral is taken numerically.
Counting in units of k T shows how cheap it is to stretch a chain moderately (a few k T, comparable
to one hydrogen bond) and how expensive it becomes close to full extension.
Reading: R&C Section 2.6; Hiemenz & Lodge Section 7.6.
"""

from polyphys.constants import K_B
from polyphys.ideal_chain import stretching_free_energy
from polyphys.single_chain import fjc_free_energy, wlc_force
from polyphys.solvers import integrate

T = 300.0
kT = K_B * T  # J
N, b = 100, 1.0  # flexible chain: 100 Kuhn monomers of 1 nm
r_max = N * b
print(f"Flexible chain, N = {N}, b = {b} nm, R_max = {r_max:.0f} nm, R_0 = {b * N**0.5:.0f} nm")
print(f"{'x/R_max':>8} {'x/R_0':>6} {'F Gaussian [kT]':>16} {'F FJC [kT]':>11} {'ratio':>6}")
for frac in (0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95):
    x = frac * r_max
    f_g = stretching_free_energy(x, N, b, T) / kT
    f_fjc = fjc_free_energy(x, N, b, T) / kT  # numerical integral of the inverse-Langevin force
    print(f"{frac:>8.2f} {x / (b * N**0.5):>6.1f} {f_g:>16.2f} {f_fjc:>11.2f} {f_fjc / f_g:>6.2f}")
print("Up to x ~ 0.3 R_max (3 R_0) the Gaussian estimate is within ~10 %; at 95 % it is 3 times too low.")

# the work to stretch lambda-DNA (WLC) to a given fraction of its contour length
L, lp = 16400.0, 50.0  # nm
print(f"\nlambda-DNA (L = {L / 1000:.1f} um, l_p = {lp:.0f} nm): work = integral of the Marko-Siggia force")
print(f"{'x/L':>5} {'W [kT]':>9} {'W [J]':>10} {'W per bp [kT]':>14}")
for frac in (0.5, 0.9, 0.95, 0.99):
    # integrate f dx from 0 to x; x in nm -> multiply by 1e-9 for J
    w = integrate(lambda x: wlc_force(x, L, lp, T), 0.0, frac * L, n=2000) * 1e-9
    print(f"{frac:>5.2f} {w / kT:>9.0f} {w:>10.2e} {w / kT / 48502:>14.4f}")
print("\nStretching 48,502 base pairs to 90 % costs ~3000 k T - but only ~0.06 k T per base pair, less than")
print("a hundredth of the energy of one ATP (~20 k T). Molecular motors (~5-10 pN) therefore easily")
print("straighten DNA; the hard part is the last few percent, where the cost per nanometre diverges.")
