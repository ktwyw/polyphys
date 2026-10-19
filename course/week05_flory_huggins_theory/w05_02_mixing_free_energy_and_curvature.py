"""Elementary Polymer Physics - Week 5 - Example 2: the Flory-Huggins free energy of mixing and its curvature.

Adding the mean-field contact energy chi phi (1 - phi) to the lattice entropy gives, per site,
    f / kT = (phi / N) ln phi + (1 - phi) ln(1 - phi) + chi phi (1 - phi),
with chi = z [eps_AB - (eps_AA + eps_BB) / 2] / kT. A negative f is not enough for a single phase:
the mixture is locally stable only where the curve is convex, f'' = 1/(N phi) + 1/(1 - phi) - 2 chi > 0.
Where f'' < 0 any small fluctuation lowers the free energy and the solution demixes spontaneously.
Reading: R&C Sections 4.3-4.4; Hiemenz & Lodge Chapter 7.
"""

from polyphys.blends import decomposition_mechanism, second_derivative
from polyphys.constants import R_GAS
from polyphys.solutions import FloryHuggins, critical_point

N = 100
phi_c, chi_c = critical_point(N)
print(f"Polymer solution N = {N}: critical point phi_c = {phi_c:.4f}, chi_c = {chi_c:.4f}\n")

phis = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7)
chis = (0.0, 0.5, chi_c, 0.7, 1.0)
print("Free energy of mixing f/kT per site")
print(f"{'phi':>6}" + "".join(f"{'chi=' + format(c, '.3f'):>12}" for c in chis))
for phi in phis:
    print(f"{phi:>6.2f}" + "".join(f"{FloryHuggins(N, c).free_energy(phi):>12.5f}" for c in chis))
print("f is negative almost everywhere even at chi = 1: 'f < 0' does NOT mean the solution is one phase.\n")

print("Curvature f'' = d2(f/kT)/dphi2 (negative = locally unstable)")
print(f"{'phi':>6}" + "".join(f"{'chi=' + format(c, '.3f'):>12}" for c in chis))
for phi in phis:
    print(f"{phi:>6.2f}" + "".join(f"{second_derivative(phi, N, 1, c):>12.4f}" for c in chis))
print(f"At chi = chi_c = {chi_c:.3f} the curvature just touches zero at phi_c = {phi_c:.3f}; at larger chi a")
print("range of compositions around phi_c has f'' < 0.\n")

chi = 0.7
print(f"Stability at chi = {chi} (N = {N}):")
for phi in (0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4):
    print(f"  phi = {phi:<6} -> {decomposition_mechanism(phi, N, 1, chi)}")
print("The metastable band (f'' > 0 but inside the binodal) appears in Example 7.\n")

# what chi means energetically
T = 298.15
print(f"Size of the contact energy at {T:.0f} K: dH_mix = chi R T phi (1 - phi) per mole of lattice sites")
for c in (0.1, 0.5, 1.0):
    print(f"  chi = {c:<4}: dH_mix(phi = 0.5) = {c * R_GAS * T * 0.25:7.1f} J/mol of sites")
print("A few hundred J/mol - less than a tenth of k T per contact - is enough to precipitate a long polymer.")
