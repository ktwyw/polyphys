"""Elementary Polymer Physics - Week 5 - Example 7: the binodal by the common-tangent construction.

Two phases phi' and phi'' coexist when both the solvent and the polymer have the same chemical
potential in each: geometrically, one straight line touches f(phi) at both compositions (the common
tangent). FloryHuggins.binodal() solves this numerically. Because the polymer chemical potential carries
a factor N, the dilute phase phi' is extraordinarily dilute for long chains: the polymer precipitates
almost completely, which is why adding a little non-solvent precipitates a polymer from solution.
Reading: R&C Section 4.4; Hiemenz & Lodge Chapter 7.
"""

import math

from polyphys.solutions import FloryHuggins, critical_point, polymer_chemical_potential, solvent_chemical_potential

N, chi = 1000, 0.6
fh = FloryHuggins(N, chi)
phi1, phi2 = fh.binodal()
s1, s2 = fh.spinodal()
print(f"N = {N}, chi = {chi} (chi_c = {critical_point(N)[1]:.4f})")
print(f"binodal:  phi' = {phi1:.3e}  phi'' = {phi2:.4f}")
print(f"spinodal: {s1:.4f} ... {s2:.4f}   -> metastable bands {phi1:.1e}-{s1:.4f} and {s2:.4f}-{phi2:.4f}\n")

# verify the coexistence conditions
mu_s1, mu_s2 = solvent_chemical_potential(phi1, N, chi), solvent_chemical_potential(phi2, N, chi)
mu_p1, mu_p2 = polymer_chemical_potential(phi1, N, chi), polymer_chemical_potential(phi2, N, chi)
print("Coexistence check (chemical potentials in k T)")
print(f"{'':>22} {'phase I (dilute)':>17} {'phase II (conc.)':>17} {'difference':>11}")
print(f"{'solvent  dmu_s / kT':>22} {mu_s1:>17.6e} {mu_s2:>17.6e} {mu_s1 - mu_s2:>11.1e}")
print(f"{'polymer  dmu_p / kT':>22} {mu_p1:>17.6f} {mu_p2:>17.6f} {mu_p1 - mu_p2:>11.1e}")


# the tangent line itself: slope and intercept identical at both points
def slope(phi: float) -> float:
    """Analytic df/dphi (a finite difference would lose all precision at phi' ~ 1e-7)."""
    return (math.log(phi) + 1.0) / N - (math.log1p(-phi) + 1.0) + chi * (1.0 - 2.0 * phi)


slope1, slope2 = slope(phi1), slope(phi2)
icpt1, icpt2 = fh.free_energy(phi1) - slope1 * phi1, fh.free_energy(phi2) - slope2 * phi2
print(f"\nTangent at phi':  slope {slope1:.6f}, intercept {icpt1:.4e}")
print(f"Tangent at phi'': slope {slope2:.6f}, intercept {icpt2:.4e}   -> one common tangent")
print("(The intercept at phi = 0 is the solvent chemical potential dmu_s/kT, the slope is dmu_p/(N kT) - dmu_s/kT.)")
for phi in (0.05, 0.1, 0.2):
    gain = icpt1 + slope1 * phi - fh.free_energy(phi)
    print(f"  at phi = {phi}: f(two phases) - f(one phase) = {gain:+.2e} kT per site")
print("The two-phase mixture (on the tangent line) lies below the homogeneous curve: demixing pays.\n")

print("How dilute is the polymer-poor phase?")
print(f"{'N':>7} {'chi':>6} {'phi_prime':>11} {'phi_double':>11}")
for n in (100, 1000, 10000):
    for c in (0.6, 0.7, 0.8):
        try:
            b = FloryHuggins(n, c).binodal()
        except ValueError:  # phi' below ~1e-304: beyond double precision
            print(f"{n:>7d} {c:>6.2f} {'< 1e-300':>11} {'':>11}")
            continue
        if b:
            print(f"{n:>7d} {c:>6.2f} {b[0]:>11.2e} {b[1]:>11.4f}")
print("For N = 1e4 at chi = 0.7 essentially no polymer stays in the supernatant: the precipitate contains")
print("all the chains, swollen with solvent to phi'' ~ 0.4.")
