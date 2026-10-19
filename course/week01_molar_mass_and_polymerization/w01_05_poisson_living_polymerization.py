"""Elementary Polymer Physics - Week 1 - Example 5: the Poisson distribution of living polymerisation.

In a living (e.g. anionic) polymerisation all chains start at once and nothing terminates
them, so every chain grows at the same average rate. The number of monomers added is then
Poisson distributed with mean nu = [M]_0 / [I]_0 * conversion; the dispersity
D = 1 + nu/(nu+1)^2 ~ 1 + 1/X_n approaches 1 for long chains - the narrowest distribution
a synthesis can give. Compare the Flory distribution of step growth, D -> 2.
Reading: R&C Chapter 1 (molar mass distributions); Hiemenz & Lodge Chapter 4.
"""

from polyphys.molar_mass import flory, poisson, poisson_dispersity
from polyphys.polymerization import living_degree, living_dispersity

m0 = 104.15  # g/mol, styrene
monomer, initiator = 1.0, 0.010  # mol/L styrene and sec-butyllithium (illustrative recipe)

print("Living anionic polymerisation of styrene (illustrative recipe):")
print(f"{'conversion':>10} {'X_n':>7} {'M_n [g/mol]':>12} {'D (Poisson)':>12} {'D ~ 1 + 1/X_n':>14}")
for conv in (0.1, 0.25, 0.5, 0.75, 1.0):
    xn = living_degree(monomer, initiator, conv)  # X_n = ([M]0/[I]0) p
    print(
        f"{conv:>10.2f} {xn:>7.1f} {xn * m0:>12,.0f} {poisson_dispersity(xn - 1):>12.4f} {living_dispersity(xn):>14.4f}"
    )
print("M_n grows linearly with conversion - the signature of a living polymerisation.")
print("Sampling the reactor at intermediate times gives a series of narrow standards.\n")

print("Shape of the distribution: Poisson versus Flory at the same X_n = 100")
nu = 99.0  # monomers added per initiator -> X_n = nu + 1 = 100
pois = poisson(nu, m0)
flo = flory(0.99, m0)
print(f"  Poisson: {pois.summary()}")
print(f"  Flory:   {flo.summary()}")
for label, d in (("Poisson", pois), ("Flory", flo)):
    w_half = d.cumulative_weight_fraction(0.5 * d.Mn)  # weight fraction with M < Mn/2
    w_double = 1 - d.cumulative_weight_fraction(2.0 * d.Mn)  # weight fraction with M > 2 Mn
    print(f"  {label:<8} weight fraction below M_n/2: {w_half:.4f};  above 2 M_n: {w_double:.4f}")
print("The Poisson sample is essentially all within +-20 % of M_n; the Flory sample spans decades.")

print("\nStandard deviation of the chain length in the Poisson distribution: sqrt(nu)")
for nu in (10.0, 100.0, 1000.0):
    print(
        f"  nu = {nu:>6.0f}: sigma = {nu**0.5:>5.1f} units, relative width sigma/X_n = {nu**0.5 / (nu + 1):.3f}, D = {poisson_dispersity(nu):.4f}"
    )
print(
    "Real 'living' samples show D ~ 1.02-1.10 because initiation is not instantaneous and impurities terminate some chains."
)
