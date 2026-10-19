"""Elementary Polymer Physics - Week 3 - Example 11: polymer brushes (Alexander-de Gennes).

Chains end-grafted to a surface with sigma chains per unit area form isolated 'mushrooms' of size
R_F when the grafting distance D = sigma^(-1/2) exceeds R_F. Once D < R_F they overlap and stretch
away from the surface. In the Alexander-de Gennes picture each chain is a string of blobs of size
D; inside a blob the chain is a swollen coil, g = (D/b)^(5/3) (v/b^3)^(-1/3), so the brush height is
    h = (N/g) D = N b (sigma b^2)^(1/3) (v/b^3)^(1/3)      (good solvent),   h = N b (sigma b^2)^(1/2) (theta).
The library has no brush module, so the formulas are implemented inline here.
Reading: de Gennes, Macromolecules 13, 1069 (1980); Milner, Science 251, 905 (1991); R&C Chapter 3 (blobs).
"""

import math

from polyphys.real_chain import flory_radius


def brush_height(N, b, sigma, v):
    """Alexander-de Gennes brush height [nm] (sigma in chains/nm^2, v in nm^3); good solvent if v > 0."""
    if v > 0:
        return N * b * (sigma * b**2) ** (1 / 3) * (v / b**3) ** (1 / 3)
    return N * b * (sigma * b**2) ** 0.5  # theta solvent: ideal blobs, g = (D/b)^2


def free_energy_per_chain(N, b, sigma, v):
    """~ k_B T per blob: F/kT ~ h / D = number of blobs per chain."""
    return brush_height(N, b, sigma, v) * math.sqrt(sigma)


# Generic athermal brush: N = 1000 Kuhn monomers of b = 1 nm
N, b, v = 1000, 1.0, 1.0
r_f = flory_radius(N, b, v)
sigma_star = 1.0 / r_f**2  # grafting density at which mushrooms touch (up to a factor ~ pi/4)
print(f"Athermal chains, N = {N}, b = {b} nm: R_F = {r_f:.1f} nm, overlap sigma* = 1/R_F^2 = {sigma_star:.2e} nm^-2\n")
print(
    f"{'sigma [nm^-2]':>14} {'D [nm]':>7} {'regime':>9} {'h [nm]':>8} {'h/R_F':>6} {'h/(N b)':>8} {'blobs/chain':>12} {'theta h [nm]':>13}"
)
for sigma in (1e-5, 1e-4, sigma_star, 1e-3, 1e-2, 3e-2, 0.1, 0.3):
    d = sigma**-0.5
    theta_h = max(b * math.sqrt(N), brush_height(N, b, sigma, 0.0))  # theta mushroom R_0 until D < R_0
    if sigma < sigma_star:
        print(
            f"{sigma:>14.2e} {d:>7.1f} {'mushroom':>9} {r_f:>8.1f} {1.0:>6.2f} {r_f / (N * b):>8.3f} {1:>12} {theta_h:>13.1f}"
        )
        continue
    h = brush_height(N, b, sigma, v)
    print(
        f"{sigma:>14.2e} {d:>7.1f} {'brush':>9} {h:>8.1f} {h / r_f:>6.2f} {h / (N * b):>8.3f} "
        f"{free_energy_per_chain(N, b, sigma, v):>12.1f} {theta_h:>13.1f}"
    )
print("\nIn the brush h ~ N sigma^(1/3): the height is LINEAR in N (strongly stretched chains), unlike R_F ~ N^(3/5).")
print("Each blob costs ~kT, so the free energy per chain grows as N sigma^(5/6) - the origin of the steric")
print("repulsion between brush-coated surfaces. In a theta solvent h ~ N sigma^(1/2) and the brush is thinner.\n")

# 'Stealth' PEG-5000 layer on a liposome, using the monomer-based convention a = 0.35 nm, N = 114
a, n_eo = 0.35, 114
r_f_peg = flory_radius(n_eo, a, a**3)
print(f"PEG-5000 in water (athermal, monomer size a = {a} nm, N = {n_eo}): R_F = a N^(3/5) = {r_f_peg:.1f} nm")
print(f"{'mol % PEG-lipid':>16} {'sigma [nm^-2]':>14} {'D [nm]':>7} {'regime':>9} {'h [nm]':>7}")
area_per_lipid = 0.65  # nm^2
for mol_pct in (0.5, 1.0, 2.0, 5.0, 10.0):
    sigma = mol_pct / 100.0 / area_per_lipid
    d = sigma**-0.5
    regime = "mushroom" if d > 2 * r_f_peg else ("crossover" if d > r_f_peg else "brush")
    h = max(r_f_peg, brush_height(n_eo, a, sigma, a**3))
    print(f"{mol_pct:>16.1f} {sigma:>14.4f} {d:>7.1f} {regime:>9} {h:>7.1f}")
print("Commercial stealth liposomes use ~5 mol % PEG-5000: just into the brush regime, a ~5-10 nm layer")
print("that keeps proteins and other vesicles away. (Prefactors of order one are omitted throughout.)")
