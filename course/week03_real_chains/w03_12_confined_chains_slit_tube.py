"""Elementary Polymer Physics - Week 3 - Example 12: chains confined in a slit or a tube (de Gennes blobs).

A chain squeezed into a tube or slit of width D (b << D << R_F) breaks into confinement blobs of
size D, each holding g = (D/b)^(1/nu) monomers. The blobs line up (tube: 1D) or form a 2D
self-avoiding walk (slit), giving
    tube:  R_par = (N/g) D = N b (b/D)^(2/3)          slit:  R_par = D (N/g)^(3/4) = b N^(3/4) (b/D)^(1/4)
for good-solvent chains (nu = 3/5), and a confinement free energy of ~ k_B T per blob,
F/kT ~ N (b/D)^(5/3). Ideal chains are not extended at all, but pay F/kT ~ N b^2 / D^2.
Reading: de Gennes, Scaling Concepts, Section I.5; R&C Chapter 3 (blobs); Reisner et al., Rep. Prog. Phys. 75, 106601 (2012).
"""

import math

from polyphys.real_chain import flory_radius

N, b, v = 1000, 1.0, 1.0  # athermal chain, lengths in nm
r_f = flory_radius(N, b, v)
r_0 = b * math.sqrt(N)
print(f"Athermal chain N = {N}, b = {b} nm: R_F = {r_f:.1f} nm (free), R_0 = {r_0:.1f} nm (ideal)\n")
print(
    f"{'D [nm]':>7} {'g':>7} {'blobs':>7} {'tube R_par':>11} {'slit R_par':>11} {'F/kT (real)':>12} "
    f"{'F/kT ideal slit':>16} {'F/kT ideal tube':>16}"
)
for d in (2.0, 5.0, 10.0, 20.0, 40.0, r_f):
    g = (d / b) ** (5 / 3)
    blobs = N / g
    tube = N * b * (b / d) ** (2 / 3)
    slit = b * N**0.75 * (b / d) ** 0.25
    # ideal chain between hard walls: ground-state eigenvalues (b^2/6)(pi/D)^2 and (b^2/6)(2 x 2.405/D)^2 per monomer
    f_slit = N * b**2 / 6 * (math.pi / d) ** 2
    f_tube = N * b**2 / 6 * (2 * 2.405 / d) ** 2
    print(
        f"{d:>7.1f} {g:>7.1f} {blobs:>7.1f} {tube:>11.1f} {slit:>11.1f} {blobs:>12.1f} {f_slit:>16.1f} {f_tube:>16.1f}"
    )
print("\nAt D = R_F the chain holds one blob and is unperturbed; narrower channels stretch it LINEARLY in N")
print("(tube) - this is how single DNA molecules are linearised for optical mapping. The scaling formulas")
print("hold for b << D << R_F; real chains in narrow pores pay a large free energy, which is why")
print("polymers are excluded from small pores (the principle behind size-exclusion chromatography).\n")

# lambda-phage DNA in nanochannels, de Gennes regime with DNA parameters (l_p = 50 nm, effective width w)
L, lp, w = 16_490.0, 50.0, 5.0  # contour length, persistence length, effective width [nm] (moderate salt)
r_f_dna = (lp * w) ** 0.2 * L**0.6  # Flory size of a semiflexible chain, R_F ~ (l_p w)^(1/5) L^(3/5)
print(f"lambda DNA: L = {L / 1000:.1f} um, l_p = {lp:.0f} nm, w = {w:.0f} nm; free coil R_F ~ {r_f_dna:.0f} nm")
print(f"{'channel D [nm]':>15} {'R_par [um]':>11} {'R_par / L':>10}   regime")
for d in (100.0, 150.0, 200.0, 300.0, 500.0):
    r_par = L * (w * lp / d**2) ** (1 / 3)
    regime = "de Gennes (l_p < D < R_F)" if lp < d < r_f_dna else "outside the blob regime"
    print(f"{d:>15.0f} {r_par / 1000:>11.2f} {r_par / L:>10.3f}   {regime}")
print("Nanochannel experiments find ~30-40 % extension in 100 nm channels, as predicted. Below D ~ l_p")
print("the chain enters the Odijk regime (deflection segments), where extension approaches L.")
