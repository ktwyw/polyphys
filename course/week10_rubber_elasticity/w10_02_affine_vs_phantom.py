"""Elementary Polymer Physics - Week 10 - Example 2: affine versus phantom networks.

Affine model (Kuhn, Wall): crosslinks are fixed in the body and move exactly with the macroscopic
deformation, G = nu kT. Phantom model (James & Guth): strands pass through each other and junctions
fluctuate around their mean positions; only the mean positions deform affinely, which reduces the
modulus to G = (1 - 2/f) nu kT for junctions of functionality f. Real networks lie in between: close to
affine at small strain (entanglements suppress junction fluctuations), closer to phantom at large strain.
Reading: R&C Sections 7.1.1-7.1.3 (Eq. 7.27, 7.40); Mark & Erman "Rubberlike Elasticity" Ch. 4.
"""

from polyphys.rubber import affine_modulus, mx_from_modulus, phantom_modulus, strand_density_from_mx

rho, T, mx = 0.92, 298.15, 5000.0  # natural rubber, M_x [g/mol]
nu = strand_density_from_mx(rho, mx)
g_aff = affine_modulus(nu, T)
print(f"Network with M_x = {mx:.0f} g/mol (nu = {nu:.3e} strands/m^3) at {T} K:")
print(f"{'functionality f':>16} {'1 - 2/f':>8} {'G phantom [MPa]':>16} {'G affine [MPa]':>15} {'phantom/affine':>15}")
for f in (3, 4, 6, 8, 12, 24):
    g_ph = phantom_modulus(nu, T, f)
    print(f"{f:>16} {1 - 2 / f:>8.3f} {g_ph / 1e6:>16.3f} {g_aff / 1e6:>15.3f} {g_ph / g_aff:>15.3f}")
print("Sulfur vulcanisation and peroxide crosslinks make tetrafunctional junctions (f = 4): the two models")
print("differ by a factor of two. Junctions of high functionality (e.g. filler particles, star cores) fluctuate")
print("little and the phantom network approaches the affine limit.\n")

# --- inverse problem: what M_x do you infer from a measured modulus?
g_measured = 0.35e6  # Pa, illustrative small-strain shear modulus of a vulcanisate
print(f"Measured G = {g_measured / 1e6:.2f} MPa (illustrative). Inferred molar mass between crosslinks:")
print(f"  affine model           M_x = {mx_from_modulus(rho, g_measured, T):>7.0f} g/mol")
for f in (3, 4, 6):
    print(f"  phantom model, f = {f}   M_x = {mx_from_modulus(rho, g_measured, T, phantom_f=f):>7.0f} g/mol")
print("\nThe choice of model changes the crosslink density you report by up to 3x - always say which one you")
print("used. Swelling (Example 9) and the Mooney-Rivlin C_1, C_2 split (Example 4) help decide between them.")
