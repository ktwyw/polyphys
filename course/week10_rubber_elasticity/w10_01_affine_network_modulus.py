"""Elementary Polymer Physics - Week 10 - Example 1: shear modulus of an affine network, G = rho R T / M_x.

Each network strand is an entropic spring (Week 4) storing about kT when the sample is deformed, so the
modulus is an energy density: G = nu k_B T = rho R T / M_x, with nu the number of elastically active
strands per volume and M_x their molar mass. Steel stores bond energies of ~1 eV per atomic volume,
which is why it is ~10^5 times stiffer; a dilute gel has very few strands per volume and is softer still.
Reading: R&C Sections 7.1-7.2 (Eq. 7.27); Treloar "The Physics of Rubber Elasticity" Ch. 4.
"""

from polyphys.constants import K_B
from polyphys.rubber import affine_modulus, modulus_from_mx, strand_density_from_mx, youngs_modulus

rho_nr, T = 0.92, 298.15  # natural rubber density [g/cm^3], room temperature
print(f"Natural rubber network (rho = {rho_nr} g/cm^3) at T = {T} K:")
print(
    f"{'M_x [g/mol]':>12} {'nu [1/m^3]':>12} {'nu [mol/m^3]':>13} {'G [MPa]':>9} {'E = 3G [MPa]':>13} {'mesh nu^-1/3 [nm]':>18}"
)
for mx in (1000, 2000, 5000, 10000, 20000, 50000):
    nu = strand_density_from_mx(rho_nr, mx)
    g = modulus_from_mx(rho_nr, mx, T)
    print(
        f"{mx:>12} {nu:>12.3e} {nu / 6.022e23:>13.1f} {g / 1e6:>9.3f} {youngs_modulus(g) / 1e6:>13.2f} {nu ** (-1 / 3) * 1e9:>18.2f}"
    )
print("A rubber band (M_x ~ 5-10 kg/mol) has G ~ 0.2-0.5 MPa: one strand of a few nm stores about kT.\n")

# --- three very different solids
print("Why rubber, steel and a gel differ by seven orders of magnitude:")
print(f"{'material':<34} {'energy per unit':>16} {'volume per unit':>16} {'G estimate':>12} {'G measured':>12}")
g_rubber = modulus_from_mx(rho_nr, 7000, T)
print(
    f"{'natural rubber (M_x = 7 kg/mol)':<34} {'kT = 4.1e-21 J':>16} {f'{7000 / (rho_nr * 602.2):.1f} nm^3':>16} {g_rubber:>10.2e} Pa {'~0.3 MPa':>12}"
)
e_bond, v_atom = 1.6e-19, (0.25e-9) ** 3  # ~1 eV per metallic bond, atomic volume
print(f"{'steel (metallic bonds)':<34} {'~1 eV':>16} {'(0.25 nm)^3':>16} {e_bond / v_atom:>10.2e} Pa {'79 GPa':>12}")
# gelatin-like gel: 5 wt% polymer, strands of 50 kg/mol -> c R T / M_x
c, mx_gel = 50.0, 50000.0  # kg/m^3, g/mol
nu_gel = c / (mx_gel * 1e-3) * 6.022e23
g_gel = affine_modulus(nu_gel, T)
print(
    f"{'hydrogel (50 g/L, M_x = 50 kg/mol)':<34} {'kT':>16} {f'{1e27 / nu_gel:.0f} nm^3':>16} {g_gel:>10.2e} Pa {'~1-10 kPa':>12}"
)
print(f"\nkT at {T} K = {K_B * T:.2e} J. The modulus is an energy density: a rubber stores kT per strand volume,")
print("steel stores bond energies per atom. A gel is soft because its strands are both long and diluted by solvent:")
print("G = c R T / M_x with the polymer concentration c instead of the melt density.")
