"""Example 29 - Crosslink density of a rubber from its modulus and from equilibrium swelling.

Two routine ways to measure the molar mass between crosslinks M_x of a vulcanizate:
(1) the shear modulus, G = rho R T / M_x (affine) or (1 - 2/f) rho R T / M_x (phantom);
(2) equilibrium swelling in a good solvent, where the Flory-Rehner balance
ln(1 - phi) + phi + chi phi^2 + V_1 nu (phi^1/3 - phi/2) = 0 gives the strand density nu from the
polymer volume fraction phi of the swollen gel. They often disagree, and the difference is
informative: trapped entanglements stiffen the dry rubber but hardly restrain swelling.

Reading: R&C Sections 7.5-7.7; Flory & Rehner, J. Chem. Phys. 11, 521 (1943);
Hiemenz & Lodge Section 10.6.
"""

from polyphys.constants import R_GAS
from polyphys.polymers import POLYMERS
from polyphys.rubber import (
    crosslink_density_from_swelling,
    entanglement_contribution,
    equilibrium_swelling,
    modulus_of_swollen_gel,
    mx_from_modulus,
)

T = 298.15
rho_p, rho_s = 0.91, 0.867  # natural rubber and toluene densities [g/cm^3]
V1 = 106.3e-6  # toluene molar volume [m^3/mol]
chi = 0.39  # natural rubber / toluene

# Illustrative swelling measurement: a 1.000 g disc swells to 4.740 g in toluene (after blotting)
m_dry, m_swollen = 1.000, 4.740  # g
v_p = m_dry / rho_p
v_s = (m_swollen - m_dry) / rho_s
phi = v_p / (v_p + v_s)
print(f"Swelling: {m_dry:.3f} g of rubber takes up {m_swollen - m_dry:.3f} g of toluene")
print(f"  volume swelling ratio Q = {1 / phi:.2f}, polymer volume fraction phi = {phi:.4f}")
nu = crosslink_density_from_swelling(phi, chi, V1)  # mol of strands per m^3 of dry rubber
mx_swell = rho_p * 1e3 / nu * 1e3
print(f"  Flory-Rehner (chi = {chi}): nu = {nu:.1f} mol/m^3  ->  M_x = rho / nu = {mx_swell:,.0f} g/mol\n")

print("Sensitivity to chi (the least certain input):")
print(f"{'chi':>6} {'nu [mol/m^3]':>13} {'M_x [g/mol]':>12}")
for c in (0.34, 0.37, 0.39, 0.42, 0.45):
    n = crosslink_density_from_swelling(phi, c, V1)
    print(f"{c:>6.2f} {n:>13.1f} {rho_p * 1e6 / n:>12,.0f}")
print("A change of 0.05 in chi shifts M_x by 20-40 %: swelling gives relative crosslink densities reliably,")
print("absolute ones only as well as chi is known.\n")

# Illustrative tensile measurement on the dry rubber (small-strain shear modulus)
G = 0.55e6  # Pa
mx_aff = mx_from_modulus(rho_p, G, T)
mx_ph = mx_from_modulus(rho_p, G, T, phantom_f=4)
print(f"Modulus: G = {G / 1e6:.2f} MPa (E = {3 * G / 1e6:.2f} MPa)")
print(f"  affine  M_x = rho R T / G         = {mx_aff:>7,.0f} g/mol")
print(f"  phantom M_x = (1 - 2/f) rho R T / G = {mx_ph:>7,.0f} g/mol (f = 4)")

Me = POLYMERS["PI"].entanglement_mass
G_chem_ph = 0.5 * rho_p * 1e3 * R_GAS * T / (mx_swell * 1e-3)
G_ent = entanglement_contribution(rho_p, Me, T)
print("\nReconciling the two: G ~ G_chemical (phantom, from swelling) + G_entanglements ((4/5) rho R T / M_e)")
print(
    f"  G_chem = {G_chem_ph / 1e6:.3f} MPa + G_ent(M_e = {Me:.0f}) = {G_ent / 1e6:.3f} MPa -> {(G_chem_ph + G_ent) / 1e6:.3f} MPa"
    f" vs measured {G / 1e6:.2f} MPa"
)

check = equilibrium_swelling(chi, nu, V1, density=rho_p)
print(
    f"\nConsistency check: Flory-Rehner forward with nu = {nu:.1f} mol/m^3 gives phi = {check.volume_fraction:.4f}, M_x = {check.Mx:,.0f}"
)
print(
    f"Shear modulus of the swollen gel (affine estimate): G phi^(1/3) = {modulus_of_swollen_gel(G, phi) / 1e6:.3f} MPa"
)

print("\nWhat this means: read naively, the modulus implies 1.5x (affine) to 3x (phantom) more elastic strands")
print("than swelling does. Trapped entanglements (one per ~6400 g/mol in natural rubber) account for the")
print("difference: they act as extra crosslinks in the dry rubber but slip apart as the gel swells.")
print("A swelling M_x of ~6000 g/mol corresponds to a lightly vulcanised (soft) rubber; tyre treads are 2-3x tighter.")
