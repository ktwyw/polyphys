"""Example 47 - Interfaces between immiscible polymers: width, tension and compatibilisers.

Between two strongly immiscible polymers the composition changes over a width set by a balance of
chain stretching and contact energy (Helfand-Tagami): w = 2b/sqrt(6 chi), and the interfacial
tension is gamma = (b k T / v) sqrt(chi/6). Because chi is small, polymer interfaces are diffuse
(a few nm) and weak (a few mN/m, compared with 72 mN/m for water/air). Finite chain length broadens
the interface (the ends gain entropy there). A diblock copolymer at the interface lowers gamma;
we estimate how much is needed to cover the interfaces of a blend with micron-size droplets.

Reading: Helfand & Tagami, J. Chem. Phys. 56, 3592 (1972); Broseta et al., Macromolecules 23, 132
(1990); Jones & Richards, "Polymers at Surfaces and Interfaces", Chapter 4.
"""

import math

from polyphys.blends import finite_chain_interfacial_width, interfacial_tension, interfacial_width
from polyphys.constants import K_B, N_A
from polyphys.constants import KELVIN_OFFSET as C
from polyphys.polymers import CHI_PARAMETERS, get_polymer

T = 180 + C
ps, pmma = get_polymer("PS"), get_polymer("PMMA")
v = 0.5 * (ps.monomer_volume + pmma.monomer_volume)  # nm^3, reference volume
b = 0.68  # nm, mean statistical segment length per monomer (PS ~0.67, PMMA ~0.69)

print(f"PS/PMMA at {T - C:.0f} degC: reference volume v = {v:.3f} nm^3, segment length b = {b} nm")
chi = CHI_PARAMETERS[("PS", "PMMA")].chi(T)
w = interfacial_width(chi, b)
gamma = interfacial_tension(chi, b, v, T)
print(f"   chi = {chi:.4f}  ->  width w = {w:.1f} nm,  tension gamma = {gamma * 1e3:.2f} mN/m")
print("   Measured: w ~ 5 nm (neutron reflectivity, Anastasiadis et al. 1990), gamma ~ 1-2 mN/m at 180-200 degC.")

print("\n1) Helfand-Tagami width and tension for a range of chi (b, v and T as above)")
print(f"{'chi':>7} {'w [nm]':>7} {'gamma [mN/m]':>13} {'example':>28}")
pairs = {0.003: "PE/PP-like (weak)", 0.0365: "PS/PMMA", 0.08: "PS/PI", 0.2: "PS/PB-like (strong)"}
for x in (0.001, 0.003, 0.01, 0.0365, 0.08, 0.2):
    print(
        f"{x:>7.4f} {interfacial_width(x, b):>7.1f} {interfacial_tension(x, b, v, T) * 1e3:>13.2f} {pairs.get(x, ''):>28}"
    )

print("\n2) Finite chain length broadens the interface (PS/PMMA, symmetric N)")
print(f"{'N':>7} {'chi N':>7} {'w [nm]':>7} {'w / w_inf':>10}")
for N in (100, 200, 500, 1000, 3000, 10000):
    wn = finite_chain_interfacial_width(chi, b, N)
    print(f"{N:>7} {chi * N:>7.1f} {wn:>7.2f} {wn / w:>10.2f}")
print("   (capillary waves broaden measured profiles further, by roughly another 1-2 nm)")

print("\n3) Compatibiliser: a symmetric PS-b-PMMA diblock adsorbed at the interface")
kT = K_B * T
m_block = 2.0e4  # g/mol, each block 20 kg/mol
rg = ps.radius_of_gyration(m_block)  # nm, a block coil
sigma_sat = 1.0 / (math.pi * rg**2)  # chains/nm^2 when the block coils start to overlap
print(
    f"   block M = {m_block / 1e3:.0f} kg/mol each, block R_g ~ {rg:.1f} nm; coils overlap at Sigma* ~ 1/(pi R_g^2) = {sigma_sat:.4f} /nm^2"
)
print("   Dilute junctions act as a 2D ideal gas: gamma(Sigma) ~ gamma_0 - Sigma k T")
print(f"{'Sigma [1/nm^2]':>14} {'spacing [nm]':>13} {'Sigma / Sigma*':>15} {'gamma [mN/m]':>13}")
for frac in (0.1, 0.25, 0.5, 1.0):
    sigma = frac * sigma_sat
    g = gamma - sigma * 1e18 * kT
    print(f"{sigma:>14.4f} {1 / math.sqrt(sigma):>13.1f} {frac:>15.2f} {g * 1e3:>13.2f}")
print("   Below overlap the reduction is only ~0.1 mN/m: larger drops (observed: gamma falls several-fold)")
print("   come from the stretched copolymer brush beyond Sigma* (Leibler 1988, Noolandi-Hong theory).")

print("\n   Copolymer needed to saturate (Sigma = Sigma*) all interfaces of an 80/20 PS/PMMA blend:")
print(f"{'droplet R [um]':>15} {'area/volume [1/m]':>18} {'copolymer [wt %]':>17}")
phi_d, rho_blend = 0.2, 1.08  # dispersed volume fraction, g/cm^3
for R in (0.2, 0.5, 1.0, 2.0, 5.0):
    a_v = 3 * phi_d / (R * 1e-6)  # interfacial area per unit blend volume [m^2/m^3]
    mass = a_v * sigma_sat * 1e18 / N_A * (2 * m_block)  # g per m^3
    print(f"{R:>15.1f} {a_v:>18.2e} {100 * mass / (rho_blend * 1e6):>17.3f}")

print("\nWhat this means:")
print("  - Polymer-polymer interfaces are a few nm wide - narrower than a coil - with tensions of only 0.3-5 mN/m.")
print("  - Weak tension makes fine dispersions easy to create by mixing; the weak, narrow interface (few")
print("    entanglements across it) makes the blend mechanically poor - hence compatibilisers.")
print("  - Saturating micron-size droplets takes only ~0.1 wt % diblock; in practice 1-5 wt % is added because")
print("    much of it forms micelles in the matrix instead of reaching the interface.")
