"""Elementary Polymer Physics - Week 10 - Example 9: Flory-Rehner swelling and crosslink density from swelling.

A network in a good solvent swells until the osmotic (mixing) pressure that pulls solvent in is
balanced by the elastic retraction of the stretched strands. Setting the solvent chemical potential to zero:
    ln(1 - phi) + phi + chi phi^2 + V_1 nu (phi^(1/3) - phi/2) = 0
(phi = polymer volume fraction at equilibrium, V_1 = solvent molar volume, nu = strands per volume in mol/m^3).
The inverse is the standard ASTM-style way of measuring crosslink density: weigh a sample dry and swollen.
Reading: R&C Section 7.6 (Eq. 7.100-7.104); Flory & Rehner, J. Chem. Phys. 11, 521 (1943); Hiemenz & Lodge 10.4.
"""

from polyphys.rubber import (
    crosslink_density_from_swelling,
    equilibrium_swelling,
    modulus_from_mx,
    modulus_of_swollen_gel,
)

rho_p, T = 0.92, 298.15  # natural rubber g/cm^3, K
V1 = 106.3e-6  # toluene molar volume [m^3/mol]
chi = 0.39  # NR / toluene
print(f"Natural rubber in toluene (chi = {chi}, V_1 = {V1 * 1e6:.1f} cm^3/mol) at {T} K:")
print(
    f"{'M_x [g/mol]':>12} {'nu [mol/m^3]':>13} {'phi_eq':>7} {'Q = 1/phi':>10} {'G dry [MPa]':>12} {'G swollen [MPa]':>16}"
)
for mx in (2000, 5000, 10000, 20000, 50000):
    nu_mol = rho_p * 1e6 / mx  # mol of strands per m^3
    r = equilibrium_swelling(chi, nu_mol, V1, rho_p)
    g_dry = modulus_from_mx(rho_p, mx, T)
    print(
        f"{mx:>12} {nu_mol:>13.1f} {r.volume_fraction:>7.3f} {r.swelling_ratio:>10.2f} "
        f"{g_dry / 1e6:>12.3f} {modulus_of_swollen_gel(g_dry, r.volume_fraction) / 1e6:>16.3f}"
    )
print("Looser networks swell more (Q ~ M_x^(3/5) for large M_x) and the swollen gel is softer than the dry rubber.\n")

# --- measuring crosslink density from a swelling experiment (illustrative numbers)
m_dry, m_swollen, rho_s = 0.500, 2.350, 0.867  # g, g, toluene density g/cm^3
v_p = m_dry / rho_p
v_s = (m_swollen - m_dry) / rho_s
phi = v_p / (v_p + v_s)
print("Illustrative swelling measurement: a vulcanisate disc in toluene, 72 h at 25 degC")
print(f"  dry mass {m_dry:.3f} g, swollen mass {m_swollen:.3f} g  ->  phi = {phi:.4f}, Q = {1 / phi:.2f}")
print(f"{'assumed chi':>12} {'nu [mol/m^3]':>13} {'M_x [g/mol]':>12} {'G = nu R T [MPa]':>17}")
for c in (0.35, 0.39, 0.43):
    nu = crosslink_density_from_swelling(phi, c, V1)
    mx = rho_p * 1e6 / nu
    print(f"{c:>12.2f} {nu:>13.1f} {mx:>12.0f} {modulus_from_mx(rho_p, mx, T) / 1e6:>17.3f}")
print("\nWhat this means: one weighing gives the crosslink density, but the answer depends strongly on chi")
print("(+-0.04 in chi changes nu by ~20 %) and on the network model (affine phi^(1/3) - phi/2 here). Comparing")
print("swelling with the modulus of Example 1 is the classic consistency check for a vulcanisate.")
