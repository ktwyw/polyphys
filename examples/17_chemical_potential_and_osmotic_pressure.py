"""Example 17 - Solvent chemical potential and osmotic pressure in Flory-Huggins theory.

The exchange chemical potential of the solvent, dmu_s/kT = ln(1 - phi) + (1 - 1/N) phi + chi phi^2,
gives the osmotic pressure Pi = -dmu_s / v_s. Expanding the logarithm,
Pi v_s / kT = phi/N + (1/2 - chi) phi^2 + phi^3/3 + ..., i.e. van 't Hoff's law Pi = c R T / M
plus a second virial coefficient A_2 = (1/2 - chi) v_bar^2 / V_1 that vanishes at the theta point.
Here: polystyrene (100 kg/mol) in toluene (good solvent) and in cyclohexane at 34.5 degC (theta).

Reading: R&C Sections 4.4-4.5; Hiemenz & Lodge Sections 7.4-7.5.
"""

from polyphys.constants import celsius
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import (
    osmotic_pressure_fh,
    second_virial_fh,
    site_volume_from_molar_volume,
    solvent_chemical_potential,
    virial_osmotic_pressure,
)

M = 1.0e5  # g/mol
rho_ps = 1.05  # g/cm^3, PS at room temperature (partial specific volume ~ 0.95 mL/g)
v_bar = 1.0 / (rho_ps * 1e3)  # m^3/kg
solvents = {
    # name: (molar volume [cm^3/mol], chi, temperature [K])
    "toluene, 25 degC": (106.3, CHI_PARAMETERS[("PS", "toluene")].chi(298.15), 298.15),
    "cyclohexane, 34.5 degC": (108.7, 0.5, celsius(34.5)),
}

for name, (V1, chi, T) in solvents.items():
    v_s = site_volume_from_molar_volume(V1)  # nm^3
    N = M / rho_ps / V1  # lattice sites per chain: chain molar volume / solvent molar volume
    A2 = second_virial_fh(chi, v_bar, V1 * 1e-6)
    print(f"PS {M:,.0f} g/mol in {name}: chi = {chi:.3f}, v_s = {v_s:.4f} nm^3, N = {N:.0f} sites")
    print(f"  Flory-Huggins A_2 = (1/2 - chi) v_bar^2 / V_1 = {A2:.2e} mol mL/g^2")
    print(
        f"{'c [g/L]':>8} {'phi':>8} {'dmu_s/kT':>11} {'Pi_FH [Pa]':>11} {'van t Hoff':>11} {'virial A2':>11} {'Pi_FH/vtH':>10}"
    )
    for c in (0.5, 1, 2, 5, 10, 20, 50, 100, 200):
        phi = c / (rho_ps * 1e3)
        dmu = solvent_chemical_potential(phi, N, chi)
        pi_fh = osmotic_pressure_fh(phi, N, chi, T, v_s)
        pi_vh = virial_osmotic_pressure(c, M, T)
        pi_v2 = virial_osmotic_pressure(c, M, T, A2)
        print(f"{c:>8} {phi:>8.4f} {dmu:>11.3e} {pi_fh:>11.1f} {pi_vh:>11.1f} {pi_v2:>11.1f} {pi_fh / pi_vh:>10.2f}")
    if A2 > 0:
        c_x = 1.0 / (M * 1e-3 * A2)  # concentration where the A_2 term equals the ideal term
        print(f"  The second-virial term equals the ideal term at c = 1/(M A_2) = {c_x:,.0f} g/L\n")
    else:
        c_x = (3.0 / N) ** 0.5 * rho_ps * 1e3  # phi^3/3 = phi/N
        print(
            f"  A_2 = 0: the first correction is the third virial term phi^3/3, equal to phi/N at c = {c_x:,.0f} g/L\n"
        )

print("What this means: the solvent chemical potential changes by only ~1e-6 kT at 1 g/L, which is why")
print("osmotic pressures of high polymers are tiny (~25 Pa = 2.5 mm of water at 1 g/L of 100 kg/mol).")
print("In the theta solvent Pi follows van 't Hoff up to ~20 g/L, until the three-body phi^3/3 term takes over;")
print("in toluene the A_2 term doubles Pi already at ~20 g/L, so osmometry must extrapolate to c -> 0.")
