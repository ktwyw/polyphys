"""Elementary Polymer Physics - Week 5 - Example 11: solvent chemical potential and osmotic pressure from Flory-Huggins.

The exchange chemical potential of the solvent follows from f(phi):
    dmu_s / kT = ln(1 - phi) + (1 - 1/N) phi + chi phi^2,
and the osmotic pressure is Pi = -dmu_s / v_s (v_s = solvent molecular volume). Expanding the logarithm,
    Pi v_s / kT = phi / N + (1/2 - chi) phi^2 + phi^3 / 3 + ...
The first term is van 't Hoff's law (ideal gas of chains), the second the excluded-volume (virial)
term: positive in a good solvent, zero at theta, negative in a poor solvent. Above chi_c the curve
dmu_s(phi) develops a van der Waals loop - the signature of phase separation.
Reading: R&C Section 4.3 and Chapter 5; Hiemenz & Lodge Chapter 7.
"""

from polyphys.constants import K_B
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import FloryHuggins, critical_point, site_volume_from_molar_volume

M, v_bar = 1.0e5, 0.93  # PS molar mass [g/mol] and partial specific volume [cm3/g]
SOLVENTS = {  # name: (molar volume [cm3/mol], chi, T [K])
    "toluene 25C": (106.8, CHI_PARAMETERS[("PS", "toluene")].A, 298.15),
    "cyclohexane 34.5C": (108.7, 0.5, 307.65),
    "cyclohexane 45C": (108.7, CHI_PARAMETERS[("PS", "cyclohexane")].chi(318.15), 318.15),
}
print(f"PS, M = {M / 1e3:.0f} kg/mol: osmotic pressure Pi [Pa] from Flory-Huggins")
print(f"{'phi':>6} {'c [g/L]':>8} {'van t Hoff':>11}" + "".join(f"{name:>19}" for name in SOLVENTS))
for phi in (0.001, 0.003, 0.01, 0.03, 0.1, 0.2):
    c = phi / v_bar * 1000.0  # g/L
    row = ""
    for v1, chi, T in SOLVENTS.values():
        N = M * v_bar / v1
        row += f"{FloryHuggins(N, chi).osmotic_pressure(phi, T, site_volume_from_molar_volume(v1)):>19.1f}"
    v1, _, T = SOLVENTS["toluene 25C"]
    ideal = K_B * T * phi / ((M * v_bar / v1) * site_volume_from_molar_volume(v1) * 1e-27)
    print(f"{phi:>6.3f} {c:>8.1f} {ideal:>11.1f}" + row)
print("At c ~ 1 g/L all three agree with van 't Hoff (~30 Pa, a 3 mm column of solvent; the ideal value is")
print("evaluated at 25 degC). At 100-200 g/L the good solvent gives 10-25x the ideal pressure: interactions,")
print("not chain counting, dominate. Even at theta the phi^3 term makes Pi exceed the ideal value.\n")

# accuracy of the virial expansion (toluene)
v1, chi, T = SOLVENTS["toluene 25C"]
N, vs = M * v_bar / v1, site_volume_from_molar_volume(v1)
print(f"Virial expansion vs full Flory-Huggins (toluene, chi = {chi})")
print(f"{'phi':>6} {'Pi exact [Pa]':>14} {'2 terms':>9} {'3 terms':>9}")
for phi in (0.01, 0.05, 0.1, 0.2, 0.3):
    exact = FloryHuggins(N, chi).osmotic_pressure(phi, T, vs)
    pref = K_B * T / (vs * 1e-27)
    two = pref * (phi / N + (0.5 - chi) * phi**2)
    three = two + pref * phi**3 / 3
    print(f"{phi:>6.2f} {exact:>14.1f} {two:>9.1f} {three:>9.1f}")
print("Two terms suffice for dilute solutions (the regime of osmometry, Week 6).\n")

# van der Waals loop in the solvent chemical potential above chi_c
N = 100
chi_c = critical_point(N)[1]
print(f"Solvent chemical potential dmu_s/kT for N = {N} (chi_c = {chi_c:.3f})")
print(f"{'phi':>6} {'chi = 0.55':>12} {'chi = 0.70':>12}")
for phi in (0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4):
    print(
        f"{phi:>6.2f} {FloryHuggins(N, 0.55).solvent_chemical_potential(phi):>12.5f}"
        f" {FloryHuggins(N, 0.70).solvent_chemical_potential(phi):>12.5f}"
    )
print("Below chi_c, dmu_s decreases monotonically (osmotic pressure rises with phi). At chi = 0.7 it")
print("rises between phi = 0.027 and 0.27 (the spinodal): d Pi / d phi < 0 there, the solution is unstable.")
