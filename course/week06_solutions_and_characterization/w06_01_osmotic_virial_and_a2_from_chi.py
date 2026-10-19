"""Elementary Polymer Physics - Week 6 - Example 1: the virial expansion of the osmotic pressure and A_2 from chi.

In dilute solution Pi = R T c (1/M + A_2 c + A_3 c^2 + ...), with c in mass per volume. The first term
counts chains (van 't Hoff); the second virial coefficient A_2 measures the pair interaction between
coils. Expanding the Flory-Huggins osmotic pressure gives A_2 = (1/2 - chi) v_bar^2 / V_1, positive in a
good solvent, zero at theta and negative below it. The ratio A_2 M c of the second to the first term
tells when a solution stops being "ideal": at c ~ 1/(A_2 M), close to the overlap concentration.
Reading: R&C Chapter 5; Hiemenz & Lodge Chapter 7.
"""

from polyphys.constants import KELVIN_OFFSET
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import second_virial_fh, virial_osmotic_pressure

v_bar = 0.93e-3  # PS partial specific volume [m3/kg]
cases = [  # label, chi, solvent molar volume [m3/mol], T [K]
    ("toluene, 25 degC", CHI_PARAMETERS[("PS", "toluene")].chi(298.15), 106.8e-6, 298.15),
    ("cyclohexane, 45 degC", CHI_PARAMETERS[("PS", "cyclohexane")].chi(318.15), 108.7e-6, 318.15),
    ("cyclohexane, 34.5 degC", 0.5, 108.7e-6, 307.65),
    ("cyclohexane, 25 degC", CHI_PARAMETERS[("PS", "cyclohexane")].chi(298.15), 108.7e-6, 298.15),
]
print("Second virial coefficient of polystyrene from Flory-Huggins: A_2 = (1/2 - chi) v_bar^2 / V_1")
print(f"{'solvent':<24} {'chi':>6} {'A_2 [mol mL/g^2]':>17} {'1/(A_2 M) for 100 kg/mol':>25}")
for label, chi, v1, _T in cases:
    a2 = second_virial_fh(chi, v_bar, v1)
    crossover = f"{1e3 / (a2 * 1e5):.0f} g/L" if a2 > 0 else "-"
    print(f"{label:<24} {chi:>6.3f} {a2:>17.2e} {crossover:>25}")
print("(1 mol m^3/kg^2 = 1 mol mL/g^2.) Measured A_2 for PS/toluene is 4-6e-4 mol mL/g^2 at 100 kg/mol,")
print("in line with the estimate; real A_2 also decreases slowly with M (~M^-0.2), which mean-field FH misses.\n")

M = 1.0e5
T = 298.15
a2_good = second_virial_fh(cases[0][1], v_bar, cases[0][2])
a2_poor = second_virial_fh(cases[3][1], v_bar, cases[3][2])
print(f"Osmotic pressure of PS, M = {M / 1e3:.0f} kg/mol, at {T - KELVIN_OFFSET:.0f} degC")
print(f"{'c [g/L]':>8} {'ideal [Pa]':>11} {'toluene [Pa]':>13} {'cyclohex. 25C [Pa]':>19} {'A_2 M c (tol.)':>15}")
for c in (0.5, 1, 2, 5, 10, 20, 40):
    ideal = virial_osmotic_pressure(c, M, T)
    good = virial_osmotic_pressure(c, M, T, A2=a2_good)
    poor = virial_osmotic_pressure(c, M, T, A2=a2_poor)
    print(f"{c:>8.1f} {ideal:>11.1f} {good:>13.1f} {poor:>19.1f} {a2_good * M * c / 1e3:>15.2f}")
print("Below ~2 g/L the correction is < 10 %: this is the range used to extrapolate to 1/M_n (Example 2).")
print("By 20 g/L the good-solvent pressure is double the ideal one - the coils are starting to overlap.")
