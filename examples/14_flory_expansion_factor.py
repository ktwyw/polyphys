"""Example 14 - Flory expansion factor alpha near the theta temperature.

Two-parameter theory describes the swelling of a coil by a single variable, the excluded-volume
parameter z = (3/2pi)^(3/2) v sqrt(N) / b^3. Flory's equation alpha^5 - alpha^3 = (134/105) z
interpolates from alpha = 1 (theta, z = 0) to alpha ~ z^(1/5) (good solvent), where
alpha = R / R_0. Near the theta point v = b^3 (1 - theta/T), so z grows with sqrt(M) and with
the distance T - theta: long chains feel the solvent quality more strongly than short ones.

Reading: R&C Sections 3.1.2 and 3.3.1; Yamakawa, Modern Theory of Polymer Solutions (1971).
"""

from polyphys.polymers import CHI_PARAMETERS, POLYMERS
from polyphys.real_chain import excluded_volume, expansion_factor, interpenetration_z

ps = POLYMERS["PS"]
chi_model = CHI_PARAMETERS[("PS", "cyclohexane")]
theta = chi_model.theta_temperature
b = ps.kuhn_length
print(
    f"PS in cyclohexane: chi(T) = {chi_model.A} + {chi_model.B}/T, theta = {theta:.1f} K ({theta - 273.15:.1f} degC)\n"
)

print("Expansion factor versus the excluded-volume parameter z:")
print(f"{'z':>7} {'alpha':>7} {'alpha^5-alpha^3':>16}")
for z in (-0.1, 0.0, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0):
    a = expansion_factor(z)
    print(f"{z:>7.2f} {a:>7.3f} {a**5 - a**3:>16.3f}")
print("For z >> 1, alpha ~ z^(1/5): R ~ N^(1/2) z^(1/5) ~ N^(3/5), the Flory exponent.\n")

masses = (1.0e4, 1.0e5, 1.0e6, 1.0e7)
print("alpha = R/R_0 of PS in cyclohexane versus temperature and molar mass:")
print(f"{'T [degC]':>8} {'chi':>7} {'v/b^3':>7} " + " ".join(f"{'M=' + f'{m:.0e}':>9}" for m in masses))
for t_c in (30.0, 34.5, 36.0, 40.0, 50.0, 70.0, 100.0):
    T = t_c + 273.15
    chi = chi_model.chi(T)
    v = excluded_volume(chi, b)
    row = []
    for M in masses:
        z = interpenetration_z(ps.kuhn_segments(M), b, v)
        try:
            row.append(f"{expansion_factor(z):>9.3f}")
        except ValueError:
            row.append(f"{'collapse':>9}")
    print(f"{t_c:>8.1f} {chi:>7.4f} {v / b**3:>7.3f} " + " ".join(row))

print("\nAt theta (34.5 degC) alpha = 1 for every M. Ten degrees above, a 10 kg/mol chain is barely")
print("swollen (alpha ~ 1.1) while a 10 Mg/mol chain has alpha ~ 2. Below theta the mean-field")
print("Flory equation has no solution: the chain collapses (see Example 13, globule regime).")
print("Note: the lattice v = b^3 (1 - 2 chi) is a crude estimate; experimental z are ~5x smaller.")
