"""Elementary Polymer Physics - Week 3 - Example 5: the expansion factor alpha versus the excluded-volume parameter z.

In the two-parameter theory the coil expansion alpha = R / R_0 depends on N, b and v only through
z = (3 / 2 pi)^(3/2) v N^(1/2) / b^3. Perturbation theory gives alpha^2 = 1 + (4/3) z for z << 1;
the modified Flory equation alpha^5 - alpha^3 = (134/105) z interpolates to the swollen limit
alpha ~ z^(1/5). We tabulate alpha(z), then compute z and alpha for polystyrene in cyclohexane
heated above its theta temperature.
Reading: R&C Section 3.3; Yamakawa, Modern Theory of Polymer Solutions, Chapter 3; Hiemenz & Lodge Section 7.4.
"""

import math

from polyphys.polymers import CHI_PARAMETERS, POLYMERS
from polyphys.real_chain import excluded_volume, expansion_factor, interpenetration_z

print(f"{'z':>7} {'alpha (134/105)':>16} {'alpha (Flory 4/3)':>18} {'perturbation':>13} {'(134 z/105)^(1/5)':>18}")
for z in (0.0, 0.01, 0.05, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 1000.0):
    a_mod = expansion_factor(z)
    a_fl = expansion_factor(z, prefactor=4.0 / 3.0)
    a_pt = math.sqrt(1 + 4.0 / 3.0 * z)
    a_inf = f"{(134.0 / 105.0 * z) ** 0.2:.4f}" if z >= 1 else "-"  # asymptote, meaningful for z >> 1
    print(f"{z:>7g} {a_mod:>16.4f} {a_fl:>18.4f} {a_pt:>13.4f} {a_inf:>18}")
print("\nFirst-order perturbation theory is only good for z < ~0.1; the closed form alpha^5 - alpha^3 ~ z")
print("captures the crossover to alpha ~ z^(1/5), i.e. R ~ N^(1/2) N^(1/10) = N^(3/5).\n")

ps = POLYMERS["PS"]
chi_model = CHI_PARAMETERS[("PS", "cyclohexane")]
theta = chi_model.theta_temperature
print(
    f"Polystyrene in cyclohexane, chi = {chi_model.A} + {chi_model.B}/T, theta = {theta:.1f} K = {theta - 273.15:.1f} degC"
)
print(
    f"{'T [degC]':>8} {'chi':>7} {'v/b^3':>7}"
    + "".join(f" {'z, M=' + f'{m:.0e}':>10} {'alpha':>6}" for m in (1e5, 1e6, 1e7))
)
for t_c in (34.5, 40.0, 45.0, 55.0, 70.0):
    t = t_c + 273.15
    chi = chi_model.chi(t)
    v = excluded_volume(chi, ps.kuhn_length)
    row = f"{t_c:>8.1f} {chi:>7.4f} {v / ps.kuhn_length**3:>7.4f}"
    for m in (1e5, 1e6, 1e7):
        z = interpenetration_z(ps.kuhn_segments(m), ps.kuhn_length, v)
        row += f" {z:>10.3f} {expansion_factor(z):>6.3f}"
    print(row)
print("\nAt fixed temperature alpha grows with M (z ~ M^(1/2)): the exponent nu drifts from 1/2 toward 3/5.")
print("z combines temperature and chain length, so data for different M and T collapse onto one alpha(z).")
