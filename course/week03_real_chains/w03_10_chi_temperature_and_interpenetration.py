"""Elementary Polymer Physics - Week 3 - Example 10: chi(T), the second virial coefficient and coil interpenetration.

The interaction parameter is usually written chi = A + B/T: B > 0 (an enthalpic penalty) gives an
upper critical solution temperature and a theta temperature Theta = B / (1/2 - A). Flory-Huggins
predicts the second virial coefficient A_2 = (1/2 - chi) vbar^2 / V_1, which vanishes at Theta.
The interpenetration function Psi = A_2 M^2 / (4 pi^(3/2) N_A R_g^3) asks how 'hard' two coils are:
0 at theta, and a universal ~0.24 for long chains in good solvents. Mean-field theory misses this.
Reading: R&C Sections 4.2 and 5.3; Hiemenz & Lodge Sections 7.3-7.4; Yamakawa, Chapter 4.
"""

import math

from polyphys.constants import N_A
from polyphys.polymers import CHI_PARAMETERS, POLYMERS
from polyphys.real_chain import excluded_volume, expansion_factor, interpenetration_z

ps = POLYMERS["PS"]
model = CHI_PARAMETERS[("PS", "cyclohexane")]
vbar, v1 = 0.93, 108.7  # partial specific volume of PS [cm^3/g], molar volume of cyclohexane [cm^3/mol]
theta = model.theta_temperature
print(f"PS / cyclohexane: chi = {model.A} + {model.B}/T  ->  entropic part {model.A}, enthalpic part {model.B}/T")
print(f"Theta = B / (1/2 - A) = {theta:.1f} K ({theta - 273.15:.1f} degC; measured 34.5 degC)\n")

print(
    f"{'T [degC]':>8} {'chi':>7} {'chi_H':>6} {'quality':>8} {'A_2 [mol cm^3/g^2]':>19}"
    + "".join(f" {'alpha_g':>8} {'Psi':>6}" for _ in (1, 2))
    + "   (M = 1e5 | M = 1e6)"
)
for t_c in (20.0, 30.0, 34.5, 40.0, 45.0, 55.0, 70.0):
    t = t_c + 273.15
    chi = model.chi(t)
    a2 = (0.5 - chi) * vbar**2 / v1
    quality = "theta" if abs(chi - 0.5) < 1e-3 else ("good" if chi < 0.5 else "poor")
    row = f"{t_c:>8.1f} {chi:>7.4f} {model.B / t:>6.3f} {quality:>8} {a2:>19.2e}"
    for m in (1.0e5, 1.0e6):
        v = excluded_volume(chi, ps.kuhn_length)
        if v < 0:
            row += f" {'-':>8} {'-':>6}"
            continue
        alpha = expansion_factor(interpenetration_z(ps.kuhn_segments(m), ps.kuhn_length, v))
        rg_cm = ps.radius_of_gyration(m) * alpha * 1e-7  # nm -> cm (alpha used for R_g as well as R)
        psi = a2 * m**2 / (4 * math.pi**1.5 * N_A * rg_cm**3)
        row += f" {alpha:>8.3f} {psi:>6.3f}"
    print(row)

print("\nBelow Theta A_2 < 0: coils attract and the solution phase-separates (UCST behaviour).")
print("Above Theta, Flory-Huggins A_2 is independent of M, so Psi = A_2 M^2 / R_g^3 keeps growing with M")
print("(Psi ~ z / alpha^3) and overshoots the universal good-solvent value Psi* ~ 0.24 for M = 1e6")
print("already at 55 degC. Real coils cannot interpenetrate more than hard spheres would allow:")
print("measured A_2 falls as M^(-0.2) in good solvents. Mean-field chi theory treats the solution as")
print("uniform, which a dilute solution of isolated coils is not - the motivation for the blob theory of Week 6.")
