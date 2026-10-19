"""Elementary Polymer Physics - Week 10 - Example 4: Mooney-Rivlin plot of uniaxial tension data.

Real rubbers in tension are softer than neo-Hookean at moderate stretch. Plotting the reduced stress
    sigma* = sigma_eng / (lambda - 1/lambda^2)    against 1/lambda
gives a straight line sigma* = 2 C_1 + 2 C_2 / lambda (Mooney 1940, Rivlin 1948). A neo-Hookean network
has C_2 = 0. The small-strain modulus is G = 2 (C_1 + C_2); 2 C_1 is often read as the large-strain (phantom-
like) modulus, C_2 as the part from entanglements and suppressed junction fluctuations.
Reading: R&C Section 7.5 (Eq. 7.89, Figure 7.11); Treloar Ch. 10.
"""

import random

from polyphys.rubber import (
    fit_mooney_rivlin,
    mooney_reduced_stress,
    mooney_rivlin_stress,
    mx_from_modulus,
    uniaxial_stress,
)

# Illustrative tension data for a lightly vulcanised natural rubber (C_1 = 0.12, C_2 = 0.08 MPa, 1 % noise)
rng = random.Random(10)
stretches = [1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.3, 2.6, 3.0]
stresses = [mooney_rivlin_stress(lam, 0.12e6, 0.08e6) * (1 + 0.01 * rng.gauss(0, 1)) for lam in stretches]

c1, c2 = fit_mooney_rivlin(stretches, stresses)
print("Illustrative uniaxial tension data and the Mooney plot:")
print(
    f"{'lambda':>7} {'1/lambda':>9} {'sigma_eng [MPa]':>16} {'sigma* [MPa]':>13} {'MR fit [MPa]':>13} {'neo-Hooke G=2C1+2C2':>21}"
)
for lam, s in zip(stretches, stresses):
    print(
        f"{lam:>7.2f} {1 / lam:>9.3f} {s / 1e6:>16.4f} {mooney_reduced_stress(lam, s) / 1e6:>13.4f} "
        f"{mooney_rivlin_stress(lam, c1, c2) / 1e6:>13.4f} {uniaxial_stress(lam, 2 * (c1 + c2)) / 1e6:>21.4f}"
    )
print(f"\nFit: 2 C_1 = {2 * c1 / 1e6:.3f} MPa (intercept at 1/lambda = 0),  2 C_2 = {2 * c2 / 1e6:.3f} MPa (slope)")
print(f"     C_2 / C_1 = {c2 / c1:.2f}  (natural rubber: 0.3-1; swollen rubbers: -> 0)")
print(f"Small-strain shear modulus G = 2 (C_1 + C_2) = {2 * (c1 + c2) / 1e6:.3f} MPa")
rho, T = 0.92, 298.15
mx_small = mx_from_modulus(rho, 2 * (c1 + c2), T)
mx_large = mx_from_modulus(rho, 2 * c1, T)
print(f"Apparent M_x (affine): {mx_small:.0f} g/mol from G, {mx_large:.0f} g/mol from 2 C_1 alone.")
print("\nWhat this means: the neo-Hookean curve with the small-strain G overestimates the stress at lambda = 3")
print("by ~35 %. The Mooney form is an empirical fit in tension only - it fails in compression and does")
print("not predict the upturn at large stretch (Example 6); use it to separate C_1 and C_2, not to extrapolate.")
