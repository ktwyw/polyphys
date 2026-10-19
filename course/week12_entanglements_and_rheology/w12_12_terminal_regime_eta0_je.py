"""Elementary Polymer Physics - Week 12 - Example 12: zero-shear viscosity and steady-state compliance from the terminal regime.

At frequencies below the inverse of the longest relaxation time every liquid obeys
    G''(w) -> eta_0 w,       G'(w) -> A_G w^2 = eta_0^2 J_e^0 w^2,
so eta_0 = lim G''/w and J_e^0 = lim G' / (G'')^2. Both limits must be checked: the local slopes of G' and G''
must have reached 2 and 1, otherwise the estimates are biased.
Data: *illustrative* oscillatory-shear data of a polydisperse PS melt at 160 degC with 2 % noise.
Reading: R&C Section 7.8 (Eq. 7.140-7.144); Ferry Ch. 3; Macosko "Rheology" Section 3.4.
"""

import math
import random

from polyphys.solvers import linear_fit
from polyphys.viscoelasticity import GeneralizedMaxwell

truth = GeneralizedMaxwell([6.0e5, 1.5e5, 7.0e4, 6.0e4, 5.5e4, 3.0e4, 6.0e3], [1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0])
rng = random.Random(3)
omegas = [10 ** (k / 4) for k in range(-12, 9)]  # 0.001 ... 100 rad/s, 4 points per decade
gp = [truth.storage_modulus(w) * (1 + 0.02 * rng.gauss(0, 1)) for w in omegas]
gpp = [truth.loss_modulus(w) * (1 + 0.02 * rng.gauss(0, 1)) for w in omegas]

header = ("w [rad/s]", "G' [Pa]", "G'' [Pa]", "G''/w [Pa s]", "G'/G''^2 [1/Pa]")
print(f"{header[0]:>10} {header[1]:>10} {header[2]:>10} {header[3]:>13} {header[4]:>16}")
for w, a, b in list(zip(omegas, gp, gpp))[::2]:
    print(f"{w:>10.3g} {a:>10.4g} {b:>10.4g} {b / w:>13.4g} {a / b**2:>16.4g}")

print("\nTerminal fits using the lowest-frequency points (power laws fitted on log-log axes):")
header = ("w_max [rad/s]", "n", "slope G'", "slope G''", "eta_0 [Pa s]", "J_e G'/G''^2", "J_e A_G/eta_0^2")
print(f"{header[0]:>14} {header[1]:>3} {header[2]:>9} {header[3]:>10} {header[4]:>13} {header[5]:>13} {header[6]:>16}")
for n in [4, 6, 8, 10, 12]:
    lw = [math.log10(w) for w in omegas[:n]]
    s1, _, _ = linear_fit(lw, [math.log10(g) for g in gp[:n]])
    s2, _, _ = linear_fit(lw, [math.log10(g) for g in gpp[:n]])
    eta0 = sum(b / w for w, b in zip(omegas[:n], gpp[:n])) / n  # mean of G''/w
    je = sum(a / b**2 for a, b in zip(gp[:n], gpp[:n])) / n  # mean of G'/G''^2
    a_g = sum(a / w**2 for w, a in zip(omegas[:n], gp[:n])) / n  # mean of G'/w^2 -> A_G
    print(f"{omegas[n - 1]:>14.3g} {n:>3} {s1:>9.2f} {s2:>10.2f} {eta0:>13.4g} {je:>13.4g} {a_g / eta0**2:>16.4g}")
print(
    f"{'exact (spectrum)':>18} {'':>20} {truth.zero_shear_viscosity:>13.4g} {truth.steady_state_compliance:>13.4g} {truth.steady_state_compliance:>16.4g}"
)
print(
    f"\nTerminal relaxation time tau_w = eta_0 J_e^0 = {truth.terminal_time:.2f} s; terminal regime needs w << 1/tau_max = 0.1 rad/s."
)
print(
    f"G_N^0 J_e^0 = {0.2e6 * truth.steady_state_compliance:.1f} with G_N^0 = 0.2 MPa (monodisperse reptation 1.2, narrow samples 2-3):"
)
print("the small amount of slow (10 s) material in this broad, polydisperse spectrum dominates J_e^0.")
print("\nInterpretation: only points with slopes 2 and 1 (here w < 0.02 rad/s, 50x below the crossover) give the true")
print("limits. Including transition-zone points underestimates eta_0 (-20 % here) and biases J_e^0 = A_G / eta_0^2, in")
print("which the error of eta_0 enters squared; the ratio G'/G''^2 is more forgiving because both moduli deviate")
print("together - but the slopes must still be checked. Time-temperature superposition")
print("(Lab Assignment #3) is the usual way to reach the terminal zone of a high-M melt.")
