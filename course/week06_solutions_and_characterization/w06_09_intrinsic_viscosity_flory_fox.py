"""Elementary Polymer Physics - Week 6 - Example 9: intrinsic viscosity and the Flory-Fox equation.

A dissolved coil behaves like an Einstein sphere that drags its solvent along: [eta] = 2.5 N_A V_h / M,
with V_h the hydrodynamic volume. Since V_h ~ R^3, Flory and Fox wrote
    [eta] = Phi <R^2>^(3/2) / M,   Phi ~ 2.5e23 mol^-1 (R in cm, [eta] in mL/g),
so [eta] measures coil size per mass: ~M^(1/2) at theta, ~M^0.76 in a good solvent. The ratio
alpha_eta^3 = [eta] / [eta]_theta measures the swelling of the coil by the good solvent.
Reading: R&C Chapter 8; Hiemenz & Lodge Chapter 9; Flory & Fox, JACS 73, 1904 (1951).
"""

import math

from polyphys.characterization import (
    FLORY_FOX_CONSTANT,
    end_to_end_from_intrinsic_viscosity,
    flory_fox,
    hydrodynamic_volume,
)
from polyphys.constants import N_A
from polyphys.polymers import MARK_HOUWINK, POLYMERS

ps = POLYMERS["PS"]
mh_theta = MARK_HOUWINK[("PS", "cyclohexane")]
mh_good = MARK_HOUWINK[("PS", "toluene")]
print(
    f"PS: R_0^2 / M = {ps.mean_square_end_to_end(1.0) * 1e2:.3f} A^2 mol/g (from b = {ps.kuhn_length} nm,"
    f" M_K = {ps.kuhn_mass:.0f} g/mol);  Phi = {FLORY_FOX_CONSTANT:.2e} 1/mol\n"
)

print(
    "Theta solvent (cyclohexane, 34.5 degC): Flory-Fox prediction vs Mark-Houwink K = "
    f"{mh_theta.K} mL/g, a = {mh_theta.a}"
)
print(f"{'M [kg/mol]':>10} {'R_0 [nm]':>9} {'[eta] Flory-Fox':>16} {'[eta] MH':>9} {'Phi from MH':>12}")
for M in (1e4, 1e5, 1e6, 1e7):
    r0 = ps.end_to_end_distance(M)
    ff, mh = flory_fox(M, r0), mh_theta.intrinsic_viscosity(M)
    phi_exp = mh * M / (r0 * 1e-7) ** 3
    print(f"{M / 1e3:>10.0f} {r0:>9.1f} {ff:>16.1f} {mh:>9.1f} {phi_exp:>12.2e}")
phi_mh = mh_theta.intrinsic_viscosity(1e5) * 1e5 / (ps.end_to_end_distance(1e5) * 1e-7) ** 3
print(f"The measured theta-solvent [eta] implies Phi = {phi_mh:.2e}, between Flory's 2.5e23 and Zimm theory (2.84e23);")
print("[eta] in mL/g is roughly the volume each gram of coils pervades - tens of mL per gram of polymer.\n")

print("Good solvent (toluene, 25 degC): coil expansion from viscosity")
print(
    f"{'M [kg/mol]':>10} {'[eta] tol.':>11} {'[eta] theta':>12} {'alpha_eta':>10} {'R from FF [nm]':>15}"
    f" {'V_h [nm^3]':>11} {'R_eta [nm]':>11}"
)
for M in (1e4, 1e5, 1e6, 1e7):
    eta_g, eta_t = mh_good.intrinsic_viscosity(M), mh_theta.intrinsic_viscosity(M)
    alpha = (eta_g / eta_t) ** (1 / 3)
    r = end_to_end_from_intrinsic_viscosity(M, eta_g)
    vh = hydrodynamic_volume(eta_g, M)
    r_eta = (3 * vh / (4 * math.pi)) ** (1 / 3)
    print(f"{M / 1e3:>10.0f} {eta_g:>11.1f} {eta_t:>12.1f} {alpha:>10.2f} {r:>15.1f} {vh:>11.3g} {r_eta:>11.1f}")
print("alpha_eta grows slowly with M (as M^0.075 here): long chains feel the good solvent more.")
print("Near 10 kg/mol alpha -> 1 and below 7.5 kg/mol the two Mark-Houwink laws even cross - they are fits")
print("valid only over the molar-mass range where they were measured. The viscosity radius R_eta is within")
print("~20 % of R_h (Example 8).")
print(f"(Check: [eta] = 2.5 N_A V_h / M -> {2.5 * N_A * hydrodynamic_volume(44.6, 1e5) * 1e-21 / 1e5:.1f} mL/g)")
