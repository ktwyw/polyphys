"""Example 23 - Dilute-solution viscometry: intrinsic viscosity by Huggins and Kraemer extrapolation.

In a capillary (Ubbelohde) viscometer the flow time is proportional to the kinematic viscosity, so
for dilute solutions eta_r = t / t_0. The intrinsic viscosity [eta] = lim (eta_sp / c) is the
volume pervaded per unit mass of polymer. Two linear plots extrapolate to it from the same data:
Huggins  eta_sp / c  = [eta] + k_H [eta]^2 c      (k_H ~ 0.3-0.4 good solvent, ~0.5-0.8 theta)
Kraemer  ln(eta_r)/c = [eta] - k_K [eta]^2 c      (k_H + k_K ~ 1/2 if both are linear)

Reading: Hiemenz & Lodge Section 9.4; R&C Section 8.7.
"""

import math

from polyphys.characterization import (
    end_to_end_from_intrinsic_viscosity,
    fit_huggins,
    fit_kraemer,
    intrinsic_viscosity_double_extrapolation,
    specific_viscosity,
)
from polyphys.polymers import MARK_HOUWINK, POLYMERS

# Illustrative flow times: PS in toluene at 25.00 degC in an Ubbelohde viscometer (density and
# kinetic-energy corrections neglected). Generated with [eta] = 77 mL/g, k_H = 0.35 and a small
# cubic term, then rounded to the 0.01 s resolution of a stopwatch with +-0.03 s timing scatter.
t0 = 95.42  # s, pure toluene
concentrations = [0.0020, 0.0040, 0.0060, 0.0080, 0.0100]  # g/mL
times = [110.94, 128.09, 147.11, 168.02, 190.85]  # s

print("Illustrative Ubbelohde data, PS in toluene, 25 degC (t_0 = 95.42 s)")
print(f"{'c [g/mL]':>9} {'t [s]':>8} {'eta_r':>7} {'eta_sp':>7} {'eta_sp/c [mL/g]':>16} {'ln(eta_r)/c [mL/g]':>19}")
eta_r = []
for c, t in zip(concentrations, times):
    er = t / t0
    eta_r.append(er)
    print(
        f"{c:>9.4f} {t:>8.2f} {er:>7.4f} {specific_viscosity(t, t0):>7.4f} {(er - 1) / c:>16.2f} {math.log(er) / c:>19.2f}"
    )

eta_h, k_h = fit_huggins(concentrations, eta_r)
eta_k, k_k = fit_kraemer(concentrations, eta_r)
eta = intrinsic_viscosity_double_extrapolation(concentrations, eta_r)
print(f"\nHuggins intercept [eta] = {eta_h:.2f} mL/g, k_H = {k_h:.3f}")
print(f"Kraemer intercept [eta] = {eta_k:.2f} mL/g, k_K = {k_k:.3f}")
print(f"Double extrapolation: [eta] = {eta:.2f} mL/g;  k_H + k_K = {k_h + k_k:.3f} (should be ~0.5)")

# single-point estimate (Solomon-Ciuta) at the lowest concentration
c1, er1 = concentrations[0], eta_r[0]
eta_sc = math.sqrt(2.0 * (er1 - 1.0 - math.log(er1))) / c1
print(f"Single-point Solomon-Ciuta estimate at c = {c1} g/mL: [eta] = {eta_sc:.1f} mL/g")

mh = MARK_HOUWINK[("PS", "toluene")]
Mv = mh.molar_mass(eta)
R = end_to_end_from_intrinsic_viscosity(Mv, eta)
R0 = POLYMERS["PS"].end_to_end_distance(Mv)
print(f"\nMark-Houwink (K = {mh.K} mL/g, a = {mh.a}): M_v = {Mv:,.0f} g/mol")
print(
    f"Flory-Fox (Phi = 2.5e23): R = ([eta] M / Phi)^1/3 = {R:.1f} nm vs ideal R_0 = {R0:.1f} nm -> expansion {R / R0:.2f}"
)
print(
    f"Overlap c* ~ 1/[eta] = {1 / eta:.4f} g/mL: the data reach c [eta] = {concentrations[-1] * eta:.2f}, still below overlap."
)

print("\nWhat this means: [eta] is about 77 mL/g, i.e. each gram of polymer pervades 77 mL of solution;")
print("both plots agree to ~0.5 %, and k_H ~ 0.4 is typical of a good solvent (a little above the 0.35 used")
print("to make the data, because of the cubic term: keep eta_r below ~2). Reading M_v from [eta]")
print("requires a Mark-Houwink calibration for the same polymer, solvent and temperature.")
