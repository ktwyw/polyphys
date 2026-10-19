"""Elementary Polymer Physics - Week 11 - Example 12: intrinsic viscosity from Zimm theory.

A dilute non-draining coil raises the solution viscosity like a hard sphere of size ~R. The Zimm model gives
    [eta] = lim (eta - eta_s) / (eta_s c) = Phi R^3 / M,    Phi = 0.425 N_A (theta; Flory-Fox constant),
so [eta] ~ M^(3 nu - 1): the Mark-Houwink exponent a = 0.5 (theta) and ~0.76 (good solvent). Equivalently
[eta] eta_s M / (N_A kT) is a molecular time, proportional to the Zimm time tau_Z.
Reading: R&C Section 8.5.2 (Eq. 8.70-8.79); Hiemenz & Lodge Section 9.3; Flory & Fox, JACS 73, 1904 (1951).
"""

from polyphys.characterization import end_to_end_from_intrinsic_viscosity, mark_houwink_exponent_from_flory
from polyphys.constants import N_A, kT
from polyphys.dynamics import zimm_intrinsic_viscosity, zimm_time
from polyphys.polymers import MARK_HOUWINK, POLYMERS

ps = POLYMERS["PS"]
theta = MARK_HOUWINK[("PS", "cyclohexane")]  # [eta] = 0.082 M^0.50 mL/g at 34.5 degC
good = MARK_HOUWINK[("PS", "toluene")]  # [eta] = 0.011 M^0.725 mL/g at 25 degC
T, eta_s = theta.temperature, 0.75e-3

print("Theta solvent (cyclohexane, 34.5 degC): Zimm prediction with R_0 = b sqrt(N) versus Mark-Houwink data")
print(
    f"{'M [g/mol]':>10} {'R_0 [nm]':>9} {'[eta] Zimm':>11} {'[eta] MH':>9} {'ratio':>6} {'tau_eta [s]':>12} {'tau_Z [s]':>10} {'tau_eta/tau_Z':>14}"
)
for M in [1e4, 1e5, 1e6, 1e7]:
    R = ps.end_to_end_distance(M)
    eta_z = zimm_intrinsic_viscosity(R, M)  # mL/g
    eta_mh = theta.intrinsic_viscosity(M)
    tau_eta = eta_mh * 1e-3 * eta_s * M * 1e-3 / (N_A * kT(T))  # [eta] in m^3/kg, M in kg/mol
    tau_z = zimm_time(R, eta_s, T)
    print(
        f"{M:>10.0e} {R:>9.1f} {eta_z:>11.2f} {eta_mh:>9.2f} {eta_z / eta_mh:>6.2f} {tau_eta:>12.2e} {tau_z:>10.2e} {tau_eta / tau_z:>14.2f}"
    )
print("([eta] in mL/g.) Zimm theory with the Kuhn-model coil size reproduces the measured theta-solvent [eta]")
print("within ~6 %, and the 'viscometric time' [eta] eta_s M / (N_A kT) is a constant multiple of tau_Z.\n")

print(
    f"Mark-Houwink exponents from a = 3 nu - 1: theta {mark_houwink_exponent_from_flory(0.5):.2f}, "
    f"good solvent {mark_houwink_exponent_from_flory(0.588):.3f}; measured in toluene a = {good.a}"
)
print("\nGood solvent (toluene, 25 degC): coil size from [eta] via Flory-Fox, and the expansion factor alpha = R / R_0")
print(f"{'M [g/mol]':>10} {'[eta] [mL/g]':>13} {'R [nm]':>7} {'R_0 [nm]':>9} {'alpha':>6}")
for M in [1e4, 1e5, 1e6, 1e7]:
    eta_g = good.intrinsic_viscosity(M)
    R = end_to_end_from_intrinsic_viscosity(M, eta_g)  # Phi = 2.5e23 /mol (theta value; slightly smaller when swollen)
    print(
        f"{M:>10.0e} {eta_g:>13.1f} {R:>7.1f} {ps.end_to_end_distance(M):>9.1f} {R / ps.end_to_end_distance(M):>6.2f}"
    )
print("\nInterpretation: [eta] measures the hydrodynamic volume per unit mass, R^3 / M. In a theta solvent it grows")
print("as M^0.5; in a good solvent the coil swells (alpha grows slowly with M) and a approaches 0.76. This is why")
print("one viscometer and a Mark-Houwink table (Lab Assignment #2) give the molar mass of a polymer.")
