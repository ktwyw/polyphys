"""Example 31 - Rouse versus Zimm dynamics of a chain in dilute solution.

In the Rouse model each Kuhn monomer feels its own Stokes friction zeta ~ 3 pi eta_s b, so the chain
friction is N zeta: D ~ N^-1 and tau_R ~ zeta N^2 b^2 / kT. In a real dilute solution the solvent
inside the coil moves with it (hydrodynamic interaction), and the coil behaves like a sphere of
size R: the Zimm model gives D ~ kT / (eta_s R) ~ N^-nu and tau_Z ~ eta_s R^3 / kT ~ N^(3 nu).
Zimm wins in dilute solution; Rouse describes unentangled melts, where hydrodynamics is screened.

Reading: R&C Sections 8.2-8.4; Doi & Edwards, "The Theory of Polymer Dynamics", Chapter 4.
"""

import math

from polyphys._solvers import linear_fit
from polyphys.characterization import stokes_einstein_radius
from polyphys.constants import celsius
from polyphys.dynamics import (
    Rouse,
    monomer_friction_from_viscosity,
    zimm_diffusion,
    zimm_intrinsic_viscosity,
    zimm_time,
)
from polyphys.polymers import MARK_HOUWINK, POLYMERS

ps = POLYMERS["PS"]
b = ps.kuhn_length
cases = {
    # name: (eta_s [Pa s], T [K], nu, end-to-end R(M) [nm], Zimm D prefactor)
    "theta (cyclohexane, 34.5 C)": (0.76e-3, celsius(34.5), 0.5, ps.end_to_end_distance, 0.196),
    # good solvent: R = 2.51 R_g with R_g = 0.0123 M^0.594 nm (typical light-scattering data)
    "good (toluene, 25 C)": (0.552e-3, 298.15, 0.588, lambda m: 2.51 * 0.0123 * m**0.594, 0.203),
}
masses = [1e4, 1e5, 1e6, 1e7]

for name, (eta_s, T, nu, R_of, pref) in cases.items():
    zeta = monomer_friction_from_viscosity(eta_s, b)
    print(
        f"PS in a {name} solvent: eta_s = {eta_s * 1e3:.3f} mPa s, Kuhn friction zeta = 3 pi eta_s b = {zeta:.2e} kg/s"
    )
    print(
        f"{'M [g/mol]':>10} {'N':>7} {'R [nm]':>7} {'D_Rouse':>10} {'D_Zimm':>10} {'R_h [nm]':>9} "
        f"{'tau_R [s]':>10} {'tau_Z [s]':>10} {'tau_R/tau_Z':>12}"
    )
    logs = {"N": [], "DR": [], "DZ": [], "tR": [], "tZ": []}
    for M in masses:
        N = ps.kuhn_segments(M)
        R = R_of(M)
        rouse = Rouse(N, b, zeta, T)
        dz = zimm_diffusion(R, eta_s, T, pref)
        tz = zimm_time(R, eta_s, T)
        rh = stokes_einstein_radius(dz, T, eta_s)
        print(
            f"{M:>10.0e} {N:>7.0f} {R:>7.1f} {rouse.D:>10.2e} {dz:>10.2e} {rh:>9.1f} "
            f"{rouse.tau_R:>10.2e} {tz:>10.2e} {rouse.tau_R / tz:>12.1f}"
        )
        for key, val in zip(logs, (N, rouse.D, dz, rouse.tau_R, tz)):
            logs[key].append(math.log(val))
    expo = {k: linear_fit(logs["N"], logs[k])[0] for k in ("DR", "DZ", "tR", "tZ")}
    print(
        f"  fitted exponents vs N: D_Rouse {expo['DR']:.2f}, D_Zimm {expo['DZ']:.3f}, "
        f"tau_R {expo['tR']:.2f}, tau_Z {expo['tZ']:.2f}   (theory -1, -nu, 2, 3 nu = {3 * nu:.2f})\n"
    )

# Zimm intrinsic viscosity vs the theta-solvent Mark-Houwink relation
mh = MARK_HOUWINK[("PS", "cyclohexane")]
print("Intrinsic viscosity in the theta solvent: Zimm/Flory-Fox [eta] = 0.425 N_A R^3 / M vs experiment")
print(f"{'M [g/mol]':>10} {'R_0 [nm]':>9} {'[eta] Zimm':>11} {'[eta] MH':>9}  [mL/g]")
for M in masses:
    R0 = ps.end_to_end_distance(M)
    print(f"{M:>10.0e} {R0:>9.1f} {zimm_intrinsic_viscosity(R0, M):>11.1f} {mh.intrinsic_viscosity(M):>9.1f}")

print("\nWhat this means: for any chain longer than a few Kuhn monomers Rouse overestimates the friction")
print("(D too small, tau too long) because it ignores the solvent dragged along inside the coil. Zimm's")
print("D ~ M^-0.5 (theta) and M^-0.59 (good) and its R_h ~ 0.27 R_0 (R_g/R_h ~ 1.5) match DLS (Example 26),")
print("and its [eta] reproduces the Mark-Houwink a = 0.5 law within ~6 %. The longest relaxation time of a")
print("1e6 g/mol coil is only 20-60 microseconds, which is why dilute polymer solutions are barely viscoelastic.")
