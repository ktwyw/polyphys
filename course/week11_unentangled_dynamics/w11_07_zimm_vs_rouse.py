"""Elementary Polymer Physics - Week 11 - Example 7: the Zimm model - hydrodynamic interactions in dilute solution.

In a dilute solution a moving monomer drags the solvent around it, and that flow pushes the other monomers:
the coil moves as a solid object that carries the solvent inside it (non-draining coil). Its friction is
then that of a sphere of size R, f ~ eta_s R, not N zeta as in the free-draining Rouse model, so
    D_Z ~ kT / (eta_s R),      tau_Z ~ eta_s R^3 / kT  (~ N^(3 nu)),      tau_p = tau_Z / p^(3 nu).
Here: PS in cyclohexane at the theta temperature (34.5 degC, eta_s = 0.75 mPa s), R = b sqrt(N).
Reading: R&C Sections 8.2 and 8.5 (Eq. 8.15, 8.20, 8.59-8.61); Hiemenz & Lodge Section 9.4.
"""

from polyphys.dynamics import Rouse, monomer_friction_from_viscosity, zimm_diffusion, zimm_mode_time, zimm_time
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T, eta_s = 307.65, 0.75e-3  # theta temperature [K], cyclohexane viscosity [Pa s]
zeta = monomer_friction_from_viscosity(eta_s, ps.kuhn_length)  # Stokes friction of one Kuhn monomer [kg/s]
print(
    f"PS in cyclohexane at 34.5 degC: eta_s = {eta_s * 1e3:.2f} mPa s, Kuhn-monomer friction zeta = {zeta:.2e} kg/s\n"
)

print(
    f"{'M [g/mol]':>10} {'N':>7} {'R [nm]':>7} {'D_Rouse':>9} {'D_Zimm':>9} {'tau_Rouse':>10} {'tau_Zimm':>10} {'tau_R/tau_Z':>11}"
)
print(f"{'':>10} {'':>7} {'':>7} {'[m2/s]':>9} {'[m2/s]':>9} {'[s]':>10} {'[s]':>10}")
rows = []
for M in [1e4, 1e5, 1e6, 1e7]:
    N = ps.kuhn_segments(M)
    R = ps.end_to_end_distance(M)  # theta solvent: ideal chain [nm]
    rouse = Rouse(N=N, b=ps.kuhn_length, zeta=zeta, temperature=T)
    d_z, t_z = zimm_diffusion(R, eta_s, T), zimm_time(R, eta_s, T)
    rows.append((M, rouse, d_z, t_z))
    print(
        f"{M:>10.0e} {N:>7.0f} {R:>7.1f} {rouse.D:>9.2e} {d_z:>9.2e} {rouse.tau_R:>10.2e} {t_z:>10.2e} {rouse.tau_R / t_z:>11.1f}"
    )
(m1, r1, d1, t1), (m2, r2, d2, t2) = rows[0], rows[-1]
dec = m2 / m1
print(f"\nOver a factor {dec:.0f} in M:  D_Rouse / {r1.D / r2.D:.0f} (N^-1),  D_Zimm / {d1 / d2:.0f} (N^-1/2)")
print(f"                          tau_Rouse x {r2.tau_R / r1.tau_R:.0e} (N^2), tau_Zimm x {t2 / t1:.0e} (N^3/2)")

print("\nMode relaxation times of the 10^6 g/mol chain (theta solvent, nu = 1/2):")
M, rouse, _, t_z = rows[2]
print(f"{'p':>4} {'Rouse tau_R/p^2 [s]':>20} {'Zimm tau_Z/p^1.5 [s]':>21}")
for p in [1, 2, 5, 10, 100]:
    print(f"{p:>4} {rouse.tau_p(p):>20.2e} {zimm_mode_time(p, t_z, 0.5):>21.2e}")
print("\nInterpretation: hydrodynamic coupling makes a dilute coil diffuse and relax much faster than the")
print("free-draining Rouse estimate, by ~N^(1/2) (a factor ~40 at 10^6 g/mol). Experiments on dilute solutions")
print("(DLS, Example 8; viscometry, Example 12) follow Zimm. In a melt the hydrodynamic interaction is screened by")
print("the other chains and Rouse applies again (Examples 2-6).")
