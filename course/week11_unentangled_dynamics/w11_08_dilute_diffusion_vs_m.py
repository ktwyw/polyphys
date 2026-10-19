"""Elementary Polymer Physics - Week 11 - Example 8: diffusion of dilute chains - D versus M from light scattering.

Dynamic light scattering measures the translational diffusion coefficient D of dilute coils; the
Stokes-Einstein relation turns it into a hydrodynamic radius R_h = kT / (6 pi eta_s D). The Zimm model
predicts D ~ M^(-nu): exponent 1/2 in a theta solvent and 0.588 in the good-solvent limit (in practice
an apparent ~0.55 for accessible M, because the chains are not yet fully swollen).
Data below are *illustrative* (typical of PS in toluene at 25 degC and cyclohexane at 34.5 degC).
Reading: R&C Sections 8.5.1 and 8.8 (Fig. 8.4); Hiemenz & Lodge Section 9.4; Berne & Pecora "Dynamic Light Scattering".
"""

import math

from polyphys.characterization import stokes_einstein_radius
from polyphys.dynamics import zimm_diffusion
from polyphys.polymers import POLYMERS
from polyphys.solvers import linear_fit

ps = POLYMERS["PS"]
masses = [1.0e4, 3.5e4, 1.1e5, 3.9e5, 1.26e6, 3.8e6]  # g/mol (narrow standards)
# Illustrative D in m^2/s (around 3.0e-8 M^-0.56 in toluene and 1.42e-8 M^-0.5 in cyclohexane, with a few % noise)
sets = {
    "toluene 25 degC (good)": (298.15, 0.55e-3, [1.77e-10, 8.55e-11, 4.37e-11, 2.24e-11, 1.13e-11, 6.3e-12]),
    "cyclohexane 34.5 degC (theta)": (307.65, 0.75e-3, [1.40e-10, 7.7e-11, 4.25e-11, 2.30e-11, 1.25e-11, 7.4e-12]),
}

rh = {}
for name, (T, eta_s, Ds) in sets.items():
    slope, log_k, r2 = linear_fit([math.log10(m) for m in masses], [math.log10(d) for d in Ds])
    print(f"PS in {name:<30}: D = {10**log_k:.2e} M^({slope:.3f}) m2/s  (R^2 = {r2:.4f}), nu_app = {-slope:.3f}")
    rh[name] = [stokes_einstein_radius(d, T, eta_s) for d in Ds]

good, theta = list(sets)
print(
    f"\n{'M [g/mol]':>10} {'D good':>9} {'R_h good':>9} {'D theta':>9} {'R_h theta':>10} {'R_g0':>6} {'R_g0/R_h':>9} {'alpha_h':>8}"
)
print(f"{'':>10} {'[m2/s]':>9} {'[nm]':>9} {'[m2/s]':>9} {'[nm]':>10} {'[nm]':>6}")
for i, m in enumerate(masses):
    rg0 = ps.radius_of_gyration(m)  # unperturbed (theta) radius of gyration from the Kuhn model
    print(
        f"{m:>10.3g} {sets[good][2][i]:>9.2e} {rh[good][i]:>9.2f} {sets[theta][2][i]:>9.2e} {rh[theta][i]:>10.2f}"
        f" {rg0:>6.1f} {rg0 / rh[theta][i]:>9.2f} {rh[good][i] / rh[theta][i]:>8.2f}"
    )
print(
    "R_g0 / R_h in the theta solvent is ~1.3 (measured 1.25-1.30; pre-averaged Kirkwood theory 1.5); alpha_h = R_h,good / R_h,theta is the"
)
print("hydrodynamic expansion factor - it grows slowly with M as the chain swells in the good solvent.\n")

# Zimm (Kirkwood) prediction for the theta solvent with the ideal-chain size R = b sqrt(N)
T, eta_s, Ds = sets[theta]
print("Zimm/Kirkwood prediction in the theta solvent, D_Z = 0.196 kT / (eta_s R_0):")
print(f"{'M [g/mol]':>10} {'D_Z [m2/s]':>11} {'D meas':>9} {'D_Z / D':>8}")
for m, d in zip(masses, Ds):
    dz = zimm_diffusion(ps.end_to_end_distance(m), eta_s, T)
    print(f"{m:>10.3g} {dz:>11.2e} {d:>9.2e} {dz / d:>8.2f}")
print("\nInterpretation: the theta-solvent exponent is 1/2 and the good-solvent one ~0.56 (swelling: R ~ M^nu, not yet")
print("at the asymptotic 0.588); both are far from the free-draining Rouse value 1. The Kirkwood prefactor")
print("overestimates D by ~15-20 % (pre-averaged hydrodynamics), but the M dependence is exactly Zimm's.")
