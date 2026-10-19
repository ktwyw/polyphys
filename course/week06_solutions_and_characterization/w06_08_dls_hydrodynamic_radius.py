"""Elementary Polymer Physics - Week 6 - Example 8: dynamic light scattering - R_h and the ratio R_g/R_h.

DLS measures the decay rate Gamma = D q^2 of the intensity autocorrelation of light scattered by
diffusing coils. Stokes-Einstein converts D into a hydrodynamic radius R_h = k T / (6 pi eta_s D):
the radius of the hard sphere that diffuses as fast as the coil. Because the solvent inside a coil
moves with it (non-draining, Zimm behaviour), R_h ~ M^nu like R_g, but smaller. The shape-sensitive
ratio rho = R_g / R_h is ~1.5 for an ideal coil (Kirkwood theory; experiments at theta give ~1.3),
~1.5-1.6 measured for swollen coils (1.78 predicted for very long ones), 0.775 for a hard sphere and > 2 for rods.
Diffusion coefficients below are *illustrative*, for PS at infinite dilution.
Reading: R&C Chapter 8 (Zimm model); Hiemenz & Lodge Chapters 8-9; Schmitz, Dynamic Light Scattering (1990).
"""

import math

from polyphys._solvers import linear_fit
from polyphys.characterization import rg_over_rh, scattering_vector, stokes_einstein_radius
from polyphys.constants import K_B
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
MASSES = [3e4, 1e5, 4e5, 1.5e6, 6e6, 2.4e7]


def rg_good(M: float) -> float:
    """Approximate R_g of PS in a good solvent [nm]."""
    return 0.01234 * M**0.594


def illustrative_d(rg: float, rho: float, T: float, eta: float) -> float:
    """Make an 'experimental' D (2 significant figures) from R_h = R_g / rho via Stokes-Einstein."""
    d = K_B * T / (6 * math.pi * eta * rg / rho * 1e-9)
    return float(f"{d:.2g}")


SYSTEMS = {  # solvent: (T [K], eta_s [Pa s], refractive index, D [m^2/s] for each M in MASSES)
    "toluene 25C": (298.15, 0.55e-3, 1.496, [illustrative_d(rg_good(m), 1.58, 298.15, 0.55e-3) for m in MASSES]),
    "cyclohexane 34.5C (theta)": (
        307.65,
        0.76e-3,
        1.42,
        [illustrative_d(ps.radius_of_gyration(m), 1.28, 307.65, 0.76e-3) for m in MASSES],
    ),
}


print(
    "Kirkwood/typical ratios R_g/R_h:",
    {k: rg_over_rh(k) for k in ("gaussian coil", "swollen coil", "hard sphere", "rod")},
)
for name, (T, eta, n, ds) in SYSTEMS.items():
    theta = "theta" in name
    q = scattering_vector(90.0, 632.8, n)
    print(f"\nPS in {name}: eta_s = {eta * 1e3:.2f} mPa s;  q(90 deg) = {q:.4f} 1/nm")
    print(f"{'M [kg/mol]':>10} {'D [m2/s]':>10} {'Gamma [1/s]':>12} {'R_h [nm]':>9} {'R_g [nm]':>9} {'R_g/R_h':>8}")
    rhs = []
    for M, D in zip(MASSES, ds):
        rh = stokes_einstein_radius(D, T, eta)
        rg = ps.radius_of_gyration(M) if theta else rg_good(M)
        rhs.append(rh)
        gamma = D * (q * 1e9) ** 2
        print(f"{M / 1e3:>10.0f} {D:>10.2e} {gamma:>12.0f} {rh:>9.1f} {rg:>9.1f} {rg / rh:>8.2f}")
    nu_h, _, _ = linear_fit([math.log(m) for m in MASSES], [math.log(r) for r in rhs])
    print(f"Apparent exponent R_h ~ M^{nu_h:.3f}  ({'0.5 expected at theta' if theta else '0.588 asymptotically'})")

print("\nR_h scales with the same exponent as R_g, and the ratio R_g/R_h is a constant that depends on")
print("solvent quality: ~1.3 at theta (below Kirkwood's 1.505, which pre-averages the hydrodynamics) and")
print("~1.55-1.6 in a good solvent. Decay times 1/Gamma of 0.02-1 ms at 90 degrees are easily resolved by a")
print("correlator - DLS sizes a polymer in minutes. (The data were generated with constant ratios; real ratios")
print("drift slowly with M, and the asymptotic good-solvent value 1.78 is approached only for very long chains.)")
