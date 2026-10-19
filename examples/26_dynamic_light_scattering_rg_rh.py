"""Example 26 - Dynamic light scattering: hydrodynamic radius and the shape ratio R_g / R_h.

DLS measures the decay rate Gamma = D q^2 of the intensity autocorrelation function; the
Stokes-Einstein relation converts the translational diffusion coefficient D into a hydrodynamic
radius R_h = k T / (6 pi eta_s D). Combined with R_g from static light scattering (Example 25), the
dimensionless ratio rho = R_g / R_h fingerprints the architecture: 0.775 for a uniform sphere,
~1.0 for many-arm stars and hollow spheres, ~1.3 (measured) to 1.5 (theory) for a theta coil,
~1.5-1.8 for swollen coils, and > 2 for long rods.

Reading: Hiemenz & Lodge Section 8.8; Burchard, Adv. Polym. Sci. 143, 113 (1999).
"""

import math

from polyphys.characterization import rg_over_rh, scattering_vector, stokes_einstein_radius

# Illustrative measurements (D from the DLS decay, R_g from SLS on the same solution)
samples = [
    # name, solvent, T [K], eta_s [Pa s], n, D [m^2/s], R_g [nm]
    ("linear PS 1e6 g/mol", "toluene", 298.15, 0.552e-3, 1.496, 1.47e-11, 45.0),
    ("linear PS 1e6 g/mol", "cyclohexane, theta", 307.65, 0.76e-3, 1.420, 1.41e-11, 27.4),
    ("32-arm PS star", "toluene", 298.15, 0.552e-3, 1.496, 1.98e-11, 20.0),
    ("PNIPAM microgel (collapsed)", "water", 298.15, 0.890e-3, 1.332, 2.45e-12, 77.5),
    ("tobacco mosaic virus (rod)", "water", 293.15, 1.002e-3, 1.333, 4.37e-12, 86.6),
]
reference = {name: rg_over_rh(name) for name in ("hard sphere", "gaussian coil", "swollen coil", "rod")}
reference["many-arm star"] = 1.0  # also a thin hollow sphere (vesicle)
print("Reference R_g/R_h: " + ", ".join(f"{k} {v:.3g}" for k, v in reference.items()))
print("(the 'rod' value 2.5 is typical of long rods; it grows as ln(L/d) for very long ones)\n")

print(
    f"{'sample':<28} {'solvent':<19} {'D [m^2/s]':>10} {'Gamma(90) [1/s]':>16} {'R_h [nm]':>9} {'R_g [nm]':>9} {'R_g/R_h':>8}  closest"
)
for name, solv, T, eta, n, D, rg in samples:
    q = scattering_vector(90.0, 632.8, n) * 1e9  # 1/m
    gamma = D * q**2
    rh = stokes_einstein_radius(D, T, eta)
    ratio = rg / rh
    closest = min(reference, key=lambda k: abs(math.log(ratio / reference[k])))
    print(f"{name:<28} {solv:<19} {D:>10.3g} {gamma:>16.0f} {rh:>9.1f} {rg:>9.1f} {ratio:>8.2f}  {closest}")

L, d = 300.0, 18.0  # TMV length and diameter [nm]
print(
    f"\nTMV check: a {L:.0f} nm x {d:.0f} nm rod has R_g = L/sqrt(12) = {L / math.sqrt(12):.1f} nm; its aspect ratio of only"
)
print(f"{L / d:.0f} keeps R_g/R_h below 2, so by the ratio alone it looks like a swollen coil.")

print("\nWhat this means: R_h is the radius of the hard sphere with the same friction, R_g the rms distance of")
print("the mass from the centre. A coil drains poorly, so R_h < R_g; a dense sphere has R_g < R_h.")
print("The ratio separates spheres, stars and coils well, but short rods overlap with coils - use the")
print("angular dependence of R_theta (form factor) or the M-scaling of R_g to decide. Decay rates of")
print("10^3-10^4 1/s mean correlation times of 0.1-1 ms, easily resolved by a digital correlator.")
