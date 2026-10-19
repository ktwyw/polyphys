"""Elementary Polymer Physics - Week 10 - Example 8: energetic and entropic parts of the retractive force.

The force at fixed length splits into f = f_e + f_s with f_e = (dU/dL)_{T,V} and f_s = -T (dS/dL)_{T,V} = T (df/dT)_{V,L}.
Experiments are done at constant pressure, so thermal expansion must be removed (Flory, Ciferri & Hoeve 1961):
    f_e / f = -T (d ln(f/T) / dT)_{P,L} - beta T / (lambda^3 - 1)        (beta = volumetric expansion)
f_e / f = T d ln<R_0^2>/dT measures how the unperturbed chain size changes with temperature: positive when
the higher-energy conformations are the more extended ones (NR, PDMS), negative when heating populates compact
gauche states - as in polyethylene, whose all-trans zig-zag is the low-energy state.
Reading: R&C Section 7.1.1 and Problem 7.4; Mark & Erman "Rubberlike Elasticity" Ch. 5; Treloar Ch. 13.
"""

import math
import random

from polyphys._solvers import linear_fit
from polyphys.rubber import adiabatic_temperature_rise

G_ref, T_ref = 0.4e6, 298.15
beta = 6.6e-4  # 1/K volumetric expansion of natural rubber
fe_true = 0.18  # used only to generate the illustrative data: kappa = d ln <R0^2>/dT = fe/T
kappa = fe_true / T_ref
lam_ref = 2.0  # fixed length L = lam_ref * L_0(T_ref)


def force_per_area(temperature: float) -> float:
    """Retractive force per unstretched area at T_ref [Pa], with thermal expansion and <R0^2>(T).

    f / A_0 = G(T) (lambda - s^3 / lambda^2) with volume expansion s^3 = 1 + beta (T - T_ref) (see Example 7);
    G(T) = G_ref (T / T_ref) <R0^2>(T_ref) / <R0^2>(T) with d ln<R0^2>/dT = kappa.
    """
    s3 = 1.0 + beta * (temperature - T_ref)
    modulus = G_ref * (temperature / T_ref) * math.exp(-kappa * (temperature - T_ref))
    return modulus * (lam_ref - s3 / lam_ref**2)


rng = random.Random(8)
temps = [283.15 + 10 * i for i in range(7)]
forces = [force_per_area(t) * (1 + 0.001 * rng.gauss(0, 1)) for t in temps]  # illustrative, 0.1 % noise
print(f"Illustrative force-temperature data, natural rubber held at lambda = {lam_ref} (fixed length):")
print(f"{'T [K]':>7} {'f/A_0 [kPa]':>12} {'ln(f/T)':>9}")
for t, f in zip(temps, forces):
    print(f"{t:>7.2f} {f / 1e3:>12.2f} {math.log(f / t):>9.5f}")

slope, _, _ = linear_fit(temps, [math.log(f / t) for t, f in zip(temps, forces)])
term1 = -T_ref * slope
term2 = -beta * T_ref / (lam_ref**3 - 1.0)
print(f"\n-T d ln(f/T)/dT = {term1:+.3f},   expansion correction -beta T/(lambda^3 - 1) = {term2:+.3f}")
print(f"f_e / f = {term1 + term2:+.3f}   (value used to generate the data: {fe_true:+.2f})")
print(
    f"So at lambda = {lam_ref}: {100 * (term1 + term2):.0f} % of the force is energetic, "
    f"{100 * (1 - term1 - term2):.0f} % entropic.\n"
)

print("Literature values of f_e / f and what they say about the chain:")
for name, fe, why in [
    ("natural rubber (cis-PI)", 0.17, "small: rubber is ~80 % entropic"),
    ("PDMS", 0.25, "R_0 grows on heating"),
    ("polyisobutylene", -0.03, "almost purely entropic"),
    ("polyethylene (amorphous)", -0.42, "heating adds gauche bonds: chains get more compact"),
]:
    print(f"  {name:<26} f_e/f = {fe:+.2f}   d ln<R0^2>/dT = {fe / T_ref * 1e3:+.2f} x 1e-3 1/K  ({why})")

print("\nThe entropic part shows up as heat: fast (adiabatic) stretching warms the rubber.")
print(f"{'lambda':>7} {'dT [K]':>7}")
for lam in (2.0, 3.0, 4.0, 5.0):
    print(f"{lam:>7.1f} {adiabatic_temperature_rise(lam, G_ref, 0.92, 1900.0, T_ref):>7.2f}")
print("Stretch a rubber band quickly and touch it to your lip: it is noticeably warm (more at large lambda,")
print("where strain-induced crystallisation adds latent heat).")
