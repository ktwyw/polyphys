"""Example 30 - Thermoelasticity of rubber: thermoelastic inversion and the energetic fraction f_e/f.

Held at fixed length, a stretched rubber pulls harder when heated (Gough-Joule effect): its force is
mostly entropic, f ~ T. At small extensions the opposite is seen - thermal expansion lengthens the
unstrained sample, lowering the strain at fixed length - and the force falls with T: thermoelastic
inversion, near lambda ~ 1.1. Removing the expansion term recovers the energetic part of the force,
f_e/f = T d ln<r^2>_0 / dT, which reflects the conformational energy of the chain (~0.17 for natural
rubber). Flory: f_e/f = -T (d ln(f/T)/dT)_{p,L} - beta T / (lambda^3 - 1).

Reading: R&C Section 7.2; Treloar, "The Physics of Rubber Elasticity", Chapter 13;
Mark, J. Chem. Educ. 58, 898 (1981).
"""

import math

from polyphys._solvers import bisect
from polyphys.constants import R_GAS
from polyphys.rubber import force_temperature_coefficient

T0 = 298.15  # K, reference temperature (network formed and dimensions measured here)
rho0, Mx = 0.91, 6000.0  # g/cm^3, g/mol
beta = 6.6e-4  # 1/K, volume expansion coefficient of natural rubber
alpha_L = beta / 3.0  # linear expansion
FE_TRUE = 0.17  # energetic fraction built into the model
kappa = FE_TRUE / T0  # d ln <r^2>_0 / dT [1/K]
L0_ref, A0_ref = 50.0e-3, 2.0e-6  # unstrained length [m] and cross-section [m^2] at T0


def force(L, T):
    """Tensile force [N] of a strip held at length L [m] and temperature T (Flory's Gaussian network).

    Deformations are measured from the isotropic state at T0 (length L0_ref, volume V_i); thermal
    expansion changes the volume to V = V_i s^3 and f = (n R T / L_i) (<r^2>_i/<r^2>_0) (alpha - (V/V_i)/alpha^2).
    """
    s = 1.0 + alpha_L * (T - T0)  # linear thermal expansion
    alpha = L / L0_ref
    front = math.exp(-kappa * (T - T0))  # <r^2>_i / <r^2>_0(T): chains get larger on heating if kappa > 0
    G = rho0 * 1e3 / (Mx * 1e-3) * R_GAS * T * front  # shear modulus referred to the formation state
    return G * A0_ref * (alpha - s**3 / alpha**2)


temps = [283.15 + 5.0 * i for i in range(13)]  # 10 ... 70 degC
lams = [1.02, 1.05, 1.08, 1.10, 1.15, 1.3, 1.5, 2.0, 3.0]
print(
    f"Strip: L_0 = {L0_ref * 1e3:.0f} mm, A_0 = {A0_ref * 1e6:.0f} mm^2 at {T0 - 273.15:.0f} degC; M_x = {Mx:.0f} g/mol, "
    f"beta = {beta:.1e} 1/K, built-in f_e/f = {FE_TRUE}\n"
)
print("Force [N] at fixed length while the temperature is changed (lambda measured at 25 degC):")
print(f"{'lambda(T0)':>10}" + "".join(f"{t - 273.15:>8.0f}C" for t in temps[::3]))
for lam in lams:
    print(f"{lam:>10.2f}" + "".join(f"{force(lam * L0_ref, t):>9.4f}" for t in temps[::3]))

print(
    f"\n{'lambda':>7} {'df/dT [mN/K]':>13} {'ideal f/T [mN/K]':>17} {'naive f_e/f':>12} {'expansion term':>15} {'f_e/f (Flory)':>14}"
)
for lam in lams:
    L = lam * L0_ref
    hi, lo = force(L, T0 + 0.5), force(L, T0 - 0.5)  # central differences at T0, 1 K apart
    slope = math.log(hi / (T0 + 0.5)) - math.log(lo / (T0 - 0.5))
    dfdT = hi - lo
    naive = -T0 * slope
    correction = beta * T0 / (lam**3 - 1.0)
    f_ref = force(L, T0)
    print(
        f"{lam:>7.2f} {dfdT * 1e3:>13.4f} {force_temperature_coefficient(f_ref, T0) * 1e3:>17.4f} "
        f"{naive:>12.3f} {correction:>15.3f} {naive - correction:>14.3f}"
    )

lam_inv = bisect(lambda lam: force(lam * L0_ref, T0 + 1.0) - force(lam * L0_ref, T0 - 1.0), 1.001, 1.5)
print(f"\nThermoelastic inversion (df/dT = 0 at {T0 - 273.15:.0f} degC): lambda = {lam_inv:.3f}")
print(f"Ideal-rubber estimate with f_e = 0: lambda_inv^3 - 1 ~ beta T -> lambda_inv = {(1 + beta * T0) ** (1 / 3):.3f}")

print("\nWhat this means: below ~7 % strain the force decreases on heating - not because rubber elasticity")
print("is energetic, but because the unstrained length grows. Without the beta T/(lambda^3 - 1) correction")
print("the apparent energetic fraction is grossly wrong at small strain; with it, f_e/f = 0.17 at every")
print("extension, i.e. ~83 % of the force is entropic. f_e/f > 0 means the chains expand on heating;")
print("in polyethylene, whose extended trans state has the lowest energy, f_e/f < 0 (heating adds gauche")
print("bonds and shrinks the chain).")
