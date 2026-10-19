"""Example 35 - Spring-dashpot models: Maxwell, Kelvin-Voigt and the standard linear solid (Zener).

A Maxwell element (spring and dashpot in series) is a liquid: it relaxes stress completely and
creeps without bound. A Kelvin-Voigt element (in parallel) is a solid that creeps with retardation
but cannot relax stress after a step strain. The Zener model (a spring parallel to a Maxwell
element) is the simplest model of a crosslinked rubber or a glassy solid: finite relaxation, finite
creep, and a single loss peak. We compare G(t), J(t), G'(omega) and G''(omega) of the three.

Reading: R&C Section 7.1; Ferry, "Viscoelastic Properties of Polymers", Chapter 1.
"""

import math

from polyphys.viscoelasticity import KelvinVoigt, Maxwell, StandardLinearSolid

maxwell = Maxwell(G=1.0e5, tau=1.0)  # Pa, s -> eta = 1e5 Pa s
kv = KelvinVoigt(G=1.0e5, eta=1.0e5)  # retardation time 1 s
zener = StandardLinearSolid(G_e=2.0e4, G_1=1.0e5, tau=1.0)  # rubbery 20 kPa, glassy 120 kPa

print(f"Maxwell : G = {maxwell.G:.0e} Pa, tau = {maxwell.tau} s, eta = {maxwell.viscosity:.0e} Pa s")
print(f"Kelvin-Voigt : G = {kv.G:.0e} Pa, eta = {kv.eta:.0e} Pa s, retardation time = {kv.retardation_time} s")
print(
    f"Zener   : G_e = {zener.G_e:.0e} Pa, G_1 = {zener.G_1:.0e} Pa, tau = {zener.tau} s, "
    f"creep retardation time = {zener.retardation_time:.1f} s"
)

print("\n1) Stress relaxation after a step strain gamma_0 = 0.01:  sigma(t) = gamma_0 G(t)  [Pa]")
print(f"{'t [s]':>7} {'Maxwell':>10} {'Kelvin-Voigt':>13} {'Zener':>10}")
gamma0 = 0.01
for t in (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0):
    # Kelvin-Voigt: G(t) = G + eta delta(t); after t = 0 the spring alone carries the stress
    print(
        f"{t:>7.1f} {maxwell.stress_relaxation(t, gamma0):>10.1f} {gamma0 * kv.G:>13.1f} "
        f"{gamma0 * zener.relaxation_modulus(t):>10.1f}"
    )

print("\n2) Creep under a constant stress sigma_0 = 1 kPa:  gamma(t) = sigma_0 J(t)  [-]")
sigma0 = 1.0e3
print(f"{'t [s]':>7} {'Maxwell':>10} {'Kelvin-Voigt':>13} {'Zener':>10}")
for t in (0.0, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0):
    print(
        f"{t:>7.1f} {sigma0 * maxwell.creep_compliance(t):>10.4f} {sigma0 * kv.creep_compliance(t):>13.4f} "
        f"{sigma0 * zener.creep_compliance(t):>10.4f}"
    )

print("\n   Creep and recovery of the Kelvin-Voigt solid (load removed at t = 3 s):")
print("   " + "  ".join(f"t={t:>3.0f}s: {kv.creep_recovery(t, 3.0, sigma0):.4f}" for t in (1, 3, 4, 6, 9)))

print("\n3) Oscillatory shear: G' and G'' [Pa] and tan(delta)")
print(
    f"{'w [rad/s]':>9} | {'Maxwell G1':>10} {'G2':>9} {'tan d':>7} | {'K-V G1':>8} {'G2':>9} | "
    f"{'Zener G1':>9} {'G2':>9} {'tan d':>6}"
)
for w in (0.01, 0.1, 0.3, 1.0, 3.0, 10.0, 100.0):
    print(
        f"{w:>9.2f} | {maxwell.storage_modulus(w):>10.3g} {maxwell.loss_modulus(w):>9.3g} {maxwell.tan_delta(w):>7.2f} | "
        f"{kv.storage_modulus(w):>8.3g} {kv.loss_modulus(w):>9.3g} | "
        f"{zener.storage_modulus(w):>9.3g} {zener.loss_modulus(w):>9.3g} {zener.tan_delta(w):>6.2f}"
    )

w_peak = zener.loss_peak_frequency()
print(f"\nMaxwell crossover G' = G'' at w = 1/tau = {1 / maxwell.tau:.1f} rad/s (value G/2 = {maxwell.G / 2:.0f} Pa)")
print(
    f"Zener tan(delta) peak at w = {w_peak:.2f} rad/s, tan(delta)_max = {zener.tan_delta(w_peak):.2f} "
    f"(= G_1 / (2 sqrt(G_e (G_e + G_1))) = {zener.G_1 / (2 * math.sqrt(zener.G_e * (zener.G_e + zener.G_1))):.2f})"
)

print("\nWhat this means:")
print("  - Maxwell: G(t) -> 0 and J(t) grows linearly: a liquid with a single relaxation time (G' ~ w^2, G'' ~ w).")
print("  - Kelvin-Voigt: no stress relaxation and G' independent of w: a solid with delayed elasticity.")
print("  - Zener: G(t) relaxes from G_e + G_1 to G_e, creep saturates at 1/G_e; its retardation time")
print("    (6 s) is longer than its relaxation time (1 s) - creep always looks 'slower' than relaxation.")
print("  - Real polymers need a spectrum of times; see Example 36 for the generalised Maxwell model.")
