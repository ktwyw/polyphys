"""Example 37 - Boltzmann superposition: stress after a sequence of strain steps and during a ramp.

In linear viscoelasticity every past strain increment d gamma(t') contributes G(t - t') d gamma(t')
to the present stress, independently of the others:
    sigma(t) = sum_i G(t - t_i) d gamma_i = integral G(t - t') gamma_dot(t') dt'.
We apply this to a two-mode polymer (a fast 'segmental' mode and a slow terminal mode) for
(1) three strain steps, (2) a constant-rate ramp followed by a hold, and check the numerical
convolution of the library against closed-form results.

Reading: R&C Section 7.3; Ferry Chapter 1; Macosko, "Rheology", Section 3.2.
"""

import math

from polyphys.viscoelasticity import GeneralizedMaxwell

gm = GeneralizedMaxwell([1.0e5, 2.0e4], [0.1, 5.0])  # G_i [Pa], tau_i [s]
print("Two-mode material: G(t) = 1e5 exp(-t/0.1 s) + 2e4 exp(-t/5 s) Pa")
print(f"eta_0 = {gm.zero_shear_viscosity:.3g} Pa s, J_e^0 = {gm.steady_state_compliance:.3g} 1/Pa\n")

# ---------------------------------------------------------------------------- 1) step strains
steps = [(0.0, 0.10), (2.0, 0.10), (6.0, -0.20)]  # (time [s], strain increment)
print("1) Strain steps:  +0.10 at t = 0 s,  +0.10 at t = 2 s,  -0.20 at t = 6 s (back to zero strain)")
print(f"{'t [s]':>6} {'strain':>7} {'sigma [Pa]':>11}   contributions [Pa]")
for t in (0.0, 0.5, 1.9, 2.0, 2.5, 4.0, 5.9, 6.0, 6.5, 8.0, 12.0, 20.0):
    parts = [dg * gm.relaxation_modulus(t - ti) for ti, dg in steps if t >= ti]
    strain = sum(dg for ti, dg in steps if t >= ti)
    print(f"{t:>6.1f} {strain:>7.2f} {sum(parts):>11.1f}   " + "  ".join(f"{p:>9.1f}" for p in parts))
print("   After the last step the strain is zero but the stress is negative: the fresh -0.20 step is")
print("   remembered at full strength while the older +0.10 steps have partly faded (fading memory).")
print("   Only after ~5 tau_2 = 25 s has the stress decayed to ~0.")

# ---------------------------------------------------------------------------- 2) ramp and hold
rate, t_stop = 0.05, 10.0  # 1/s, s


def strain_rate(t: float) -> float:
    return rate if t < t_stop else 0.0


def ramp_exact(t: float) -> float:
    """Closed form: sum_i G_i tau_i gdot [exp(-(t - t_s)/tau_i) - exp(-t/tau_i)] (with t_s = min(t, t_stop))."""
    ts = min(t, t_stop)
    return sum(g * tau * rate * (math.exp(-(t - ts) / tau) - math.exp(-t / tau)) for g, tau in zip(gm.moduli, gm.times))


times = [0.5, 1.0, 2.0, 5.0, 9.9, 10.5, 12.0, 15.0, 20.0, 30.0]
numeric = gm.stress_history(times, strain_rate)
print(f"\n2) Ramp at gamma_dot = {rate} 1/s for {t_stop:.0f} s, then hold (strain {rate * t_stop:.1f})")
print(f"{'t [s]':>6} {'strain':>7} {'sigma numeric [Pa]':>19} {'sigma exact [Pa]':>17} {'rel. error':>11}")
for t, s_num in zip(times, numeric):
    s_ex = ramp_exact(t)
    print(f"{t:>6.1f} {rate * min(t, t_stop):>7.2f} {s_num:>19.2f} {s_ex:>17.2f} {abs(s_num - s_ex) / s_ex:>11.1e}")

steady = gm.zero_shear_viscosity * rate
print(f"\n   Steady-state limit for a long ramp: sigma = eta_0 gamma_dot = {steady:.0f} Pa")
print(
    f"   After 10 s the fast mode is saturated but the slow one has reached only {1 - math.exp(-2):.0%} of its share."
)

print("\nWhat this means:")
print("  - The stress depends on the whole strain history, not on the current strain alone.")
print("  - Superposition is exact for small strains; the convolution of the library agrees with the")
print("    closed form to the accuracy of its Simpson's rule (larger just after the kink in gamma_dot).")
print("  - Large strains break superposition (shear thinning, damping function): see nonlinear rheology.")
