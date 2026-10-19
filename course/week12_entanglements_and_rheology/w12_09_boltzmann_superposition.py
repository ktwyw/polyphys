"""Elementary Polymer Physics - Week 12 - Example 9: Boltzmann superposition - step strains, start-up and cessation of shear.

In linear viscoelasticity every past strain increment d gamma(t') contributes G(t - t') d gamma(t') to today's
stress, independently of the others:
    sigma(t) = int_{-inf}^{t} G(t - t') (d gamma / d t') dt'.
So G(t) from one step-strain test predicts the response to any small-strain history: multi-step strains,
start-up of steady shear (sigma+ = gdot int_0^t G dt -> eta_0 gdot) and its cessation.
Material: an *illustrative* 3-mode generalised Maxwell melt (PS-like, eta_0 = 3.3e5 Pa s).
Reading: R&C Section 7.7 (Eq. 7.110-7.118); Ferry Ch. 1; Macosko "Rheology" Section 3.3.
"""

import math

from polyphys.viscoelasticity import GeneralizedMaxwell, weissenberg_number

melt = GeneralizedMaxwell([1.0e5, 6.0e4, 2.6e4], [0.1, 1.0, 10.0])  # G_i [Pa], tau_i [s]
eta0 = melt.zero_shear_viscosity
print(f"Melt: G(0) = {melt.instantaneous_modulus:.3g} Pa, eta_0 = {eta0:.3g} Pa s, longest time 10 s\n")

# --- 1. Two step strains: gamma = 0.05 at t = 0, a further +0.05 (or -0.05) at t1 = 2 s
g1, t1 = 0.05, 2.0
print("Two-step strain history (step 1: 0.05 at t = 0; step 2 at t1 = 2 s):")
print(f"{'t [s]':>6} {'only step 1 [Pa]':>17} {'+0.05 at t1 [Pa]':>17} {'-0.05 at t1 [Pa]':>17}")
for t in [0.0, 1.0, 1.999, 2.0, 3.0, 5.0, 10.0, 30.0]:
    s1 = g1 * melt.relaxation_modulus(t)
    later = melt.relaxation_modulus(t - t1) if t >= t1 else 0.0
    print(f"{t:>6.4g} {s1:>17.1f} {s1 + g1 * later:>17.1f} {s1 - g1 * later:>17.1f}")
print("Stepping back to zero strain does not remove the stress: the stress even changes sign, because the reverse")
print(
    "step is recent and still carries its full stress while the first step has already partly relaxed (fading memory).\n"
)

# --- 2. Start-up of steady shear (numerical superposition integral versus the analytical result)
gdot = 0.01  # 1/s, Weissenberg number tau_max * gdot = 0.1 -> linear regime
print(f"Start-up of steady shear at gdot = {gdot} 1/s (Wi = {weissenberg_number(10.0, gdot):.1f}, linear):")
ts = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
sig_num = melt.stress_history(ts, lambda tp: gdot)
print(f"{'t [s]':>6} {'sigma+ numeric [Pa]':>20} {'analytic [Pa]':>14} {'eta+ = sigma/gdot':>18} {'eta+/eta_0':>11}")
for t, s in zip(ts, sig_num):
    exact = gdot * sum(g * tau * (1 - math.exp(-t / tau)) for g, tau in zip(melt.moduli, melt.times))
    print(f"{t:>6.3g} {s:>20.2f} {exact:>14.2f} {s / gdot:>18.4g} {s / gdot / eta0:>11.3f}")
print("The stress-growth viscosity eta+(t) = int_0^t G dt' rises to eta_0 after a few longest relaxation times.\n")

# --- 3. Cessation: shear for 100 s, then stop; sigma(t') = gdot sum G_i tau_i exp(-t'/tau_i)
print("Cessation of steady shear after 100 s (stress relaxation after flow):")
print(f"{'t after stop [s]':>17} {'sigma [Pa]':>11} {'sigma / sigma_ss':>17}")
s_ss = gdot * sum(g * tau * (1 - math.exp(-100.0 / tau)) for g, tau in zip(melt.moduli, melt.times))
for tp in [0.0, 0.1, 1.0, 10.0, 30.0]:
    s = gdot * sum(
        g * tau * (1 - math.exp(-100.0 / tau)) * math.exp(-tp / tau) for g, tau in zip(melt.moduli, melt.times)
    )
    print(f"{tp:>17.3g} {s:>11.2f} {s / s_ss:>17.3f}")
print("\nInterpretation: one measured G(t) predicts all of these experiments as long as strains are small (Wi < 1).")
print("Start-up and cessation are mirror images: the stress grows and decays with the same spectrum, dominated")
print("by the slow modes (here the 10 s mode carries 79 % of eta_0).")
