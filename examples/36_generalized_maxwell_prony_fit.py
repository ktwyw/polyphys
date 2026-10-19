"""Example 36 - Fitting a Prony series (generalised Maxwell model) to stress-relaxation data.

Real polymers relax over many decades of time, so G(t) is written as a sum of Maxwell modes,
G(t) = sum_i G_i exp(-t / tau_i). With the relaxation times fixed on a grid (one per decade) the
fit is a linear least-squares problem for the G_i. The same G_i then give the dynamic moduli
G'(omega), G''(omega), the zero-shear viscosity eta_0 = sum G_i tau_i and the steady-state
compliance J_e^0. The 'data' are an illustrative stretched-exponential (KWW) relaxation with 1 %
noise, for which eta_0 is known exactly. Saves prony_fit.png.

Reading: R&C Section 7.2; Ferry Chapter 3; Tschoegl, "The Phenomenological Theory of Linear Viscoelastic Behavior".
# requires: numpy, matplotlib
"""

import math
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from polyphys.viscoelasticity import fit_prony

# illustrative data: G(t) = G0 exp[-(t/tau)^beta], logarithmically spaced, 1 % noise
G0, TAU, BETA = 1.0e6, 1.0, 0.4
rng = random.Random(2024)
t_data = [10 ** (k / 4) for k in range(-16, 9)]  # 1e-4 ... 1e2 s, four points per decade
G_true = [G0 * math.exp(-((t / TAU) ** BETA)) for t in t_data]
G_data = [g * (1.0 + 0.01 * rng.gauss(0.0, 1.0)) for g in G_true]

taus = [10.0**k for k in range(-5, 3)]  # one mode per decade, 1e-5 ... 1e2 s
gm = fit_prony(t_data, G_data, taus)

print(f"Illustrative data: KWW relaxation, G0 = {G0:.0e} Pa, tau = {TAU} s, beta = {BETA}, 1 % noise")
print(f"Fitted {len(taus)} Maxwell modes (tau fixed, one per decade):\n")
print(f"{'tau_i [s]':>10} {'G_i [Pa]':>11} {'G_i tau_i [Pa s]':>17}")
for g, tau in zip(gm.moduli, gm.times):
    print(f"{tau:>10.0e} {g:>11.4g} {g * tau:>17.4g}")


def rms_misfit(points):
    res = [(gm.relaxation_modulus(t) - g) / g for t, g in points]
    return 100 * math.sqrt(sum(r * r for r in res) / len(res))


head = [(t, g) for t, g in zip(t_data, G_data) if g > 0.05 * G0]
tail = [(t, g) for t, g in zip(t_data, G_data) if g <= 0.05 * G0]
print(f"\nrms relative misfit where G > 5 % of G0 ({len(head)} points): {rms_misfit(head):5.1f} %  (noise 1 %)")
print(f"rms relative misfit in the tail          ({len(tail)} points): {rms_misfit(tail):5.1f} %")

eta_exact = G0 * TAU * math.gamma(1.0 / BETA) / BETA  # integral of the KWW function
print(f"\n{'quantity':<32} {'Prony fit':>12} {'exact KWW':>12}")
print(f"{'eta_0 = sum G_i tau_i [Pa s]':<32} {gm.zero_shear_viscosity:>12.4g} {eta_exact:>12.4g}")
print(f"{'G(0) = sum G_i [Pa]':<32} {gm.instantaneous_modulus:>12.4g} {G0:>12.4g}")
print(f"{'J_e^0 [1/Pa]':<32} {gm.steady_state_compliance:>12.4g} {'':>12}")
print(f"{'weight-average tau_w [s]':<32} {gm.terminal_time:>12.4g} {'':>12}")
wc = gm.crossover_frequency()
print(f"{'G-G crossover omega_c [rad/s]':<32} {wc:>12.4g} {'':>12}")

print("\nDynamic moduli computed from the fitted modes:")
print(f"{'w [rad/s]':>10} {'G_prime [Pa]':>13} {'G_dprime [Pa]':>14} {'tan d':>7} {'|eta*| [Pa s]':>14}")
for w in (1e-3, 1e-2, 1e-1, 1.0, 10.0, 1e2, 1e3, 1e4):
    print(
        f"{w:>10.0e} {gm.storage_modulus(w):>13.4g} {gm.loss_modulus(w):>14.4g} "
        f"{gm.tan_delta(w):>7.2f} {gm.complex_viscosity(w):>14.4g}"
    )

print("\nWhat this means:")
print("  - Eight modes reproduce G(t) to a few per cent while G is large, and eta_0 to about 4 per cent.")
print("  - The unweighted least squares fits absolute G, so the weak tail (G < 5 % of G0) is fitted poorly;")
print("    weight by 1/G, or use more modes per decade, if the terminal zone matters (it sets J_e^0).")
print("  - The terminal time tau_w exceeds the KWW tau: a broad spectrum weights the slowest modes.")
print("  - At low w the fit gives G' ~ w^2 and G'' ~ w (terminal zone), as any sum of Maxwell modes must.")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.0))
tt = np.logspace(-4.5, 2.5, 200)
ax1.loglog(t_data, G_data, "o", ms=4, label="data (illustrative)")
ax1.loglog(tt, [gm.relaxation_modulus(t) for t in tt], "-", label=f"Prony fit, {len(taus)} modes")
ax1.set(xlabel="t [s]", ylabel="G(t) [Pa]", ylim=(1e3, 2e6), title="Stress relaxation")
ax1.legend()
ww = np.logspace(-3.5, 5.0, 200)
ax2.loglog(ww, [gm.storage_modulus(w) for w in ww], label="G'")
ax2.loglog(ww, [gm.loss_modulus(w) for w in ww], "--", label="G''")
ax2.axvline(wc, color="grey", ls=":", lw=1)
ax2.set(xlabel=r"$\omega$ [rad/s]", ylabel="modulus [Pa]", ylim=(1e1, 2e6), title="Dynamic moduli from the fit")
ax2.legend()
for ax in (ax1, ax2):
    ax.grid(alpha=0.3, which="both")
fig.tight_layout()
fig.savefig("prony_fit.png", dpi=150)
print("\nSaved prony_fit.png")
