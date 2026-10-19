"""Elementary Polymer Physics - Week 12 - Example 8: fitting a Prony series (generalised Maxwell model) to G(t) data.

Measured relaxation moduli are stored and used in simulations as a Prony series G(t) = sum G_i exp(-t / tau_i).
Fixing the tau_i on a grid (about one per decade) makes the fit linear in the G_i - a least-squares problem.
Physically every G_i must be >= 0; we enforce it by dropping modes that come out negative and refitting.
The fitted series gives eta_0 = sum G_i tau_i and J_e^0 = sum G_i tau_i^2 / eta_0^2 at once.
Data: *illustrative* stress relaxation of a polydisperse melt, a stretched exponential
G(t) = G_0 exp[-(t/tau)^beta] (G_0 = 0.2 MPa, tau = 1 s, beta = 0.4) with 2 % noise.
Reading: R&C Section 7.8; Ferry "Viscoelastic Properties of Polymers" Ch. 4; Park & Schapery, Int. J. Solids Struct. 36, 1653 (1999).
"""

import math
import random

from polyphys.viscoelasticity import fit_prony, relaxation_spectrum_approx

G0, TAU, BETA = 0.2e6, 1.0, 0.4
rng = random.Random(7)
times = [10 ** (k / 5) for k in range(-15, 13)]  # 1 ms ... 250 s, 5 points per decade
data = [G0 * math.exp(-((t / TAU) ** BETA)) * (1 + 0.02 * rng.gauss(0, 1)) for t in times]

# Exact moments of the stretched exponential (for checking the fit)
eta_exact = G0 * TAU * math.gamma(1 / BETA) / BETA
je_exact = G0 * TAU**2 * math.gamma(2 / BETA) / BETA / eta_exact**2
print(f"Stretched-exponential 'truth': eta_0 = {eta_exact:.4g} Pa s, J_e^0 = {je_exact:.4g} 1/Pa\n")


def nonnegative_prony(grid: list[float]):
    """Least-squares Prony fit; modes whose amplitude comes out negative are removed and the fit repeated."""
    while True:
        gm = fit_prony(times, data, grid)  # the library clips negative G_i to zero
        keep = [tau for g, tau in zip(gm.moduli, gm.times) if g > 0]
        if len(keep) == len(grid):
            return gm
        grid = keep


fits = {}
for label, grid in [
    ("1 mode / decade", [10.0**k for k in range(-3, 3)]),
    ("2 modes / decade", [10 ** (k / 2) for k in range(-6, 5)]),
]:
    gm = fits[label] = nonnegative_prony(grid)
    main = [(gm.relaxation_modulus(t) - g) / g for t, g in zip(times, data) if g > 0.05 * G0]
    rms = math.sqrt(sum(r * r for r in main) / len(main))
    print(
        f"Prony fit, {label}: {len(grid)} trial modes -> {len(gm.times)} kept; rms residual {100 * rms:.1f} % where G > 5 % G_0"
    )
    print(f"  {'tau_i [s]':>10} {'G_i [Pa]':>10} {'H(tau_i) [Pa]':>14}")
    for g, tau in zip(gm.moduli, gm.times):
        print(f"  {tau:>10.3g} {g:>10.4g} {relaxation_spectrum_approx(gm, tau):>14.4g}")
    print(
        f"  eta_0 = {gm.zero_shear_viscosity:.4g} Pa s ({gm.zero_shear_viscosity / eta_exact - 1:+.1%}),"
        f"  J_e^0 = {gm.steady_state_compliance:.4g} 1/Pa ({gm.steady_state_compliance / je_exact - 1:+.1%})\n"
    )

gm = fits["1 mode / decade"]
print(f"{'t [s]':>9} {'G data [Pa]':>12} {'G Prony [Pa]':>13} {'error':>7}")
for t, g in list(zip(times, data))[::3]:
    fit = gm.relaxation_modulus(t)
    print(f"{t:>9.3g} {g:>12.4g} {fit:>13.4g} {(fit - g) / g:>+7.0%}")
print("\nInterpretation: one mode per decade already reproduces G(t) to ~3 % wherever G is large; two per decade")
print("reach the 2 % noise level, but some modes drop out and the G_i scatter (the spectrum is ill-determined).")
print("Ordinary least squares weights the large")
print("early-time values, so the tail (G < 1 % G_0) is poorly fitted: eta_0 is robust (a few %), but J_e^0, a")
print("moment dominated by the longest times, can be off by tens of % - fit relative errors or extend the data.")
