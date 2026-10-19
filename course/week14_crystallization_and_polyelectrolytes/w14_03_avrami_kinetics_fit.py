"""Elementary Polymer Physics - Week 14 - Example 3: Avrami analysis of an isothermal DSC experiment.

A sample is quenched from the melt to T_c and held; the exothermic heat flow is integrated to give the
relative crystallinity X(t). Avrami's model of randomly nucleated, impinging growing objects predicts
X(t) = 1 - exp(-k t^n), so ln[-ln(1 - X)] versus ln t is a straight line of slope n. We fit illustrative
iPP data (secondary crystallisation makes the last points bend away, so the usual fit window is
3 % < X < 80 %), read the mechanism from n and compare half-times at several T_c.
Reading: Hiemenz & Lodge Chapter 13; Strobl Chapter 4; Avrami, J. Chem. Phys. 7, 1103 (1939).
"""

import math
import random

from polyphys.crystallization import Avrami, avrami_from_half_time, fit_avrami

# Illustrative isotherm: iPP at T_c = 130 degC, generated with n = 2.8 and t_1/2 = 240 s, 1 % noise,
# and a slow secondary crystallisation (6 % of the total enthalpy, time constant 1500 s) that stretches the tail.
true = avrami_from_half_time(240.0, 2.8)
rng = random.Random(14)
times = [30.0, 60.0, 90.0, 120.0, 150.0, 180.0, 210.0, 240.0, 270.0, 300.0, 360.0, 420.0, 480.0, 600.0]
xs = []
for t in times:
    x = 0.94 * true.fraction(t) + 0.06 * (1.0 - math.exp(-t / 1500.0))
    xs.append(min(0.999, max(1e-4, x * (1.0 + rng.uniform(-0.01, 0.01)))))

print("Illustrative isothermal DSC data, iPP at T_c = 130 degC")
print(f"{'t [s]':>6} {'X(t)':>7} {'ln t':>6} {'ln[-ln(1-X)]':>13}")
for t, x in zip(times, xs):
    print(f"{t:>6.0f} {x:>7.4f} {math.log(t):>6.2f} {math.log(-math.log(1.0 - x)):>13.3f}")

window = [(t, x) for t, x in zip(times, xs) if 0.03 < x < 0.80]
fit = fit_avrami([t for t, _ in window], [x for _, x in window])
fit_all = fit_avrami(times, xs)
print(
    f"\nFit 3 % < X < 80 % ({len(window)} points): n = {fit.n:.2f}, k = {fit.k:.3e} s^-n, t_1/2 = {fit.half_time:.0f} s"
)
print(
    f"Fit using all points           : n = {fit_all.n:.2f}, t_1/2 = {fit_all.half_time:.0f} s  (tail bends the line: biased)"
)
print(f"Mechanism for n ~ {round(fit.n)}: {Avrami(fit.k, round(fit.n)).mechanism}")
t_peak = ((fit.n - 1.0) / (fit.n * fit.k)) ** (1.0 / fit.n)
print(
    f"Heat-flow (dX/dt) maximum at t = [(n-1)/(n k)]^(1/n) = {t_peak:.0f} s; "
    f"rate there = {fit.rate(t_peak) * 100:.2f} %/s"
)

print("\nHalf-time versus crystallisation temperature (illustrative, n = 2.8 throughout)")
print(f"{'T_c [degC]':>10} {'t_1/2 [s]':>10} {'k [s^-n]':>10} {'t(X=0.95) [s]':>14}")
for tc, th in ((120, 25.0), (125, 75.0), (130, 240.0), (135, 900.0), (140, 4200.0)):
    a = avrami_from_half_time(th, 2.8)
    print(f"{tc:>10d} {th:>10.0f} {a.k:>10.2e} {a.time_for_fraction(0.95):>14.0f}")
print("\nWhat this means: n ~ 3 indicates (nearly) athermal nucleation of spherulites; a non-integer value is")
print("normal (mixed nucleation, size distribution). Near T_m the rate is limited by nucleation and falls")
print("steeply with T_c (Example 7) - a few kelvin change the cycle time of an injection-moulded part.")
