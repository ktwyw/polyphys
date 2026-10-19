"""Elementary Polymer Physics - Week 14 - Example 7: the Lauritzen-Hoffman growth-rate bell curve.

Spherulites grow by depositing chain stems on the crystal growth face. Two factors compete:
transport, exp[-U*/(R (T - T_inf))] with T_inf = Tg - 30 K, which vanishes on approaching the glass,
and secondary nucleation, exp[-K_g/(T dT f)], which vanishes at T_m^0 (dT = T_m^0 - T, f = 2T/(T + T_m^0)).
The product is a bell-shaped G(T) with its maximum roughly midway between Tg and T_m. We fit K_g and G_0
from illustrative iPP growth rates (the classic "LH plot"), back out the surface-energy product
sigma sigma_e, and draw the bell curve.
Reading: Hoffman & Miller, Polymer 38, 3151 (1997); Strobl Chapter 4; Hiemenz & Lodge Chapter 13.
"""

import math
import random

from polyphys.constants import K_B, R_GAS
from polyphys.crystallization import lauritzen_hoffman_growth, nucleation_constant

TM0, TG, U = 460.0, 263.0, 6280.0  # iPP: K, K, J/mol
B0, DH_V = 0.626, 1.96e8  # stem width [nm], enthalpy of fusion per crystal volume [J/m^3]
T_INF = TG - 30.0

# Illustrative growth rates (optical microscopy) generated with K_g = 3.0e5 K^2 (regime II), +-5 % scatter.
KG_TRUE = 3.0e5
G0_TRUE = 2.0 / 60.0 * 1e-6 / lauritzen_hoffman_growth(403.15, TM0, TG, 1.0, KG_TRUE, U)  # 2 um/min at 130 degC
rng = random.Random(7)
tcs = [393.15, 398.15, 403.15, 408.15, 413.15, 418.15]
gs = [lauritzen_hoffman_growth(t, TM0, TG, G0_TRUE, KG_TRUE, U) * (1.0 + rng.uniform(-0.05, 0.05)) for t in tcs]

xs, ys = [], []
print(f"{'T_c [degC]':>10} {'G [um/min]':>11} {'x = 1/(T dT f) [1/K^2]':>23} {'y = ln G + U*/R(T-T_inf)':>25}")
for t, g in zip(tcs, gs):
    f = 2.0 * t / (t + TM0)
    x = 1.0 / (t * (TM0 - t) * f)
    y = math.log(g) + U / (R_GAS * (t - T_INF))
    xs.append(x)
    ys.append(y)
    print(f"{t - 273.15:>10.0f} {g * 6e7:>11.3f} {x:>23.3e} {y:>25.3f}")
n = len(xs)
mx, my = sum(xs) / n, sum(ys) / n
slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
kg = -slope
g0 = math.exp(my - slope * mx)
sig_sige = kg * DH_V * K_B / (2.0 * B0 * 1e-9 * TM0)  # regime II: j = 2
print(f"\nLH plot slope: K_g = {kg:.3e} K^2, G_0 = {g0:.2e} m/s")
print(f"Regime II (j = 2): sigma sigma_e = K_g dH_v k_B / (2 b_0 T_m^0) = {sig_sige * 1e6:.0f} x 1e-6 J^2/m^4")
print(
    f"  with the lateral surface energy sigma = 0.0115 J/m^2 -> fold surface energy sigma_e = {sig_sige / 0.0115:.3f} J/m^2"
)
print(
    f"  check: nucleation_constant('II', 0.0115, {sig_sige / 0.0115:.3f}, ...) = "
    f"{nucleation_constant('II', 0.0115, sig_sige / 0.0115, B0, DH_V, TM0):.3e} K^2"
)

print("\nThe bell curve G(T) from the fitted parameters")
temps = [T_INF + 5.0 + 5.0 * i for i in range(int((TM0 - T_INF) / 5.0))]
gvals = [lauritzen_hoffman_growth(t, TM0, TG, g0, kg, U) for t in temps]
gmax = max(gvals)
t_max = temps[gvals.index(gmax)]
for i, (t, g) in enumerate(zip(temps, gvals)):
    if i % 4 == 1:  # print every 20 K
        bar = "#" * int(round(40 * g / gmax))
        print(f"{t - 273.15:>7.0f} degC {g * 6e7:>10.2e} um/min  {bar}")
print(
    f"Maximum G = {gmax * 6e7:.0f} um/min at {t_max - 273.15:.0f} degC; (T_max - T_inf)/(T_m^0 - T_inf) = "
    f"{(t_max - T_INF) / (TM0 - T_INF):.2f}"
)
print("\nWhat this means: iPP crystallises fastest near 85 degC, far below the melting point; close to T_m")
print("growth practically stops, and below Tg the chains are frozen. Quenching fast through the bell curve")
print("(thin films, chill rolls) gives a low-crystallinity, more transparent product.")
