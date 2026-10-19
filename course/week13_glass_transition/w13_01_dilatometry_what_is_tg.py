"""Elementary Polymer Physics - Week 13 - Example 1: what is Tg? Dilatometry and the two slopes.

On cooling, a polymer melt contracts with the liquid expansion coefficient alpha_l until the
segments can no longer rearrange on the time scale of the experiment; below that temperature
the "frozen" glass contracts only with the smaller alpha_g. Tg is defined as the intersection of
the two straight lines in specific volume v(T). We fit illustrative dilatometry data for atactic
polystyrene, choose the break point by least squares and check the Simha-Boyer rule
(alpha_l - alpha_g) Tg ~ 0.11.
Reading: Hiemenz & Lodge Chapter 12; R&C Chapter 8 (temperature dependence of dynamics); Strobl Chapter 6.
"""

import random

from polyphys.glass_transition import thermal_expansion_tg

# Illustrative dilatometry data for PS cooled at 1 K/min (consistent with v(25 C) = 0.952 cm^3/g,
# alpha_g = 2.0e-4 1/K, alpha_l = 5.5e-4 1/K, Tg = 373 K) with +-0.0003 cm^3/g scatter.
TG_TRUE, V_G = 373.0, 0.9663  # K, cm^3/g at Tg
SLOPE_G, SLOPE_L = 2.0e-4 * V_G, 5.5e-4 * V_G  # dv/dT [cm^3/(g K)]
rng = random.Random(13)
temps = [303.0 + 10.0 * i for i in range(16)]  # 30 ... 180 degC
vols = [V_G + (SLOPE_G if t < TG_TRUE else SLOPE_L) * (t - TG_TRUE) + rng.uniform(-3e-4, 3e-4) for t in temps]

print("Illustrative dilatometry of atactic polystyrene (cooling at 1 K/min)")
print(f"{'T [K]':>7} {'T [degC]':>9} {'v [cm^3/g]':>11} {'rho [g/cm^3]':>13}")
for t, v in zip(temps, vols):
    print(f"{t:>7.0f} {t - 273.15:>9.1f} {v:>11.4f} {1.0 / v:>13.4f}")


def line_fit(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxx = sum((a - mx) ** 2 for a in x)
    slope = sum((a - mx) * (b - my) for a, b in zip(x, y)) / sxx
    intercept = my - slope * mx
    sse = sum((b - slope * a - intercept) ** 2 for a, b in zip(x, y))
    return slope, intercept, sse


# Try every split point (at least 3 points per branch) and keep the one with the smallest total error.
print(f"\n{'split after T [K]':>17} {'Tg fit [K]':>10} {'SSE [cm^6/g^2]':>15}")
best = None
for k in range(3, len(temps) - 2):
    _, _, sse1 = line_fit(temps[:k], vols[:k])
    _, _, sse2 = line_fit(temps[k:], vols[k:])
    tg = thermal_expansion_tg(vols, temps, k)
    print(f"{temps[k - 1]:>17.0f} {tg:>10.1f} {sse1 + sse2:>15.2e}")
    if best is None or sse1 + sse2 < best[0]:
        best = (sse1 + sse2, k, tg)

_, k, tg = best
s_g, _, _ = line_fit(temps[:k], vols[:k])
s_l, _, _ = line_fit(temps[k:], vols[k:])
v_tg = sum(vols) / len(vols)  # any v near Tg is fine for converting slopes to coefficients
a_g, a_l = s_g / v_tg, s_l / v_tg
print(f"\nBest split: Tg = {tg:.1f} K = {tg - 273.15:.1f} degC (data generated with {TG_TRUE:.0f} K)")
print(f"  glass : dv/dT = {s_g:.2e} cm^3/(g K) -> alpha_g = {a_g:.2e} 1/K")
print(f"  melt  : dv/dT = {s_l:.2e} cm^3/(g K) -> alpha_l = {a_l:.2e} 1/K")
print(f"  Simha-Boyer: (alpha_l - alpha_g) Tg = {(a_l - a_g) * tg:.3f}  (empirical rule ~ 0.113)")
print(f"               alpha_l Tg            = {a_l * tg:.3f}  (empirical rule ~ 0.164)")
print("(Both 'rules' scatter by 20-30 % between polymers; PS sits on the high side.)")
print("\nWhat this means: Tg is not a phase transition with a latent heat; v(T) is continuous and only its")
print("slope (the expansion coefficient) jumps. The kink marks where the segmental relaxation time becomes")
print("longer than the experiment (~100 s), so the measured Tg depends on the cooling rate (Example 2).")
