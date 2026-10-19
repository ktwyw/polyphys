"""Elementary Polymer Physics - Week 14 - Example 4: spherulite growth and the Avrami constant.

Under a polarising microscope spherulites appear as Maltese crosses whose radius grows linearly,
r = G (t - t_n), at a rate G set by the crystallisation temperature. With N nuclei per unit volume all
present at t = 0 (athermal nucleation), Avrami's n = 3 constant is k = (4 pi/3) N G^3, and the final
spherulite size is ~ N^(-1/3). We fit illustrative growth data for iPP at 130 degC, predict the
half-time and show what a nucleating (clarifying) agent does.
Reading: Hiemenz & Lodge Chapter 13; Strobl Chapter 4; Bassett, Principles of Polymer Morphology.
"""

import math
import random

from polyphys.crystallization import Avrami, avrami_rate_constant_spherulites, spherulite_radius

# Illustrative optical-microscopy data: G = 2.0 um/min, t_n = 20 s, +-0.3 um reading error.
G_TRUE, TN_TRUE = 2.0 / 60.0, 20.0  # um/s, s
rng = random.Random(4)
times = [60.0 * i for i in range(1, 9)]  # s
radii = [spherulite_radius(G_TRUE, t, TN_TRUE) + rng.uniform(-0.3, 0.3) for t in times]

n = len(times)
mt, mr = sum(times) / n, sum(radii) / n
G = sum((t - mt) * (r - mr) for t, r in zip(times, radii)) / sum((t - mt) ** 2 for t in times)
t_n = mt - mr / G
print("Illustrative spherulite radius, iPP at T_c = 130 degC")
print(f"{'t [s]':>6} {'r [um]':>7} {'fit [um]':>9}")
for t, r in zip(times, radii):
    print(f"{t:>6.0f} {r:>7.2f} {G * (t - t_n):>9.2f}")
print(f"Growth rate G = {G * 60:.2f} um/min = {G * 1e-6:.2e} m/s, nucleation time t_n = {t_n:.0f} s")

# Nucleation density from the final (impinged) spherulite size: one nucleus per volume pi d^3 / 6.
D_FINAL = 18e-6  # m, mean final spherulite diameter (illustrative)
N = 6.0 / (math.pi * D_FINAL**3)
k = avrami_rate_constant_spherulites(G * 1e-6, N)
av = Avrami(k, 3.0)
print(
    f"\nFinal spherulite diameter {D_FINAL * 1e6:.0f} um -> nucleation density N = {N:.2e} m^-3 "
    f"= {N * 1e-9:.1e} per mm^3"
)
print(f"Avrami n = 3: k = (4 pi/3) N G^3 = {k:.2e} s^-3, t_1/2 = {av.half_time:.0f} s (DSC in Example 3: ~240 s)")

print("\nEffect of a nucleating agent (same G, more nuclei)")
print(f"{'N / N_0':>8} {'N [m^-3]':>10} {'d [um]':>7} {'t_1/2 [s]':>10}")
for factor in (1, 10, 100, 1000):
    nn = N * factor
    a = Avrami(avrami_rate_constant_spherulites(G * 1e-6, nn), 3.0)
    print(f"{factor:>8d} {nn:>10.2e} {(6.0 / (math.pi * nn)) ** (1 / 3) * 1e6:>7.1f} {a.half_time:>10.0f}")
print("\nWhat this means: G is a material property at a given T_c, while N is controlled by additives and")
print("thermal history. 1000x more nuclei shrink spherulites 10x (towards the wavelength of light, the route to")
print("'clarified' PP) and speed crystallisation 10x - shorter moulding cycles and better transparency.")
