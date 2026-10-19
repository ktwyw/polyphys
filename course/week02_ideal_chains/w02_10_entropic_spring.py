"""Elementary Polymer Physics - Week 2 - Example 10: where the entropic spring comes from - counting walks.

Take a one-dimensional chain of N steps of +-b. The number of conformations with end-to-end
distance x is the binomial coefficient W(x) = N! / [((N + x/b)/2)! ((N - x/b)/2)!], and the
entropy is S = k_B ln W. Stirling's formula turns ln W into a parabola, S(x) = S(0) - k_B x^2 / (2 N b^2),
so F = -T S is a harmonic spring with k = k_B T / (N b^2) (3 k_B T / (N b^2) in 3D). We count exactly
and compare - the force is purely entropic and proportional to T.
Reading: R&C Sections 2.5-2.6; Hiemenz & Lodge Section 7.6; Dill & Bromberg, Molecular Driving Forces, Ch. 33.
"""

import math

from polyphys.constants import K_B
from polyphys.ideal_chain import entropic_spring_constant
from polyphys.polymers import POLYMERS


def ln_w(N, n_plus):
    """ln of the binomial coefficient N! / (n+! n-!), via log-gamma (exact for integers)."""
    return math.lgamma(N + 1) - math.lgamma(n_plus + 1) - math.lgamma(N - n_plus + 1)


N = 100  # steps of length b = 1
print(f"1D chain of N = {N} steps: entropy relative to x = 0, in units of k_B\n")
print(f"{'x / b':>6} {'x / N b':>8} {'W(x)':>11} {'S - S0 exact':>13} {'Gaussian -x^2/2N':>17} {'error':>8}")
for x in (0, 10, 20, 40, 60, 80, 90, 100):
    s_exact = ln_w(N, (N + x) // 2) - ln_w(N, N // 2)
    s_gauss = -(x**2) / (2.0 * N)
    w = math.exp(ln_w(N, (N + x) // 2))
    err = "" if x == 0 else f"{100 * (s_gauss - s_exact) / s_exact:>7.1f}%"
    print(f"{x:>6} {x / N:>8.2f} {w:>11.3e} {s_exact:>13.3f} {s_gauss:>17.3f} {err:>8}")
print("\nThe parabola is excellent up to x ~ N b / 3; at full extension only ONE conformation is left")
print("(W = 1) and the Gaussian underestimates the entropy loss: real chains stiffen (Langevin, Week 4).\n")

# The 3D spring constant for real chains and the temperature dependence
T = 300.0
print(f"3D entropic spring constants at {T:.0f} K, k = 3 k_B T / (N b^2):")
print(f"{'chain':<34} {'N_K':>7} {'b [nm]':>7} {'k [pN/nm]':>10} {'f at x = R_0 [pN]':>18}")
for name, p, m in [
    ("PE, 100 kg/mol", POLYMERS["PE"], 1.0e5),
    ("PS, 100 kg/mol", POLYMERS["PS"], 1.0e5),
    ("PS, 1000 kg/mol", POLYMERS["PS"], 1.0e6),
    ("PDMS, 10 kg/mol", POLYMERS["PDMS"], 1.0e4),
]:
    n = p.kuhn_segments(m)
    k = entropic_spring_constant(n, p.kuhn_length, T) * 1e3  # N/m -> pN/nm
    print(f"{name:<34} {n:>7.0f} {p.kuhn_length:>7.2f} {k:>10.4f} {k * p.end_to_end_distance(m):>18.3f}")
print("A C-C bond, by comparison, is an energetic spring of ~500 N/m = 5e5 pN/nm: some ten million")
print("times stiffer. Entropic springs are soft, and they get softer the longer the chain.\n")

ps, m = POLYMERS["PS"], 1.0e5
print("Temperature dependence at fixed extension x = R_0 (PS 100 kg/mol):")
print(f"{'T [K]':>6} {'k_B T [pN nm]':>14} {'f [pN]':>8}")
for t in (250.0, 300.0, 350.0, 400.0):
    f = entropic_spring_constant(ps.kuhn_segments(m), ps.kuhn_length, t) * ps.end_to_end_distance(m) * 1e12 * 1e-9
    print(f"{t:>6.0f} {K_B * t * 1e21:>14.3f} {f:>8.3f}")
print("f is proportional to T: heat a stretched rubber band and it contracts - the opposite of a metal")
print("spring, and the signature of entropic elasticity (Week 4 and the rubber-elasticity weeks).")
