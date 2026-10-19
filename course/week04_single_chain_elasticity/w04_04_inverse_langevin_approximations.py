"""Elementary Polymer Physics - Week 4 - Example 4: the inverse Langevin function - exact versus Cohen's approximation.

To get the force at a given extension we need L^-1(x/R_max), which has no closed form. The library
inverts L numerically (bisection). Cohen's Pade approximation L^-1(x) ~ x (3 - x^2)/(1 - x^2) is
what rubber-elasticity codes use because it keeps the right small-x limit (3 x) and the right
divergence at x -> 1. We quantify its error and the error of the plain series 3 x + 9 x^3 / 5.
Reading: R&C Section 2.6.2; Hiemenz & Lodge Section 7.6.
"""

from polyphys.single_chain import fjc_force, inverse_langevin, inverse_langevin_cohen

print(f"{'x = x/R_max':>11} {'exact L^-1':>11} {'Cohen':>8} {'error':>7} {'series 3x+9x^3/5':>17} {'error':>7}")
worst = (0.0, 0.0)
for i in range(1, 20):
    x = i / 20
    exact = inverse_langevin(x)
    cohen = inverse_langevin_cohen(x)
    series = 3 * x + 9 * x**3 / 5
    err_c = cohen / exact - 1
    if abs(err_c) > abs(worst[1]):
        worst = (x, err_c)
    print(f"{x:>11.2f} {exact:>11.4f} {cohen:>8.4f} {err_c:>+7.1%} {series:>17.4f} {series / exact - 1:>+7.1%}")
print(f"\nCohen's formula is never worse than {abs(worst[1]):.1%} (at x = {worst[0]:.2f}) and exact at both ends;")
print("the Taylor series is useless beyond x ~ 0.5 because it cannot diverge.")

# the same comparison expressed as forces on a real chain: polyethylene, 100 Kuhn segments
N, b, T = 100, 1.4, 300.0
print(f"\nForce on a PE chain (N = {N}, b = {b} nm) at {T:.0f} K, k T / b = {4.14 / b:.2f} pN")
print(f"{'x/R_max':>8} {'f exact [pN]':>13} {'f Cohen [pN]':>13}")
for frac in (0.1, 0.5, 0.8, 0.95, 0.99):
    f_exact = fjc_force(frac * N * b, N, b, T) * 1e12
    f_cohen = inverse_langevin_cohen(frac) * 4.14 / b  # L^-1 times k T / b in pN
    print(f"{frac:>8.2f} {f_exact:>13.2f} {f_cohen:>13.2f}")
print(
    "\nWhen you see 'inverse Langevin' in a finite-element rubber model (Arruda-Boyce) it is usually Cohen's formula."
)
