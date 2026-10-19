"""Elementary Polymer Physics - Week 4 - Example 2: force-extension of the Gaussian chain and where it fails.

The Gaussian spring f = 3 k T x / (N b^2) predicts a force that grows linearly for ever, and a chain
that could be stretched beyond its own contour length R_max = N b - nonsense. The Gaussian
distribution is only the small-x limit of the true (freely jointed) statistics. We compare the
Gaussian force with the exact freely jointed chain (inverse Langevin) at increasing extension.
Reading: R&C Sections 2.6 and 2.6.2; Hiemenz & Lodge Section 7.6.
"""

from polyphys.single_chain import fjc_force, gaussian_extension, gaussian_force

N, b, T = 100, 1.0, 300.0  # Kuhn monomers, Kuhn length [nm], temperature [K]
r_max = N * b  # contour length [nm]
r0 = b * N**0.5  # rms end-to-end distance [nm]
print(f"Chain: N = {N}, b = {b} nm -> R_0 = {r0:.1f} nm, R_max = {r_max:.0f} nm, R_0/R_max = {r0 / r_max:.2f}\n")

print(f"{'x/R_max':>8} {'x/R_0':>6} {'f Gaussian [pN]':>16} {'f FJC [pN]':>11} {'Gaussian error':>15}")
for frac in (0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99):
    x = frac * r_max
    fg = gaussian_force(x, N, b, T) * 1e12  # N -> pN
    ff = fjc_force(x, N, b, T) * 1e12
    print(f"{frac:>8.2f} {x / r0:>6.1f} {fg:>16.3f} {ff:>11.3f} {fg / ff - 1:>+15.1%}")

print("\nThe Gaussian spring is within 10 % of the exact result up to x ~ 0.3 R_max, i.e. x ~ 3 R_0.")
print("Beyond that the finite extensibility of the chain makes the true force diverge as x -> R_max,")
print("while the Gaussian force at x = R_max is only 3 k T / b (a finite number).")

f_pn = 3 * 4.14 / b  # 3 k T / b in pN (k T = 4.14 pN nm at 300 K)
print(
    f"\nAt f = {f_pn:.1f} pN the Gaussian model predicts x = {gaussian_extension(f_pn * 1e-12, N, b, T):.0f} nm = R_max."
)
print(
    f"At f = {10 * f_pn:.0f} pN it predicts x = {gaussian_extension(10 * f_pn * 1e-12, N, b, T):.0f} nm = 10 R_max - impossible."
)
print("Rule: trust the Gaussian (linear) spring only while x << R_max, equivalently f << k T / b.")
