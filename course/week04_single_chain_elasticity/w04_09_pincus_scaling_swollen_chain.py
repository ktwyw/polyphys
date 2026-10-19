"""Elementary Polymer Physics - Week 4 - Example 9: Pincus scaling - stretching a swollen chain in a good solvent.

In a good solvent a chain under force is a string of tension blobs of size xi = k T / f, each a
self-avoiding walk of g = (xi/b)^(1/nu) monomers. The extension is x = (N/g) xi = N b (f b / k T)^(1/nu - 1)
(Pincus 1976): with nu = 0.588 the force grows as x^(1/0.70) = x^1.43, NOT linearly as for the ideal
(Gaussian) chain. The nonlinear regime lies between k T / R_F and k T / b.
Reading: R&C Section 3.2.1; Pincus, Macromolecules 9, 386 (1976).
"""

from polyphys.constants import FLORY_EXPONENT_GOOD as NU
from polyphys.constants import K_B
from polyphys.real_chain import excluded_volume, flory_radius, pincus_extension
from polyphys.single_chain import gaussian_extension, thermal_force_scale

N, b, T = 1000, 1.0, 300.0  # Kuhn monomers, Kuhn length [nm], K
chi = 0.0  # athermal solvent: v = b^3
v = excluded_volume(chi, b)
r_f = flory_radius(N, b, v)  # Flory radius b N^(3/5) [nm]
r_0 = b * N**0.5  # ideal size [nm]
f_lo, f_hi = thermal_force_scale(r_f, T), thermal_force_scale(b, T)
print(f"N = {N}, b = {b} nm, athermal solvent: R_F = {r_f:.0f} nm (ideal R_0 = {r_0:.0f} nm)")
print(f"Pincus regime between k T / R_F = {f_lo * 1e12:.3f} pN and k T / b = {f_hi * 1e12:.2f} pN")
print(f"Pincus exponent 1/nu - 1 = {1 / NU - 1:.3f} (extension ~ f^0.70), Gaussian exponent = 1\n")

print(f"{'f [pN]':>7} {'x Pincus [nm]':>14} {'x/R_max':>8} {'x Gaussian [nm]':>16} {'x linear-swollen [nm]':>22}")
for f_pn in (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0):
    f = f_pn * 1e-12
    x_p = pincus_extension(N, b, f, T, NU)
    x_g = gaussian_extension(f, N, b, T)  # ideal spring 3 k T / (N b^2)
    x_lin = r_f**2 * f * 1e-9 / (K_B * T)  # linear response of the swollen coil, k ~ k T / R_F^2
    flag = "" if f_lo <= f <= f_hi else "  (outside Pincus range)"
    print(f"{f_pn:>7.2f} {x_p:>14.0f} {x_p / (N * b):>8.3f} {x_g:>16.0f} {x_lin:>22.0f}{flag}")

print("\nAt f ~ k T / R_F the Pincus and linear-swollen extensions agree (~R_F): the chain starts to")
print("deform. Because the swollen coil is larger than the ideal one it is also SOFTER at low force.")
print("Between the two crossover forces the extension rises more slowly than linearly (x ~ f^0.70):")
print("stretching exposes fewer monomer contacts, so part of the work is paid back as excluded-volume")
print("free energy. Beyond k T / b the Pincus formula overshoots R_max and the Langevin regime takes over.")
