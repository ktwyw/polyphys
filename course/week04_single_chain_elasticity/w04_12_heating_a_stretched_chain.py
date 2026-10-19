"""Elementary Polymer Physics - Week 4 - Example 12: heating a stretched chain - the entropic force grows with T.

For a purely entropic chain the free energy is F = -T S(x), so at fixed extension the force is
proportional to absolute temperature, f = T (df/dT)_x, and the energetic part f_e = f - T (df/dT)_x
vanishes. Consequences: a chain held at fixed force contracts on heating (negative thermal expansion,
the Gough-Joule effect), and the work done on stretching is released as heat, Q = -T dS = W.
Real chains have a small energetic part, f_e / f = T d ln <R_0^2> / dT, from trans/gauche energies.
Reading: R&C Section 2.6 and Chapter 7 (thermoelasticity of networks); Hiemenz & Lodge Chapter 10.
"""

from polyphys.constants import K_B
from polyphys.single_chain import fjc_extension, fjc_force, wlc_extension

N, b = 100, 1.0  # flexible chain [Kuhn monomers, nm]
x = 50.0  # held at half its contour length [nm]
print(f"FJC (N = {N}, b = {b} nm) held at fixed extension x = {x:.0f} nm = 0.5 R_max")
print(f"{'T [K]':>6} {'f [pN]':>8} {'f/T [pN/K]':>11} {'T df/dT [pN]':>13} {'f_energy [pN]':>14}")
for T in (280.0, 300.0, 320.0, 340.0, 360.0):
    f = fjc_force(x, N, b, T)
    dfdT = (fjc_force(x, N, b, T + 0.5) - fjc_force(x, N, b, T - 0.5)) / 1.0  # numerical derivative
    f_e = f - T * dfdT
    print(f"{T:>6.0f} {f * 1e12:>8.3f} {f / T * 1e12:>11.5f} {T * dfdT * 1e12:>13.3f} {f_e * 1e12:>14.1e}")
print("f/T is constant: the force is entirely entropic and rises 1/300 per kelvin, i.e. +6.7 % from 300 to 320 K.\n")

# fixed force: the chain contracts on heating (it is the extension, not the force, that is held)
f = 5e-12  # 5 pN on the flexible chain, 10 pN on DNA
L, lp = 16400.0, 50.0  # lambda-DNA [nm]
print("Same chain held at a constant force (dead weight): heating shortens it")
print(f"{'T [K]':>6} {'FJC x [nm] @5 pN':>17} {'lambda-DNA x/L @0.1 pN':>23}")
for T in (280.0, 300.0, 320.0, 340.0):
    x_fjc = fjc_extension(f, N, b, T)
    x_dna = wlc_extension(0.1e-12, L, lp, T)
    print(f"{T:>6.0f} {x_fjc:>17.2f} {x_dna / L:>23.4f}")
dx = (fjc_extension(f, N, b, 301.0) - fjc_extension(f, N, b, 299.0)) / 2.0
x300 = fjc_extension(f, N, b, 300.0)
print(f"Linear expansion coefficient (1/x) dx/dT = {dx / x300:.2e} 1/K: negative (-1/T = {-1 / 300:.2e} 1/K")
print("in the linear-spring limit; smaller in magnitude here because 5 pN already exceeds k T / b).")
print("(We kept l_p of DNA fixed; in reality l_p itself falls slightly with T, a small energetic effect.)\n")

# the heat released on stretching = the work done (ideal entropic chain: dU = 0)
T = 300.0
kT = K_B * T
n = 400
w = sum(fjc_force((i + 0.5) * x / n, N, b, T) * (x / n) * 1e-9 for i in range(n))  # midpoint rule [J]
print(f"Stretching the FJC isothermally to 0.5 R_max at {T:.0f} K: W = {w / kT:.1f} k T = {w:.2e} J")
print(f"Heat given to the bath Q = -T dS = W = {w / kT:.1f} k T; internal energy change dU = 0.")
print("A rubber band does the same with ~1e20 strands: it warms when stretched fast (adiabatically).\n")

# energetic contribution of real chains (approximate literature values)
print("Energetic fraction of the force in real networks, f_e/f = T d ln<R_0^2>/dT (approximate):")
print(f"{'polymer':<22} {'f_e/f':>6}  origin")
for name, fe, why in [
    ("natural rubber (PI)", 0.15, "gauche states slightly favoured -> coil expands on heating"),
    ("PDMS", 0.25, "Si-O-Si bond-angle energetics; C_inf rises with T"),
    ("polyethylene", -0.40, "trans is the low-energy state; heating adds gauche -> coil shrinks"),
]:
    print(f"{name:<22} {fe:>+6.2f}  {why}")
print("\nEven for these chains the entropic part dominates (|f_e/f| < 0.5): stretching a polymer is mainly")
print("about removing conformations, not about straining bonds. This is why rubber stiffens when heated.")
