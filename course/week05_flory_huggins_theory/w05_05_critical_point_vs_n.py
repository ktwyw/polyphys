"""Elementary Polymer Physics - Week 5 - Example 5: the critical point phi_c and chi_c versus chain length.

The critical point is where the spinodal has its minimum: f'' = f''' = 0. For a polymer of N sites in
a one-site solvent
    phi_c = 1 / (1 + sqrt N) ~ N^(-1/2),      chi_c = (1/2) (1 + 1/sqrt N)^2 ~ 1/2 + 1/sqrt N.
Long chains phase-separate at very low polymer concentration and at chi only slightly above 1/2: the
theta condition chi = 1/2 is the critical point of an infinitely long chain. For a symmetric blend
(N_A = N_B = N) the same construction gives phi_c = 1/2 and chi_c = 2/N.
Reading: R&C Section 4.4; Hiemenz & Lodge Chapter 7.
"""

from polyphys.solutions import FloryHuggins, critical_point, spinodal_chi

print("Critical point of a polymer solution (N_B = 1)")
print(f"{'N':>8} {'phi_c':>9} {'N^-1/2':>9} {'chi_c':>8} {'1/2 + N^-1/2':>13} {'chi_c - 1/2':>12}")
for N in (1, 10, 100, 1000, 10**4, 10**5, 10**6):
    phi_c, chi_c = critical_point(N)
    print(f"{N:>8d} {phi_c:>9.5f} {N**-0.5:>9.5f} {chi_c:>8.5f} {0.5 + N**-0.5:>13.5f} {chi_c - 0.5:>12.2e}")
print("N = 1 is the regular solution (phi_c = 1/2, chi_c = 2). Already at N = 1000 the critical point")
print("sits at 3 % polymer and chi only 0.03 above theta.\n")

# check that phi_c really is the minimum of the spinodal chi_s(phi)
N = 1000
phi_c, chi_c = critical_point(N)
grid = [phi_c * (0.5 + i / 100) for i in range(101)]
phi_min = min(grid, key=lambda p: spinodal_chi(p, N))
print(f"Check for N = {N}: minimum of chi_s(phi) on a grid at phi = {phi_min:.4f} (phi_c = {phi_c:.4f}),")
print(f"chi_s(min) = {spinodal_chi(phi_min, N):.5f} (chi_c = {chi_c:.5f})")
fh = FloryHuggins(N, chi_c * 1.0001)
print(f"Just above chi_c the spinodal opens around phi_c: {tuple(round(p, 4) for p in fh.spinodal())}\n")

print("Symmetric blends N_A = N_B = N: chi_c = 2/N, phi_c = 1/2")
print(f"{'N':>8} {'chi_c (blend)':>14} {'chi_c - 1/2 (solution)':>23}")
for N in (10, 100, 1000, 10**4):
    print(f"{N:>8d} {critical_point(N, N)[1]:>14.2e} {critical_point(N)[1] - 0.5:>23.2e}")
print("\nIn a blend both components pay for being long, so chi_c itself falls as 1/N, whereas in a solution")
print("only the excess chi_c - 1/2 vanishes (as N^-1/2): the solvent keeps its full translational entropy.")
