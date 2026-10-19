"""Elementary Polymer Physics - Week 9 - Example 3: asymmetric blends (N_A != N_B).

When the two chains have different lengths the critical point moves towards the long-chain-poor
side and chi_c rises above 2/N of the longer chain:
    phi_c = sqrt(N_B) / (sqrt(N_A) + sqrt(N_B)),    chi_c = (1/sqrt(N_A) + 1/sqrt(N_B))^2 / 2
The polymer-solution limit N_B = 1 (Week 5) is the extreme case: phi_c ~ 1/sqrt(N_A) and chi_c ~ 1/2.
Reading: R&C Section 4.4 (Eq. 4.47-4.48).
"""

from polyphys.blends import blend_binodal, blend_spinodal, critical_chi, critical_composition

print("Critical point of a blend as N_B is varied at fixed N_A = 1000:")
print(f"{'N_A':>6} {'N_B':>6} {'phi_c (A)':>10} {'chi_c':>9} {'chi_c N_A':>10}  comment")
for n_b in [1000, 300, 100, 30, 10, 1]:
    phi_c, chi_c = critical_composition(1000, n_b), critical_chi(1000, n_b)
    comment = "symmetric blend: chi_c = 2/N" if n_b == 1000 else ("polymer solution: chi_c -> 1/2" if n_b == 1 else "")
    print(f"{1000:>6} {n_b:>6} {phi_c:>10.4f} {chi_c:>9.5f} {chi_c * 1000:>10.1f}  {comment}")
print("\nShorter B chains (or solvent) carry more mixing entropy per site, so a larger chi is tolerated; the")
print("critical composition shifts to a low fraction of the long component A.")

# --- coexistence at a fixed chi for a 200/1000 blend
n_a, n_b, chi = 200, 1000, 0.02
phi_c, chi_c = critical_composition(n_a, n_b), critical_chi(n_a, n_b)
b_lo, b_hi = blend_binodal(n_a, n_b, chi)
s_lo, s_hi = blend_spinodal(n_a, n_b, chi)
print(f"\nBlend N_A = {n_a}, N_B = {n_b} at chi = {chi}: chi_c = {chi_c:.4f}, phi_c = {phi_c:.3f} (fraction of A)")
print(f"  binodal:  phi_A' = {b_lo:.4f}   phi_A'' = {b_hi:.4f}")
print(f"  spinodal: phi_A' = {s_lo:.4f}   phi_A'' = {s_hi:.4f}")
print("  The A-poor phase is almost pure B (long chains tolerate very few short A chains), whereas the")
print("  A-rich phase still dissolves a few percent of B: the phase diagram is strongly skewed.")

# --- lever rule for an overall composition inside the two-phase region
phi_0 = 0.5
w_hi = (phi_0 - b_lo) / (b_hi - b_lo)  # volume fraction of the A-rich phase
print(f"\nOverall phi_A = {phi_0}: lever rule gives {w_hi:.1%} of the volume in the A-rich phase (phi_A = {b_hi:.3f})")
print(f"and {1 - w_hi:.1%} in the B-rich phase (phi_A = {b_lo:.4f}).")
