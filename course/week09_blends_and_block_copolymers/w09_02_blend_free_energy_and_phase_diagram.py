"""Elementary Polymer Physics - Week 9 - Example 2: blend free energy and the chi-phi phase diagram.

For a symmetric blend (N_A = N_B = N) the Flory-Huggins free energy per site
    f/kT = (phi/N) ln phi + ((1-phi)/N) ln(1-phi) + chi phi (1-phi)
is convex for chi N < 2 and develops two minima above. The common tangent gives the binodal
(coexisting compositions), the inflection points d2f/dphi2 = 0 give the spinodal, and the two
curves meet at the critical point (phi_c = 1/2, chi_c = 2/N). Saves blend_free_energy.png and
blend_phase_diagram.png. Reading: R&C Sections 4.3-4.4.

# requires: matplotlib
"""

import matplotlib.pyplot as plt

from polyphys import viz
from polyphys.blends import blend_free_energy, critical_chi, phase_diagram

N = 100  # sites per chain for both components
chi_c = critical_chi(N, N)
print(f"Symmetric blend, N = {N}: chi_c = 2/N = {chi_c:.4f} (chi_c N = 2)\n")

chi_values = [chi_c * x for x in (1.2, 1.5, 2.0, 3.0)]
print(f"{'chi':>8} {'chi N':>6} {'binodal phi_lo':>15} {'binodal phi_hi':>15} {'spinodal lo':>12} {'spinodal hi':>12}")
for chi, b_lo, b_hi, s_lo, s_hi in phase_diagram(N, N, chi_values):
    print(f"{chi:>8.4f} {chi * N:>6.1f} {b_lo:>15.4f} {b_hi:>15.4f} {s_lo:>12.4f} {s_hi:>12.4f}")
print("\nThe binodal lies outside the spinodal: between them the blend is metastable (nucleation and growth),")
print("inside the spinodal it is unstable and decomposes spontaneously (Example 6).")

# --- free-energy curves: subtract the straight line through f(0) = f(1) = 0 is not needed (already zero)
phis = [i / 200 for i in range(1, 200)]
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for chi_n in (1.0, 2.0, 2.5, 3.0):
    chi = chi_n / N
    ax.plot(phis, [blend_free_energy(p, N, N, chi) * 1e3 for p in phis], label=f"chi N = {chi_n:.1f}")
ax.axhline(0, color="grey", lw=0.6)
ax.set(xlabel="volume fraction of A, phi", ylabel="f / kT per site  (x 1e-3)", title=f"Flory-Huggins blend, N = {N}")
ax.legend()
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("blend_free_energy.png", dpi=130)
print("Saved blend_free_energy.png")

# --- phase diagram in the chi-phi plane (viz draws binodal + spinodal; the y axis is inverted: hot at the top)
fig, ax = plt.subplots(figsize=(6.0, 4.5))
viz.phase_diagram_chart(ax, N=N, N_B=N, chi_max=3.0 / N)
ax.set(title=f"Symmetric blend N_A = N_B = {N}: binodal and spinodal")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig("blend_phase_diagram.png", dpi=130)
print("Saved blend_phase_diagram.png")
print("\nNote the scale of f/kT: ~1e-3 per site. Mixing free energies of polymers are tiny, which is why")
print("small interaction energies or small deuteration effects decide miscibility.")
