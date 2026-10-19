"""Elementary Polymer Physics - Week 9 - Example 6: stable, metastable and unstable blends; quench depth.

After a quench into the two-phase region a blend demixes in one of two ways:
  between binodal and spinodal (d2f/dphi2 > 0): metastable, needs a nucleus -> nucleation and growth;
  inside the spinodal (d2f/dphi2 < 0): unstable to infinitesimal fluctuations -> spinodal decomposition.
Linearised Cahn-Hilliard-de Gennes theory: modes with q < q_c grow, the fastest at
q_m^2 = |f''| / (2 kappa) with the de Gennes gradient coefficient kappa = b^2 / (36 phi (1-phi)) per site.
Reading: R&C Section 4.6; Strobl "The Physics of Polymers" Section 3.4; de Gennes J. Chem. Phys. 72, 4756 (1980).
"""

import math

from polyphys.blends import (
    blend_binodal,
    blend_spinodal,
    blend_spinodal_chi,
    critical_chi,
    decomposition_mechanism,
    second_derivative,
)

N, b = 1000, 0.7  # symmetric blend, sites per chain and segment length [nm]
chi_c = critical_chi(N, N)
chi = 1.5 * chi_c
bin_lo, bin_hi = blend_binodal(N, N, chi)
sp_lo, sp_hi = blend_spinodal(N, N, chi)
print(f"Symmetric blend N = {N} quenched to chi = {chi:.4f} (chi N = {chi * N:.1f}, chi_c N = 2)")
print(f"  binodal  phi = {bin_lo:.3f} / {bin_hi:.3f}     spinodal  phi = {sp_lo:.3f} / {sp_hi:.3f}\n")

print(f"{'phi':>6} {'d2f/dphi2 [kT/site]':>20}  mechanism")
for phi in (0.03, 0.06, 0.10, 0.15, 0.20, 0.30, 0.50):
    print(f"{phi:>6.2f} {second_derivative(phi, N, N, chi):>20.2e}  {decomposition_mechanism(phi, N, N, chi)}")
print("Off-critical blends (phi between binodal and spinodal) must nucleate droplets of the minority")
print("phase; near phi = 1/2 the blend is unstable and forms an interconnected (bicontinuous) structure.\n")

# --- quench depth at the critical composition: fastest-growing wavelength (linear theory)
phi = 0.5
rg = b * math.sqrt(N / 6.0)
kappa = b**2 / (36.0 * phi * (1.0 - phi))  # kT nm^2 per site
chi_s = blend_spinodal_chi(phi, N, N)
print(f"Spinodal decomposition at phi = 0.5 (R_g = {rg:.1f} nm, kappa = {kappa:.4f} kT nm^2 per site)")
print(f"{'chi / chi_s':>11} {'quench depth':>13} {'q_m [1/nm]':>11} {'Lambda_m [nm]':>14} {'Lambda_m / R_g':>15}")
for ratio in (1.02, 1.05, 1.1, 1.2, 1.5, 2.0, 3.0):
    fpp = second_derivative(phi, N, N, ratio * chi_s)  # negative inside the spinodal
    q_m = math.sqrt(-fpp / (2.0 * kappa))
    lam = 2.0 * math.pi / q_m
    print(f"{ratio:>11.2f} {ratio - 1:>13.2f} {q_m:>11.4f} {lam:>14.0f} {lam / rg:>15.1f}")
print("\nQuench depth epsilon = chi/chi_s - 1. The initial pattern wavelength scales as epsilon^(-1/2): it diverges")
print("at the spinodal and shrinks towards a few R_g for deep quenches (where q_m R_g > 1 and the square-")
print("gradient kappa is only a rough approximation of the full RPA).")
print("Light scattering sees the spinodal ring at q_m; later the pattern coarsens (Lambda ~ t^(1/3) by diffusion,")
print("~ t once hydrodynamic flow of the bicontinuous structure takes over).")
