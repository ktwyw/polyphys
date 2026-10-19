"""Elementary Polymer Physics - Week 5 - Example 6: the spinodal - the limit of local stability.

Setting the curvature of the free energy to zero gives the spinodal
    chi_s(phi) = (1/2) [1/(N phi) + 1/(1 - phi)].
Inside the spinodal (chi > chi_s) a homogeneous solution is unstable to infinitesimal composition
fluctuations and demixes everywhere at once (spinodal decomposition, a bicontinuous pattern); the
growth rate of the fluctuations scales with the depth -f''. With chi(T) = A + B/T the spinodal
becomes a curve T_s(phi) = B / (chi_s(phi) - A) in the temperature-composition plane.
Reading: R&C Section 4.4; Hiemenz & Lodge Chapter 7; Strobl, The Physics of Polymers, Chapter 3.
"""

from polyphys.blends import second_derivative
from polyphys.constants import KELVIN_OFFSET
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import critical_point, spinodal_chi, spinodal_compositions

N = 1000
phi_c, chi_c = critical_point(N)
print(f"Spinodal of a polymer solution with N = {N} (phi_c = {phi_c:.4f}, chi_c = {chi_c:.4f})")
print(f"{'phi':>7} {'chi_s(phi)':>11} {'1/(2 N phi)':>12} {'1/(2(1-phi))':>13}")
for phi in (0.001, 0.005, 0.01, 0.02, phi_c, 0.05, 0.1, 0.2, 0.4, 0.6):
    print(f"{phi:>7.4f} {spinodal_chi(phi, N):>11.4f} {0.5 / (N * phi):>12.4f} {0.5 / (1 - phi):>13.4f}")
print("At low phi the polymer translational entropy (1/(2 N phi)) stabilises; at high phi the solvent")
print("term does. The minimum between them is the critical point.\n")

print("Spinodal compositions for increasing chi (deeper quench)")
print(f"{'chi':>6} {'phi_s lo':>9} {'phi_s hi':>9} {'d2f at phi_c':>12}")
for chi in (0.533, 0.54, 0.55, 0.6, 0.7, 0.8, 1.0):
    lo, hi = spinodal_compositions(N, chi)
    print(f"{chi:>6.3f} {lo:>9.5f} {hi:>9.4f} {second_derivative(phi_c, N, 1, chi):>12.4f}")
print("The unstable window widens rapidly, and the driving force -f'' (initial growth rate) grows")
print("linearly with chi - chi_s.\n")

# in temperature: PS (1000 kg/mol, N ~ 8600 sites) in cyclohexane with the library chi(T)
model = CHI_PARAMETERS[("PS", "cyclohexane")]
N_ps = 1.0e6 * 0.93 / 108.7  # M v_bar / V_1
phi_c, chi_c = critical_point(N_ps)
print(f"PS 1000 kg/mol in cyclohexane (N = {N_ps:.0f} sites), chi = {model.A} + {model.B}/T")
print(f"{'phi':>6} {'chi_s':>7} {'T_s [degC]':>11}")
for phi in (0.002, 0.005, phi_c, 0.02, 0.05, 0.1, 0.2):
    chi_s = spinodal_chi(phi, N_ps)
    t_s = model.B / (chi_s - model.A)
    print(f"{phi:>6.3f} {chi_s:>7.4f} {t_s - KELVIN_OFFSET:>11.1f}")
print("(Cyclohexane freezes at 6.5 degC, so only the top of this curve is accessible.)")
print("A solution cooled below T_s at its composition decomposes spontaneously; between T_s and the")
print("binodal (cloud point, Example 7) it is metastable and needs nucleation.")
