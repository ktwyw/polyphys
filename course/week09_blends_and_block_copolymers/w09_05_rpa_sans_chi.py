"""Elementary Polymer Physics - Week 9 - Example 5: RPA structure factor and chi from SANS.

In the one-phase region a blend scatters because of thermal composition fluctuations. The
random-phase approximation (de Gennes) gives, per lattice site,
    1/S(q) = 1/(phi N_A P_A(q)) + 1/((1-phi) N_B P_B(q)) - 2 chi,     P = Debye function
so chi is read directly from absolute small-angle neutron scattering (one component deuterated).
1/S(0) falls linearly with 1/T and extrapolates to zero at the spinodal temperature.
Reading: R&C Section 4.5 (Eq. 4.80); Hiemenz & Lodge Section 8.8; Bates et al. Macromolecules 1988.
"""

import random

from polyphys._solvers import linear_fit
from polyphys.polymers import CHI_PARAMETERS
from polyphys.scattering import debye_form_factor, fit_ornstein_zernike, ornstein_zernike, rpa_blend_structure_factor

# Illustrative d-PS / PVME-like blend (LCST): chi(T) = A + B/T with B < 0
model = CHI_PARAMETERS[("PS", "PVME")]
N_A, N_B, phi, b = 1000, 1500, 0.20, 0.70  # sites per chain, volume fraction of d-PS, segment length [nm]
rg_a, rg_b = b * (N_A / 6) ** 0.5, b * (N_B / 6) ** 0.5
print(f"Blend: N_dPS = {N_A}, N_PVME = {N_B}, phi_dPS = {phi}, R_g = {rg_a:.1f} and {rg_b:.1f} nm")
print(f"'True' chi(T) = {model.A} + ({model.B})/T  (used only to generate the illustrative data)\n")

rng = random.Random(9)
qs = [0.01 * i for i in range(2, 31)]  # 0.02 - 0.30 1/nm, a typical SANS window
temperatures = [380.0, 390.0, 400.0, 410.0, 420.0]


def known_part(q: float) -> float:
    """The chi-independent (ideal-mixing) part of 1/S(q)."""
    return 1.0 / (phi * N_A * debye_form_factor(q, rg_a)) + 1.0 / ((1 - phi) * N_B * debye_form_factor(q, rg_b))


print(f"{'T [K]':>6} {'chi true':>10} {'chi fitted':>11} {'S(0) fitted':>12} {'1/S(0)':>9}")
fitted = []
for t in temperatures:
    chi_true = model.chi(t)
    # illustrative "measured" intensities: RPA + 3 % random noise (absolute units, per site)
    data = [
        rpa_blend_structure_factor(q, phi, N_A, N_B, chi_true, rg_a, rg_b) * (1 + 0.03 * rng.gauss(0, 1)) for q in qs
    ]
    # one-parameter least squares in 1/S: every point gives an estimate of -2 chi
    estimates = [(known_part(q) - 1.0 / s) / 2.0 for q, s in zip(qs, data)]
    chi_fit = sum(estimates) / len(estimates)
    s0 = 1.0 / (known_part(0.0) - 2.0 * chi_fit)
    fitted.append((t, chi_fit, s0))
    print(f"{t:>6.0f} {chi_true:>10.5f} {chi_fit:>11.5f} {s0:>12.1f} {1 / s0:>9.5f}")

# chi(T) = A + B/T from the fitted values
slope, intercept, r2 = linear_fit([1 / t for t, _, _ in fitted], [c for _, c, _ in fitted])
print(
    f"\nLinear fit chi = A + B/T:  A = {intercept:.4f} (true {model.A}),  B = {slope:.1f} K (true {model.B}),  R^2 = {r2:.4f}"
)
chi_s = known_part(0.0) / 2.0  # spinodal: 1/S(0) = 0
t_s = slope / (chi_s - intercept)
print(f"Spinodal at this composition: chi_s = {chi_s:.5f}  ->  T_s = {t_s:.0f} K (extrapolated 1/S(0) -> 0)")

print("\nS(q) at the highest temperature and an Ornstein-Zernike fit S(0)/(1 + q^2 xi^2) of the q R_g < 1 points:")
t, chi_fit, s0 = fitted[-1]
low_q = [q for q in qs if q * rg_a < 1.0]
s0_oz, xi = fit_ornstein_zernike(
    low_q, [rpa_blend_structure_factor(q, phi, N_A, N_B, chi_fit, rg_a, rg_b) for q in low_q]
)
print(f"  OZ fit: S(0) = {s0_oz:.1f}, correlation length xi = {xi:.1f} nm")
print(f"{'q [1/nm]':>9} {'q R_g(dPS)':>11} {'S(q) RPA':>10} {'S(q) OZ':>9}")
for q in (0.02, 0.05, 0.1, 0.2, 0.3):
    s_rpa = rpa_blend_structure_factor(q, phi, N_A, N_B, chi_fit, rg_a, rg_b)
    print(f"{q:>9.2f} {q * rg_a:>11.2f} {s_rpa:>10.1f} {ornstein_zernike(q, xi, s0_oz):>9.1f}")
print("\nWhat this means: a 5-temperature SANS series fixes chi to ~1e-4, enough to see that chi changes sign")
print("near 417 K. Because chi_c ~ 1e-3, such tiny numbers decide the phase diagram; the scattering grows")
print("as 1/(chi_s - chi) on approaching the spinodal, and xi grows with it (critical fluctuations).")
