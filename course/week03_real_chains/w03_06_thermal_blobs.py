"""Elementary Polymer Physics - Week 3 - Example 6: thermal blobs and the theta-to-good-solvent crossover.

Excluded volume is weak near theta: a section of g monomers feels an interaction energy
~ kT v g^2 / (b g^(1/2))^3 = kT (v/b^3) g^(1/2), which reaches kT at the thermal blob,
g_T = b^6 / v^2 monomers of size xi_T = b g_T^(1/2) = b^4 / v. Inside a blob the chain is ideal;
the blobs themselves form a self-avoiding walk, R = xi_T (N/g_T)^(3/5) - which equals the Flory
radius b (v/b^3)^(1/5) N^(3/5). Short chains (N < g_T) stay ideal even above theta.
Reading: R&C Section 3.3 (thermal blob); de Gennes, Scaling Concepts, Section III.
"""

import math

from polyphys.polymers import CHI_PARAMETERS, POLYMERS
from polyphys.real_chain import excluded_volume, flory_radius, thermal_blob_monomers, thermal_blob_size

ps = POLYMERS["PS"]
b = ps.kuhn_length
chi_model = CHI_PARAMETERS[("PS", "cyclohexane")]
M = 1.0e6
N = ps.kuhn_segments(M)
r0 = b * math.sqrt(N)
print(f"PS in cyclohexane, M = {M:,.0f} g/mol: N = {N:.0f} Kuhn monomers, b = {b} nm, R_0 = {r0:.1f} nm\n")
print(
    f"{'T [degC]':>8} {'v/b^3':>8} {'g_T':>9} {'xi_T [nm]':>10} {'N/g_T':>7} {'R blobs [nm]':>13} "
    f"{'R_F [nm]':>9} {'R/R_0':>6}   regime"
)
for t_c in (34.5, 36.0, 40.0, 45.0, 55.0, 70.0):
    v = excluded_volume(chi_model.chi(t_c + 273.15), b)
    g_t, xi_t = thermal_blob_monomers(b, v), thermal_blob_size(b, v)
    if v <= 0 or N <= g_t:
        r, r_f, regime = r0, float("nan"), "ideal (N < g_T)"
    else:
        r = xi_t * (N / g_t) ** 0.6
        r_f = flory_radius(N, b, v)
        regime = "chain of thermal blobs"
    print(
        f"{t_c:>8.1f} {v / b**3:>8.4f} {g_t:>9.3g} {xi_t:>10.4g} {N / g_t:>7.3f} {r:>13.1f} "
        f"{r_f:>9.1f} {r / r0:>6.2f}   {regime}"
    )

# the athermal limit for comparison
v = b**3
print(
    f"\nAthermal limit (v = b^3): g_T = 1, xi_T = b; R = R_F = {flory_radius(N, b, v):.0f} nm, R/R_0 = {flory_radius(N, b, v) / r0:.2f}"
)
print("\nThe blob picture reproduces the Flory radius exactly and adds a physical length scale: xi_T shrinks")
print("as (T - theta)^-1. Neutron scattering sees it: q^-2 (ideal) inside a blob, q^-1.7 (swollen) beyond.")
print("Even 35 degC above theta, a 10^6 g/mol PS coil contains only a handful of thermal blobs - which is")
print("why R ~ M^nu data in moderate solvents give apparent exponents between 0.5 and 0.588.")
