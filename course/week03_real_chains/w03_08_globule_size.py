"""Elementary Polymer Physics - Week 3 - Example 8: the size and density of a collapsed globule.

In a poor solvent (v < 0) the attraction pulls the chain into a globule whose density is fixed by
the balance of two-body attraction and three-body repulsion: phi_gl ~ |v| / b^3. Then
R_gl ~ b (b^3 / |v|)^(1/3) N^(1/3): a globule is a dense packing of thermal blobs,
R_gl = xi_T (N / g_T)^(1/3). Here: polystyrene in cyclohexane cooled below 34.5 degC.
Real solutions usually phase-separate before single chains collapse; isolated globules are seen
only at extreme dilution (c < ~1e-4 g/mL), as in the classic light-scattering experiments.
Reading: R&C Section 3.4; Grosberg & Khokhlov, Chapter 3; Wu & Wang, Phys. Rev. Lett. 80, 4092 (1998).
"""

import math

from polyphys.polymers import CHI_PARAMETERS, POLYMERS
from polyphys.real_chain import excluded_volume, globule_size, thermal_blob_monomers, thermal_blob_size

ps = POLYMERS["PS"]
b = ps.kuhn_length
chi_model = CHI_PARAMETERS[("PS", "cyclohexane")]

print(f"Polystyrene in cyclohexane below theta (b = {b} nm, v from chi = {chi_model.A} + {chi_model.B}/T)\n")
print(
    f"{'T [degC]':>8} {'chi':>6} {'v/b^3':>7} {'g_T':>7} {'xi_T [nm]':>9} {'M [g/mol]':>10} {'N':>6} "
    f"{'R_0 [nm]':>8} {'R_gl [nm]':>9} {'R_gl/R_0':>9} {'phi_gl':>7}"
)
for t_c in (30.0, 20.0, 10.0):
    chi = chi_model.chi(t_c + 273.15)
    v = excluded_volume(chi, b)
    g_t, xi_t = thermal_blob_monomers(b, v), thermal_blob_size(b, v)
    for m in (1.0e6, 1.0e7):
        n = ps.kuhn_segments(m)
        r0 = b * math.sqrt(n)
        if n <= g_t:
            print(
                f"{t_c:>8.1f} {chi:>6.3f} {v / b**3:>7.3f} {g_t:>7.0f} {xi_t:>9.1f} {m:>10.0e} {n:>6.0f} {r0:>8.1f}   still ideal (N < g_T)"
            )
            continue
        r_gl = globule_size(n, b, v)
        phi = n * b**3 / r_gl**3  # Kuhn-monomer volume fraction inside the globule = |v| / b^3
        print(
            f"{t_c:>8.1f} {chi:>6.3f} {v / b**3:>7.3f} {g_t:>7.0f} {xi_t:>9.1f} {m:>10.0e} {n:>6.0f} "
            f"{r0:>8.1f} {r_gl:>9.1f} {r_gl / r0:>9.2f} {phi:>7.3f}"
        )

print("\nBlob check at 20 degC, M = 1e7: R = xi_T (N/g_T)^(1/3) = ", end="")
v = excluded_volume(chi_model.chi(293.15), b)
n = ps.kuhn_segments(1.0e7)
print(
    f"{thermal_blob_size(b, v) * (n / thermal_blob_monomers(b, v)) ** (1 / 3):.1f} nm "
    f"(globule_size gives {globule_size(n, b, v):.1f} nm)"
)
print("\nA 10x heavier globule is only 10^(1/3) = 2.15x larger (R ~ N^(1/3)), compared with 3.16x for an ideal")
print("coil. The globule is still mostly solvent (phi ~ |v|/b^3 = a few percent near theta) - a swollen")
print("droplet, not a dense solid. Deeper quenches give denser globules; proteins are the extreme case.")
print("(These scaling estimates omit numerical prefactors of order one.)")
