"""Elementary Polymer Physics - Week 12 - Example 5: melt viscosity - Rouse M^1, reptation M^3 and the observed M^3.4.

The zero-shear viscosity is the plateau modulus times the longest relaxation time. Below the critical molar
mass M_c ~ 2-3 M_e chains are unentangled and eta ~ M (Rouse). Above it pure reptation predicts
eta = (pi^2/12) G_N tau_rep ~ M^3, but nearly every linear polymer shows eta ~ M^3.4 over the accessible range.
The difference is due to contour-length fluctuations (the chain ends relax the tube faster), a correction
that dies away as Z^(-1/2), so the M^3 law should be reached only for Z ~ 10^3.
Data are *illustrative* PS viscosities at 140 degC, consistent with the Rouse friction of Week 11.
Reading: R&C Sections 9.4.1-9.4.4 (Fig. 9.10, Eq. 9.31-9.40); Berry & Fox (1968); Doi, J. Polym. Sci. Lett. 19, 265 (1981).
"""

import math

from polyphys.constants import N_A
from polyphys.dynamics import EntangledMelt, Rouse, rouse_viscosity, viscosity_molar_mass_scaling
from polyphys.polymers import POLYMERS
from polyphys.solvers import linear_fit

ps = POLYMERS["PS"]
T, zeta = 413.15, 1e-6
Mc = 2.35 * ps.entanglement_mass  # critical molar mass of PS ~ 31 kg/mol


def eta_rouse(M: float) -> float:
    chain = Rouse(N=ps.kuhn_segments(M), b=ps.kuhn_length, zeta=zeta, temperature=T)
    return rouse_viscosity(ps.density * 1e3 * N_A / (M * 1e-3), T, chain.tau_R)


eta_c = eta_rouse(Mc)
masses = [5e3, 1e4, 2e4, 5e4, 1e5, 2e5, 5e5, 1e6]
noise = [1.03, 0.97, 1.02, 0.96, 1.05, 0.98, 1.03, 0.97]  # a few % scatter of the illustrative 'measurements'
data = [(m, viscosity_molar_mass_scaling(m, Mc, eta_c, 3.4) * f) for m, f in zip(masses, noise)]

print(f"PS at 140 degC: M_e = {ps.entanglement_mass:,.0f}, M_c = {Mc:,.0f} g/mol, eta(M_c) = {eta_c:.3g} Pa s\n")
print(f"{'M [g/mol]':>10} {'Z':>6} {'eta meas [Pa s]':>16} {'Rouse':>10} {'Doi-Edwards':>12} {'DE / meas':>10}")
for m, eta in data:
    if m > Mc:
        de = EntangledMelt(ps, m, T, zeta).viscosity
        de_txt, ratio_txt = f"{de:.3g}", f"{de / eta:.2f}"
    else:
        de_txt = ratio_txt = "-"
    print(
        f"{m:>10.0e} {m / ps.entanglement_mass:>6.1f} {eta:>16.3g} {eta_rouse(m):>10.3g} {de_txt:>12} {ratio_txt:>10}"
    )

for label, sel in [("M < M_c", lambda m: m < Mc), ("M > M_c", lambda m: m > Mc)]:
    pts = [(m, e) for m, e in data if sel(m)]
    slope, _, r2 = linear_fit([math.log10(m) for m, _ in pts], [math.log10(e) for _, e in pts])
    print(f"Fit {label}: eta ~ M^{slope:.2f}  (R^2 = {r2:.4f})")

# Where would the M^3.4 data meet the M^3 reptation line?  eta_c (M/Mc)^3.4 = eta_DE(M) = A M^3
A = EntangledMelt(ps, 1e6, T, zeta).viscosity / 1e18
M_x = (A * Mc**3.4 / eta_c) ** (1 / 0.4)
print(
    f"\nThe empirical M^3.4 line would cross the pure-reptation M^3 line at M ~ {M_x:.1e} g/mol (Z ~ {M_x / ps.entanglement_mass:.0f}):"
)
print("only there would contour-length fluctuations become negligible (theory: Z ~ 10^3) - practically out of reach.")
print("\nInterpretation: doubling M of an entangled melt raises its viscosity ~10x (2^3.4 = 10.6); this is why")
print("processors care so much about molar mass. Pure reptation gets the exponent nearly right but overestimates eta")
print("by 4-15x at Z = 4-75, because chain ends escape the tube faster than reptation alone allows.")
