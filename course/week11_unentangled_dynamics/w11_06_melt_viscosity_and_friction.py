"""Elementary Polymer Physics - Week 11 - Example 6: unentangled melt viscosity ~ M and the monomeric friction coefficient.

For an unentangled melt the Rouse model gives eta = (pi^2/12) nu kT tau_R = rho N_A zeta b^2 M / (36 M_K^2),
i.e. eta ~ M. Measuring eta(M) for short chains therefore gives the one unknown of the model, the Kuhn-monomer
friction coefficient zeta, which then predicts tau_0, tau_R and (in Week 12) the entangled dynamics.
The viscosities below are *illustrative* PS data at 140 degC, already corrected to constant free volume
(short chains have a lower T_g, so raw data must be compared at the same T - T_g).
Reading: R&C Section 8.6 (Eq. 8.52, Fig. 8.10, Table 8.1); Berry & Fox, Adv. Polym. Sci. 5, 261 (1968).
"""

import math

from polyphys.dynamics import Rouse, monomer_friction_from_melt_viscosity
from polyphys.polymers import POLYMERS
from polyphys.solvers import linear_fit

ps = POLYMERS["PS"]
T = 413.15  # 140 degC [K]
# Illustrative iso-free-volume viscosities [Pa s] of narrow-distribution PS (M below M_c ~ 2-3 M_e = 30 kg/mol)
data = [(2_000, 0.21e3), (3_500, 0.34e3), (5_000, 0.52e3), (8_000, 0.79e3), (12_000, 1.25e3), (18_000, 1.79e3)]

ms = [m for m, _ in data]
etas = [e for _, e in data]
slope, intercept, r2 = linear_fit([math.log10(m) for m in ms], [math.log10(e) for e in etas])
print(f"Fit log eta = a + alpha log M:  alpha = {slope:.3f} (Rouse: 1),  R^2 = {r2:.4f}\n")

print(f"{'M [g/mol]':>10} {'eta [Pa s]':>11} {'N':>6} {'zeta [kg/s]':>12} {'tau_0 [s]':>10} {'tau_R [s]':>10}")
zetas = []
for m, eta in data:
    z = monomer_friction_from_melt_viscosity(eta, m, ps, T)
    zetas.append(z)
    c = Rouse(N=ps.kuhn_segments(m), b=ps.kuhn_length, zeta=z, temperature=T)
    print(f"{m:>10} {eta:>11.3g} {c.N:>6.1f} {z:>12.3e} {c.tau_0:>10.2e} {c.tau_R:>10.2e}")
zeta = math.exp(sum(math.log(z) for z in zetas) / len(zetas))  # geometric mean
spread = max(zetas) / min(zetas)
print(f"\nKuhn-monomer friction of PS at 140 degC: zeta = {zeta:.2e} kg/s (max/min = {spread:.2f})")
print(f"Effective 'local viscosity' zeta / (3 pi b) = {zeta / (3 * math.pi * ps.kuhn_length * 1e-9):.0f} Pa s")
print("  - compare 0.55 mPa s for toluene: a monomer in a melt near T_g + 40 K is ~10^5 times more hindered.")

# Friction per chemical repeat unit (often tabulated, e.g. Ferry's zeta_0) for comparison
n_rep = ps.kuhn_mass / ps.monomer_mass
print(f"Per styrene repeat unit (Rouse friction is additive): zeta_0 = zeta / {n_rep:.1f} = {zeta / n_rep:.2e} kg/s")
print("\nInterpretation: the measured slope ~1 confirms Rouse dynamics below M_c; one number (zeta = 1e-6 kg/s)")
print("then fixes every Rouse time scale of this week. zeta follows the WLF temperature dependence of the")
print("segmental motion, so all these times shift together with temperature (time-temperature superposition).")
