"""Elementary Polymer Physics - Week 11 - Example 2: the Rouse model - D_R ~ 1/N and tau_R ~ N^2.

In the Rouse model the chain is N beads (Kuhn monomers) joined by entropic springs; the beads feel
independent friction zeta (no hydrodynamic interaction), so the whole chain has friction N zeta:
D_R = kT / (N zeta). The chain relaxes once its centre of mass has diffused its own size R = b sqrt(N),
tau_R ~ R^2 / D_R = zeta b^2 N^2 / kT - the Rouse time grows as N^2.
This is the right model for unentangled polymer melts (M below ~ M_e).
Reading: R&C Sections 8.3-8.4 (Rouse model, scaling of D and tau_R).
"""

from polyphys.dynamics import Rouse
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T = 413.15  # 140 degC [K]
zeta = 1e-6  # illustrative Kuhn-monomer friction in the PS melt at 140 degC [kg/s] (see w11_06)
print(f"Polystyrene melt at {T - 273.15:.0f} degC, b = {ps.kuhn_length} nm, zeta = {zeta:.0e} kg/s (illustrative)\n")
print(
    f"{'M [g/mol]':>10} {'N':>6} {'R [nm]':>7} {'D_R [m2/s]':>11} {'tau_R [s]':>10} {'tau_0 [s]':>10}  D_R*N  tau_R/N^2"
)
rows = []
for M in [1000, 2000, 4000, 8000, 12000]:  # all below M_e = 13 300 g/mol
    N = ps.kuhn_segments(M)
    chain = Rouse(N=N, b=ps.kuhn_length, zeta=zeta, temperature=T)
    rows.append((M, chain))
    print(
        f"{M:>10} {N:>6.1f} {ps.end_to_end_distance(M):>7.2f} {chain.D:>11.2e} {chain.tau_R:>10.2e} "
        f"{chain.tau_0:>10.2e}  {chain.D * N:.2e}  {chain.tau_R / N**2:.2e}"
    )
m1, c1 = rows[0]
m2, c2 = rows[-1]
print(
    f"\nM x {m2 / m1:.0f}: D_R falls by {c1.D / c2.D:.1f}, tau_R rises by {c2.tau_R / c1.tau_R:.0f} (= {(m2 / m1) ** 2:.0f} = N^2 scaling)."
)
print("D_R N and tau_R / N^2 are constant: they are monomer properties (kT/zeta and tau_0).")
print("\nCheck the 'diffuse its own size' argument: R^2 / (6 D_R) versus tau_R for the longest chain:")
r2 = (ps.end_to_end_distance(m2) * 1e-9) ** 2  # nm^2 -> m^2
print(
    f"  R^2 / (6 D_R) = {r2 / (6 * c2.D):.2e} s,  tau_R = {c2.tau_R:.2e} s  (same order; the exact prefactor is 1/(3 pi^2))."
)
print("Interpretation: in a melt at Tg + 40 K an unentangled PS chain of 12 kg/mol forgets its conformation in ~ms;")
print("the melt is a liquid on any time scale longer than tau_R (its viscosity is ~ G tau_R, Example 6).")
