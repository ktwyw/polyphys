"""Elementary Polymer Physics - Week 12 - Example 3: the time scales of an entangled chain - tau_0, tau_e, tau_R, tau_rep.

An entangled chain moves like a Rouse chain until its sections of N_e monomers feel the tube (tau_e = tau_0 N_e^2).
It then relaxes along the tube until the whole chain has equilibrated its Rouse modes inside it (tau_R = tau_0 N^2),
and forgets its conformation only when it has slid (reptated) out of the original tube:
    tau_rep = L^2 / (pi^2 D_c) = 3 tau_0 N^3 / N_e = 3 Z tau_R,        Z = N / N_e.
Polystyrene at 140 degC with the friction coefficient of Week 11 (zeta = 1e-6 kg/s).
Reading: R&C Sections 9.1-9.3 (Eq. 9.6-9.13, Fig. 9.4); Doi & Edwards, J. Chem. Soc. Faraday Trans. 2 74, 1789 (1978).
"""

from polyphys.dynamics import EntangledMelt
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T, zeta = 413.15, 1e-6  # 140 degC, Kuhn friction from the unentangled melt viscosity (w11_06)
melt = EntangledMelt(ps, 1e5, T, zeta)
print(melt.summary(), "\n")

print(
    f"{'M [g/mol]':>10} {'Z':>6} {'tau_0 [s]':>10} {'tau_e [s]':>10} {'tau_R [s]':>10} {'tau_rep [s]':>11} {'tau_rep/tau_R':>13}"
)
for M in [3e4, 5e4, 1e5, 2e5, 5e5, 1e6]:
    m = EntangledMelt(ps, M, T, zeta)
    print(
        f"{M:>10.0e} {m.Z:>6.1f} {m.tau_0:>10.2e} {m.tau_e:>10.2e} {m.tau_R:>10.2e} {m.tau_rep:>11.2e} {m.tau_rep / m.tau_R:>13.1f}"
    )
print("tau_0 and tau_e are independent of M; tau_R ~ M^2 and tau_rep ~ M^3 (ratio 3Z).")

print("\nWhat a monomer of the 100 kg/mol chain does on each time scale (R&C Fig. 9.5):")
regimes = [
    ("t < tau_0", "~ t (free)", "below one Kuhn step"),
    ("tau_0 < t < tau_e", "~ t^1/2", "free Rouse motion, up to the tube diameter a"),
    ("tau_e < t < tau_R", "~ t^1/4", "Rouse motion along a random-walk tube"),
    ("tau_R < t < tau_rep", "~ t^1/2", "the whole chain diffuses along the tube (reptation)"),
    ("t > tau_rep", "~ t (6 D t)", "the chain has left its tube: normal diffusion"),
]
for t_range, msd, comment in regimes:
    print(f"  {t_range:<20} MSD {msd:<12} {comment}")
print(
    f"\nWith tau_e = {melt.tau_e:.1e} s and tau_rep = {melt.tau_rep:.1f} s the 100 kg/mol melt is rubbery for about three decades"
)
print("of time: a ball of it bounces (contact times 0.01-1 s) but flows into a puddle over minutes.")
print("Interpretation: the extra factor 3Z between tau_R and tau_rep is the cost of curvilinear motion in a tube;")
print("it is responsible for the strong M-dependence of melt viscosity (Example 5) and of processing behaviour.")
