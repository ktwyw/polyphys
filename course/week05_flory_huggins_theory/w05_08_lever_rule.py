"""Elementary Polymer Physics - Week 5 - Example 8: the lever rule - how much of each phase forms.

A solution of overall composition phi_0 inside the binodal splits into a dilute phase phi' and a
concentrated phase phi''. Conservation of polymer volume gives the lever rule for the volume fraction
of the concentrated phase,  w'' = (phi_0 - phi') / (phi'' - phi'),  and w' = 1 - w''.
Because phi' is tiny for long chains, almost all the polymer ends up in a small, solvent-swollen
concentrated phase (the coacervate or "gel-like" precipitate).
Reading: R&C Section 4.4; Hiemenz & Lodge Chapter 7.
"""

from polyphys.constants import KELVIN_OFFSET
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import FloryHuggins, critical_point

model = CHI_PARAMETERS[("PS", "cyclohexane")]
M, v_bar, v1 = 1.0e6, 0.93, 108.7  # g/mol, cm3/g (PS), cm3/mol (cyclohexane)
N = M * v_bar / v1
phi_c, chi_c = critical_point(N)
T_c = model.B / (chi_c - model.A)
phi0 = 0.02  # overall polymer volume fraction (~2 vol% PS)
V_total = 100.0  # mL of solution in the test tube
print(
    f"PS {M / 1e3:.0f} kg/mol in cyclohexane: N = {N:.0f} sites, phi_c = {phi_c:.4f}, "
    f"T_c = {T_c - KELVIN_OFFSET:.1f} degC (library chi(T))"
)
print(f"Overall composition phi_0 = {phi0} in {V_total:.0f} mL; cooled from 30 degC\n")

print(
    f"{'T [degC]':>8} {'chi':>7} {'phi_prime':>10} {'phi_double':>11} {'w_conc':>7} {'V_conc [mL]':>12}"
    f" {'polymer in conc. phase':>23}"
)
for t_c in (25.0, 23.0, 22.0, 20.0, 18.0, 15.0, 12.0, 10.0):
    T = t_c + KELVIN_OFFSET
    fh = FloryHuggins(N, model.chi(T))
    res = fh.phase_fractions(phi0)
    if res is None:
        print(f"{t_c:>8.1f} {fh.chi:>7.4f} {'one phase':>10}")
        continue
    lo, hi, w_dilute, w_conc = res
    polymer_share = w_conc * hi / phi0  # fraction of all polymer volume in the concentrated phase
    print(
        f"{t_c:>8.1f} {fh.chi:>7.4f} {lo:>10.2e} {hi:>11.4f} {w_conc:>7.3f} {w_conc * V_total:>12.1f}"
        f" {polymer_share:>22.1%}"
    )

print("\nJust below the cloud point the concentrated phase is large and dilute (phi'' close to phi_0); a few")
print("degrees lower it has shrunk to ~1/3 of the volume and holds >99 % of the polymer (a deeper quench, or a")
print("non-solvent, shrinks it further). The supernatant can be poured off")
print("almost polymer-free - the basis of purification by precipitation and of fractionation (Example 12).")

# lever rule check: polymer mass balance
fh = FloryHuggins(N, model.chi(15.0 + KELVIN_OFFSET))
lo, hi, w1, w2 = fh.phase_fractions(phi0)
print(f"\nMass balance at 15 degC: w' phi' + w'' phi'' = {w1 * lo + w2 * hi:.6f} (phi_0 = {phi0})")
