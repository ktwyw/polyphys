"""Elementary Polymer Physics - Week 3 - Example 1: excluded volume from the Mayer f-function.

Two monomers interacting through the effective (solvent-mediated) potential U(r) contribute
the excluded volume v = -int f(r) d^3r = int [1 - exp(-U(r)/kT)] 4 pi r^2 dr, where f is the
Mayer f-function. The hard core makes v positive; the attractive well makes it negative.
At the theta temperature the two cancel and v = 0: the chain is ideal although its monomers
still interact. Near theta, v ~ v_0 (T - theta) / T.
Reading: R&C Section 3.1; Hiemenz & Lodge Section 7.3 (second virial coefficient).
"""

import math

from polyphys._solvers import bisect, integrate

sigma = 1.0  # hard-core diameter (one unit of length)
v_hc = 4.0 / 3.0 * math.pi * sigma**3  # hard-sphere excluded volume


def v_square_well(t_reduced, lam=1.5):
    """Exact v for a square well of depth eps and range lam*sigma; t_reduced = kT / eps."""
    return v_hc * (1.0 - (lam**3 - 1.0) * (math.exp(1.0 / t_reduced) - 1.0))


def v_lennard_jones(t_reduced):
    """v = int (1 - exp(-U/kT)) 4 pi r^2 dr for U = 4 eps [(s/r)^12 - (s/r)^6], numerically."""

    def integrand(r):
        u = 4.0 * ((sigma / r) ** 12 - (sigma / r) ** 6)
        return 4.0 * math.pi * r**2 * -math.expm1(-u / t_reduced)

    return (
        integrate(integrand, 1e-6, 0.8, 200)
        + integrate(integrand, 0.8, 3.0, 2000)
        + integrate(integrand, 3.0, 20.0, 2000)
    )


theta_sw = bisect(lambda t: v_square_well(t), 0.5, 20.0)
theta_lj = bisect(lambda t: v_lennard_jones(t), 1.0, 10.0)
print(
    f"Theta (reduced kT/eps):  square well (lambda = 1.5) = {theta_sw:.3f}  (exact 1 / ln(1 + 1/(lambda^3 - 1)) = "
    f"{1 / math.log(1 + 1 / (1.5**3 - 1)):.3f})"
)
print(f"                          Lennard-Jones             = {theta_lj:.3f}  (the LJ Boyle temperature, 3.418)\n")

print(f"{'kT/eps':>7} {'T/theta (SW)':>12} {'v/v_hc SW':>10} {'(T-theta)/T':>12} {'v/v_hc LJ':>10}   quality (SW)")
for t in (0.5, 1.0, 2.0, theta_sw, 3.0, theta_lj, 5.0, 10.0, 50.0, 1e4):
    v_sw, v_lj = v_square_well(t) / v_hc, v_lennard_jones(t) / v_hc
    q = "theta" if abs(v_sw) < 1e-6 else ("good" if v_sw > 0 else "poor")
    print(f"{t:>7.3g} {t / theta_sw:>12.3f} {v_sw:>10.3f} {(t - theta_sw) / t:>12.3f} {v_lj:>10.3f}   {q}")

print("\nAt high T the square well is irrelevant and v -> v_hc (athermal solvent); the soft LJ core lets")
print("monomers overlap at very high T, so its v falls again (real monomers behave more like a hard core).")
print("Cooling deepens the effective attraction; v passes through zero at theta and becomes negative")
print("(poor solvent, chain collapse).")
print("Near theta, v/v_hc tracks (T - theta)/T up to a factor of order one, which is the form")
print("v = b^3 (T - theta)/T used in polyphys.real_chain.excluded_volume_from_theta.")
print("In a real solution U(r) is a potential of mean force between monomers in solvent, so theta depends")
print("on the polymer-solvent pair (34.5 degC for polystyrene in cyclohexane).")
