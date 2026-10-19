"""Elementary Polymer Physics - Week 5 - Example 12: fractionating a polydisperse polymer by precipitation.

For a polymer species of length N_i in a two-phase solution, equal chemical potentials in both phases
give the Flory partition law
    phi_i'' / phi_i' = exp(sigma N_i),
    sigma = phi_p' (1 - 1/N_n') - phi_p'' (1 - 1/N_n'') + chi [(1 - phi_p')^2 - (1 - phi_p'')^2],
with sigma > 0 fixed by the two phases. Because N_i sits in the exponent, long chains go preferentially
into the concentrated (precipitated) phase. Here a 50/50 (by volume) mixture of N = 500 and N = 2000 is
treated qualitatively: the two phases are computed for a monodisperse "host" of the weight-average
length and the two species are partitioned as trace components in those phases.
Reading: R&C Section 4.4; Flory (1953) Chapter XIII.3; Hiemenz & Lodge Chapter 7.
"""

import math

from polyphys.solutions import FloryHuggins, critical_point

N1, N2 = 500, 2000
host = 0.5 * N1 + 0.5 * N2  # weight-average length (equal volumes of each species)
phi0 = 0.01  # total polymer volume fraction
print(f"Polymer: equal volumes of N = {N1} and N = {N2} (N_w = {host:.0f}); total phi_0 = {phi0}")
print(f"Host critical point: chi_c = {critical_point(host)[1]:.4f}\n")


def sigma(lo: float, hi: float, n: float, chi: float) -> float:
    """Flory separation factor for a monodisperse host of length n (N_n' = N_n'' = n)."""
    return lo * (1 - 1 / n) - hi * (1 - 1 / n) + chi * ((1 - lo) ** 2 - (1 - hi) ** 2)


print(
    f"{'chi':>7} {'phi_prime':>10} {'phi_double':>11} {'V_ppt/V':>8} {'sigma':>9} {'check':>7}"
    f" {'% N=500 ppt':>12} {'% N=2000 ppt':>13} {'N_w ppt':>8} {'N_w sol':>8}"
)
for chi in (0.5335, 0.535, 0.537, 0.540, 0.545, 0.555):
    res = FloryHuggins(host, chi).phase_fractions(phi0)
    if res is None:
        print(f"{chi:>7.4f}  one phase")
        continue
    lo, hi, w_sol, w_ppt = res
    s = sigma(lo, hi, host, chi)
    check = s * host / math.log(hi / lo)  # must be 1: the host obeys the same partition law
    frac = []
    for n in (N1, N2):
        k = math.exp(s * n)
        frac.append(w_ppt * k / (w_sol + w_ppt * k))
    # weight-average length of the polymer in each phase (equal initial volumes of the two species)
    m_ppt = [0.5 * f for f in frac]
    m_sol = [0.5 * (1 - f) for f in frac]
    nw_ppt = (m_ppt[0] * N1 + m_ppt[1] * N2) / sum(m_ppt)
    nw_sol = (m_sol[0] * N1 + m_sol[1] * N2) / sum(m_sol)
    print(
        f"{chi:>7.4f} {lo:>10.2e} {hi:>11.4f} {w_ppt:>8.3f} {s:>9.2e} {check:>7.3f}"
        f" {frac[0]:>12.1%} {frac[1]:>13.1%} {nw_ppt:>8.0f} {nw_sol:>8.0f}"
    )

print("\nJust inside the two-phase region (chi = 0.535) the precipitate takes most of the long chains but")
print("a much smaller share of the short ones: it is a fraction enriched in high M, and the supernatant")
print("is enriched in short chains. A deeper quench drags more and more short chains into the precipitate")
print("(N_w of the precipitate falls towards the overall 1250): selectivity is lost.")
print("(Qualitative: the host approximation conserves the total polymer only to a few per cent.)")
print("Practical recipe (successive precipitation fractionation): work dilute (phi_0 ~ 1 %), add non-solvent")
print("or cool in small steps, remove the precipitate each time - the longest chains come out first.")
