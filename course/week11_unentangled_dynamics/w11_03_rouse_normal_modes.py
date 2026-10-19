"""Elementary Polymer Physics - Week 11 - Example 3: Rouse normal modes.

The equations of motion of the bead-spring chain decouple into N independent normal modes.
Mode p describes the relaxation of chain sections of N/p monomers and relaxes with
tau_p = tau_R / p^2 (p = 1 is the whole chain, p = N a single monomer, tau_N ~ tau_0).
The relaxation of a chain is therefore a cascade: small pieces first, the whole coil last.
Reading: R&C Section 8.4.1 (normal modes of the Rouse chain), Eq. 8.56-8.58.
"""

from polyphys.dynamics import Rouse
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
M, T, zeta = 10_000.0, 413.15, 1e-6  # PS 10 kg/mol at 140 degC; zeta illustrative [kg/s]
N = round(ps.kuhn_segments(M))
chain = Rouse(N=N, b=ps.kuhn_length, zeta=zeta, temperature=T)
print(f"PS M = {M:.0f} g/mol: N = {N} Kuhn monomers, tau_0 = {chain.tau_0:.2e} s, tau_R = {chain.tau_R:.2e} s\n")

print(f"{'mode p':>6} {'section N/p':>11} {'section size [nm]':>18} {'tau_p [s]':>10} {'tau_p / tau_R':>13}")
for p in [1, 2, 3, 4, 7, N]:
    n_sec = N / p  # monomers in the piece of chain relaxed by mode p
    size = ps.kuhn_length * n_sec**0.5  # ideal-chain size of that piece b sqrt(N/p) [nm]
    print(f"{p:>6} {n_sec:>11.1f} {size:>18.2f} {chain.tau_p(p):>10.2e} {chain.tau_p(p) / chain.tau_R:>13.3f}")

print("\nAt time t the modes with tau_p < t (p > sqrt(tau_R / t)) have relaxed: sections of N/p = sqrt(t / tau_0)")
print("monomers have forgotten their shape, while the chain as a whole still remembers its conformation.")
print(f"{'t [s]':>9} {'relaxed modes p >=':>19} {'relaxed section [monomers]':>27} {'(its size [nm])':>16}")
for t in [chain.tau_0, 10 * chain.tau_0, 100 * chain.tau_0, chain.tau_R / 4, chain.tau_R]:
    p_min = max(1.0, (chain.tau_R / t) ** 0.5)  # tau_p = tau_R / p^2 < t  <=>  p > sqrt(tau_R / t)
    n_rel = N / p_min
    print(f"{t:>9.2e} {p_min:>19.1f} {n_rel:>27.1f} {ps.kuhn_length * n_rel**0.5:>16.2f}")
print("\nInterpretation: the relaxation spectrum is dense (N modes between tau_0 and tau_R) and the modes are")
print("equally weighted (each contributes kT per chain to the stress) - this is why G(t) decays as a power law")
print("t^(-1/2) rather than a single exponential (Example 5).")
