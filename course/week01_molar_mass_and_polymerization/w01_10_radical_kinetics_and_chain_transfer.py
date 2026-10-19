"""Elementary Polymer Physics - Week 1 - Example 10: free-radical kinetics and chain transfer.

Chain growth: initiator decomposition (k_d), propagation (k_p) and termination (k_t).
At steady state R_p = k_p [M] sqrt(f k_d [I] / k_t) and the kinetic chain length
nu = k_p [M] / (2 sqrt(f k_d k_t [I])) is the number of monomers a radical adds before it
dies; X_n = nu (disproportionation) or 2 nu (combination). Chain transfer shortens chains
without changing the rate - the Mayo equation 1/X_n = 1/X_n0 + C_M + C_S [S]/[M] + ...
Faster polymerisation (more initiator) gives SHORTER chains: rate and length are coupled.
Reading: Hiemenz & Lodge Sections 3.2-3.6; Odian Chapter 3.
"""

from polyphys.polymerization import (
    degree_from_kinetic_chain_length,
    half_life,
    kinetic_chain_length,
    mayo,
    radical_rate,
)

# Bulk styrene with AIBN at 60 degC (rate constants from the Polymer Handbook, rounded)
kp, kt, kd, f = 176.0, 7.2e7, 9.6e-6, 0.6  # L/(mol s), L/(mol s), 1/s, initiator efficiency
monomer, m0 = 8.7, 104.15  # mol/L (bulk styrene), g/mol
print(
    f"Styrene / AIBN at 60 degC: k_p = {kp} L/(mol s), k_t = {kt:.1e} L/(mol s), k_d = {kd:.1e} 1/s (t_1/2 = {half_life(kd) / 3600:.1f} h), f = {f}\n"
)

print(
    f"{'[I] [mol/L]':>11} {'R_p [mol/(L s)]':>16} {'% conv. per h':>14} {'nu':>7} {'X_n (comb.)':>12} {'M_n [g/mol]':>12}"
)
for initiator in (0.001, 0.003, 0.01, 0.03, 0.1):
    rp = radical_rate(kp, kt, kd, monomer, initiator, f)
    nu = kinetic_chain_length(kp, kt, kd, monomer, initiator, f)
    xn = degree_from_kinetic_chain_length(nu, "combination")  # styrene radicals terminate mainly by combination
    print(f"{initiator:>11.3f} {rp:>16.2e} {100 * rp * 3600 / monomer:>14.1f} {nu:>7.0f} {xn:>12.0f} {xn * m0:>12,.0f}")
print("R_p ~ [I]^1/2 but nu ~ [I]^-1/2: a 100-fold increase in initiator makes the reaction 10x faster")
print("and the chains 10x shorter. The product R_p * nu is fixed by k_p^2 [M]^2 / k_t.\n")

# Chain transfer: Mayo equation at [I] = 0.01 mol/L
initiator = 0.01
xn0 = degree_from_kinetic_chain_length(kinetic_chain_length(kp, kt, kd, monomer, initiator, f), "combination")
c_m = 6.0e-5  # transfer to styrene monomer
agents = [  # (name, C_S, [S]/[M]) - transfer constants to styrene at 60 degC (Polymer Handbook, rounded)
    ("none (monomer only)", 0.0, 0.0),
    ("toluene, [S]/[M] = 1", 1.25e-4, 1.0),
    ("CCl4, [S]/[M] = 0.1", 9.2e-3, 0.1),
    ("1-dodecanethiol, [S]/[M] = 1e-3", 15.0, 1.0e-3),
    ("1-dodecanethiol, [S]/[M] = 1e-2", 15.0, 1.0e-2),
]
print(f"Chain transfer at [I] = {initiator} mol/L (X_n0 = {xn0:.0f} without transfer):")
print(f"{'transfer agent':<34} {'C_S':>8} {'X_n':>7} {'M_n [g/mol]':>12}")
for name, c_s, ratio in agents:
    xn = mayo(xn0, c_m=c_m, c_s=c_s, solvent_ratio=ratio)
    print(f"{name:<34} {c_s:>8.1e} {xn:>7.0f} {xn * m0:>12,.0f}")
print("A thiol with C_S ~ 15 controls M_n at 0.1-1 mol %; this is how emulsion SBR and many")
print("acrylic resins are made to a target molar mass without slowing the reaction.")
print("Transfer to monomer alone caps styrene at X_n ~ 1/C_M = 17 000 even with no initiator.")
