"""Example 6 - Free-radical polymerisation: rate, kinetic chain length and chain transfer.

With the steady-state assumption the rate of polymerisation is R_p = k_p [M] (f k_d [I]/k_t)^1/2
and the kinetic chain length nu = k_p [M] / (2 (f k_d k_t [I])^1/2): more initiator means faster
polymerisation but shorter chains, nu ~ [I]^(-1/2). Chain transfer to monomer, solvent or a
transfer agent shortens the chains further according to the Mayo equation
1/X_n = 1/X_n0 + C_M + C_S [S]/[M] + C_I [I]/[M].

Reading: Hiemenz & Lodge Chapter 3 (Sections 3.4-3.8).
"""

from polyphys.polymerization import (
    degree_from_kinetic_chain_length,
    half_life,
    kinetic_chain_length,
    mayo,
    radical_rate,
)

# Bulk styrene with AIBN at 60 degC (representative textbook constants)
kp, kt = 176.0, 7.2e7  # L/(mol s)
kd, f = 9.6e-6, 0.6  # 1/s, initiator efficiency
monomer = 8.7  # mol/L (bulk styrene)
M0 = 104.15  # g/mol

print(f"Styrene / AIBN, 60 degC: k_p = {kp} L/(mol s), k_t = {kt:.1e} L/(mol s), k_d = {kd:.1e} 1/s")
print(f"Initiator half-life t_1/2 = ln2 / k_d = {half_life(kd) / 3600:.1f} h\n")

print(
    f"{'[I] [mol/L]':>12} {'R_p [mol/(L s)]':>16} {'nu':>8} {'X_n (comb.)':>12} {'M_n [kg/mol]':>13} {'time to 10 % [h]':>17}"
)
for initiator in (0.001, 0.003, 0.01, 0.03, 0.1):
    rp = radical_rate(kp, kt, kd, monomer, initiator, f)
    nu = kinetic_chain_length(kp, kt, kd, monomer, initiator, f)
    xn = degree_from_kinetic_chain_length(nu, "combination")  # styrene terminates mainly by combination
    t10 = 0.1 * monomer / rp / 3600  # time to 10 % conversion at the initial rate
    print(f"{initiator:>12.3f} {rp:>16.2e} {nu:>8.0f} {xn:>12.0f} {xn * M0 / 1e3:>13.0f} {t10:>17.1f}")
print("Ten times more initiator: rate x3.2, chain length /3.2 (both ~ [I]^1/2).\n")

# Chain transfer: Mayo equation
initiator = 0.01
nu = kinetic_chain_length(kp, kt, kd, monomer, initiator, f)
xn0 = degree_from_kinetic_chain_length(nu, "combination")
c_m = 6.0e-5  # transfer to monomer (styrene)
print(f"Mayo equation at [I] = {initiator} mol/L: X_n0 = {xn0:.0f} without transfer")
print(f"  with transfer to monomer (C_M = {c_m:.0e}):            X_n = {mayo(xn0, c_m):.0f}")
c_s_toluene, c_s_ccl4, c_s_thiol = 1.25e-4, 9.0e-3, 21.0  # transfer constants (illustrative, literature order)
for name, c_s, ratio in (("toluene", c_s_toluene, 1.0), ("CCl4", c_s_ccl4, 1.0), ("1-butanethiol", c_s_thiol, 1e-3)):
    xn = mayo(xn0, c_m, c_s, ratio)
    print(
        f"  + {name:<14} C_S = {c_s:<8.2e} [S]/[M] = {ratio:<6.0e} -> X_n = {xn:>7.0f}  (M_n = {xn * M0 / 1e3:.0f} kg/mol)"
    )
print(
    "A thiol at 0.1 mol% of monomer cuts the chains by an order of magnitude: that is how M is controlled in practice."
)
