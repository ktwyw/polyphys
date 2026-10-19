"""Elementary Polymer Physics - Week 10 - Example 11: dangling ends and trapped entanglements.

Not every strand counts, and not every elastic strand is a chemical one.
  Dangling ends: the two end pieces of each primary chain (molar mass M_n) are attached at one end only and
  carry no stress. Flory's correction: nu_eff = nu (1 - 2 M_x / M_n).
  Trapped entanglements: topological constraints between crosslinks act as extra strands of molar mass ~M_e,
  adding roughly the plateau modulus (4/5) rho R T / M_e (times a trapping factor T_e -> 1 in well-cured networks).
So G ~ rho R T [(1 - 2 M_x / M_n) / M_x + T_e / M_e]; lightly crosslinked rubbers are mostly entanglement-elastic.
Reading: R&C Sections 7.2-7.3 (Eq. 7.54, Figure 7.8); Flory, Chem. Rev. 35, 51 (1944); Dossin & Graessley 1979.
"""

from polyphys.polymers import get_polymer
from polyphys.rubber import entanglement_contribution, modulus_from_mx

T = 298.15
pi = get_polymer("PI")
rho, me = 0.92, pi.entanglement_mass  # natural rubber density [g/cm^3], M_e [g/mol] from the polymer table
print(
    f"Natural rubber: M_e = {me:.0f} g/mol -> entanglement (plateau) contribution "
    f"(4/5) rho R T / M_e = {entanglement_contribution(rho, me, T) / 1e6:.3f} MPa\n"
)

mx = 5000.0
print(f"Dangling-end correction for M_x = {mx:.0f} g/mol (affine network):")
print(f"{'M_n primary [g/mol]':>20} {'1 - 2 M_x/M_n':>14} {'G chemical [MPa]':>17} {'G ideal [MPa]':>14}")
for mn in (20000, 50000, 100000, 300000, 1000000):
    factor = max(0.0, 1.0 - 2.0 * mx / mn)
    g_ideal = modulus_from_mx(rho, mx, T)
    print(f"{mn:>20} {factor:>14.3f} {g_ideal * factor / 1e6:>17.3f} {g_ideal / 1e6:>14.3f}")
print("Primary chains only 4 M_x long lose half their strands to loose ends; at M_n = 2 M_x nothing is elastic.\n")

mn = 300000.0
print(f"Total modulus G = chemical (with ends) + trapped entanglements, M_n = {mn:.0f} g/mol:")
print(f"{'M_x [g/mol]':>12} {'chemical [MPa]':>15} {'entangl. [MPa]':>15} {'total [MPa]':>12} {'entangl. share':>15}")
for mx in (2000.0, 5000.0, 10000.0, 20000.0, 50000.0):
    g_chem = modulus_from_mx(rho, mx, T) * (1.0 - 2.0 * mx / mn)
    g_ent = entanglement_contribution(rho, me, T)
    total = g_chem + g_ent
    print(f"{mx:>12.0f} {g_chem / 1e6:>15.3f} {g_ent / 1e6:>15.3f} {total / 1e6:>12.3f} {100 * g_ent / total:>14.0f} %")
print("\nWhat this means: for M_x > M_e most of the modulus comes from entanglements, so reading a measured G")
print("with rho R T / M_x overestimates the crosslink density badly. Entanglements also explain the")
print("Mooney C_2 term, and why a swollen rubber (entanglements diluted) is closer to the chemical-network prediction.")
