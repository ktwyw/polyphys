"""Elementary Polymer Physics - Week 13 - Example 8: what sets Tg? Chain stiffness, bulky side groups,
tacticity and crosslinking.

Tg rises when segmental rotation is hindered: stiff backbones, bulky or polar side groups and
crosslinks all raise it; flexible Si-O or ether links and internal plasticisers lower it. Part A
correlates database Tg's with the characteristic ratio C_inf and with the mass per backbone bond (a
measure of side-group bulk). Part B shows that tacticity alone moves the Tg of PMMA by ~80 K. Part C uses
Nielsen's empirical rule Tg - Tg0 ~ 3.9e4 / M_x (M_x = molar mass between crosslinks, g/mol) for networks.
Reading: Hiemenz & Lodge Chapter 12; Nielsen, J. Macromol. Sci. C3, 69 (1969); R&C Table 2.1.
"""

import math

from polyphys.polymers import POLYMERS


def pearson(x, y):
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y))
    return sxy / math.sqrt(sum((a - mx) ** 2 for a in x) * sum((b - my) ** 2 for b in y))


print("Part A - Tg versus chain structure (polyphys database)")
print(f"{'polymer':>7} {'Tg [K]':>7} {'C_inf':>6} {'b [nm]':>7} {'M per backbone bond [g/mol]':>28}")
rows = sorted(POLYMERS.values(), key=lambda p: p.Tg)
for p in rows:
    print(
        f"{p.abbreviation:>7} {p.Tg:>7.0f} {p.characteristic_ratio:>6.1f} {p.kuhn_length:>7.2f} "
        f"{p.monomer_mass / p.bonds_per_monomer:>28.1f}"
    )
tg = [p.Tg for p in rows]
r_c = pearson([p.characteristic_ratio for p in rows], tg)
r_m = pearson([p.monomer_mass / p.bonds_per_monomer for p in rows], tg)
print(f"Correlation of Tg with C_inf: r = {r_c:.2f};  with mass per backbone bond: r = {r_m:.2f}")
print("Both trends are real but loose: PDMS (very flexible Si-O-Si) and PS/PMMA (bulky side groups) anchor")
print("the ends, while PE, PEO, PI and PB all sit near 150-215 K despite different C_inf.")

print("\nPart B - tacticity (approximate literature values)")
for name, tg_k in (
    ("isotactic PMMA", 318.0),
    ("atactic PMMA", 378.0),
    ("syndiotactic PMMA", 399.0),
    ("atactic PP", 258.0),
    ("isotactic PP", 263.0),
):
    print(f"  {name:>18}: Tg = {tg_k:.0f} K ({tg_k - 273.15:>4.0f} degC)")
print("  Tacticity matters for 1,1-disubstituted chains (PMMA: the alpha-methyl and ester clash differently in")
print("  meso and racemo dyads) but hardly for mono-substituted PP.")

print("\nPart C - crosslinking an epoxy or rubber network (Nielsen: Tg - Tg0 = 3.9e4 / M_x)")
TG0 = 330.0  # K, illustrative Tg of the linear (uncrosslinked) polymer
print(f"{'M_x [g/mol]':>12} {'strands [mol/kg]':>23} {'Tg - Tg0 [K]':>13} {'Tg [degC]':>10}")
for mx in (50000, 10000, 5000, 2000, 1000, 500, 300):
    d = 3.9e4 / mx
    print(f"{mx:>12d} {1000.0 / mx:>23.2f} {d:>13.1f} {TG0 + d - 273.15:>10.1f}")
print("Lightly crosslinked rubbers (M_x ~ 5-10 kg/mol) barely change Tg; densely cured epoxies (M_x ~ 300-500)")
print("gain ~100 K. That is why a resin must be post-cured above its current Tg to reach full conversion:")
print("curing stalls ('vitrifies') once the rising Tg passes the cure temperature.")
