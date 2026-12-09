"""Example 4 - Carothers equation: conversion, stoichiometry and reaction time in step growth.

In step-growth polymerisation every functional group reacts with equal probability, so
X_n = 1/(1 - p): a high molar mass needs conversions above 99 %. A stoichiometric imbalance
r = N_A/N_B < 1 (or a monofunctional additive) caps the attainable length at (1 + r)/(1 - r),
which is how industry controls M. For an externally catalysed polyesterification the
second-order kinetics give 1/(1 - p) = 1 + k [M]_0 t, so each doubling of X_n doubles the time.

Reading: R&C Section 1.6.2; Hiemenz & Lodge Sections 2.2-2.6.
"""

from polyphys.polymerization import (
    carothers,
    conversion_for_degree,
    monofunctional_ratio,
    step_growth_limit,
    step_growth_time,
)

M0 = 113.0  # g/mol, mean residue mass of a nylon-6,6 repeat half-unit (illustrative)

print("X_n versus conversion for exact stoichiometry (r = 1)")
print(f"{'p':>6} {'X_n':>8} {'M_n [g/mol]':>12}")
for p in (0.50, 0.90, 0.95, 0.98, 0.99, 0.995, 0.999):
    xn = carothers(p)
    print(f"{p:>6.3f} {xn:>8.1f} {xn * M0:>12,.0f}")

print("\nEffect of stoichiometric imbalance r at p = 0.99 and the limit at p = 1:")
print(f"{'r':>6} {'X_n (p=0.99)':>13} {'X_n max':>9}")
for r in (1.0, 0.995, 0.99, 0.98, 0.95, 0.90):
    print(f"{r:>6.3f} {carothers(0.99, r):>13.1f} {step_growth_limit(r):>9.1f}")

# Monofunctional additive: acetic acid added to a nylon salt to cap M_n at 15,000 g/mol
target_xn = 15_000.0 / M0
r_needed = (target_xn - 1.0) / (target_xn + 1.0)  # (1 + r)/(1 - r) = X_n  at p = 1
print(f"\nTo cap M_n at 15,000 g/mol (X_n = {target_xn:.0f}) even at full conversion, r = {r_needed:.4f}.")
moles_aa = 1.0  # mol diamine (A = -NH2, the minority functional group)
moles_bb = 1.0  # mol diacid (B = -COOH, paired with monofunctional acetic acid B')
mono = moles_aa / r_needed - moles_bb  # solve r = 2 N_AA / (2 N_BB + 2 N_B') for N_B'
print(f"  with equimolar diamine/diacid this needs {mono:.4f} mol of acetic acid per mol of diamine")
print(f"  check: r = {monofunctional_ratio(moles_aa, moles_bb, mono):.4f}")
p_needed = conversion_for_degree(100.0, r_needed)
print(
    f"  conversion needed for X_n = 100 with this r: p = {p_needed:.4f} (vs {conversion_for_degree(100.0):.4f} at r = 1)"
)

print("\nTime to reach a given X_n, externally catalysed polyesterification (k [M]_0 = 1e-3 1/s, illustrative):")
k, c0 = 1.0e-3, 1.0  # k in L/(mol s), [M]_0 in mol/L -> k [M]_0 = 1e-3 1/s
print(f"{'X_n':>6} {'p':>8} {'t [h]':>8}")
for xn in (10, 50, 100, 200, 500):
    p = conversion_for_degree(float(xn))
    print(f"{xn:>6} {p:>8.4f} {step_growth_time(k, c0, p) / 3600:>8.2f}")
print("Each doubling of X_n doubles the reaction time: the last percent of conversion is the slow part.")
