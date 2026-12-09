"""Elementary Polymer Physics - Week 1 - Example 7: Carothers equation and stoichiometric control.

For A-A + B-B step growth with a stoichiometric ratio r = N_A / N_B <= 1 the Carothers
equation gives X_n = (1 + r) / (1 + r - 2 r p). At full conversion X_n -> (1 + r) / (1 - r),
so a 1 % excess of one monomer caps X_n at ~200. Industry uses exactly this: a controlled
excess of diacid or diol, or a monofunctional additive (acetic acid in nylon-6,6),
fixes the molar mass of the product. The effective ratio with a monofunctional B' is
r = N_A / (N_B + 2 N_B').
Reading: Hiemenz & Lodge Sections 2.2-2.5; R&C Chapter 1.
"""

from polyphys.polymerization import carothers, conversion_for_degree, monofunctional_ratio, step_growth_limit

m0 = 113.0  # g/mol per repeat unit, nylon-6,6 has 226 g/mol per (diamine + diacid) pair -> 113 per unit

print("Carothers equation X_n(p, r) for A-A + B-B step growth:")
print(f"{'p':>6} " + " ".join(f"{'r = ' + str(r):>10}" for r in (1.0, 0.99, 0.98, 0.95, 0.90)))
for p in (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0):
    row = " ".join(f"{carothers(p, r):>10.1f}" for r in (1.0, 0.99, 0.98, 0.95, 0.90))
    print(f"{p:>6} {row}")
print("With perfect stoichiometry X_n diverges as p -> 1; with r < 1 it saturates at (1 + r)/(1 - r).\n")

print("Maximum degree of polymerisation at full conversion:")
for r in (0.999, 0.99, 0.98, 0.95):
    print(
        f"  r = {r}: X_n,max = {step_growth_limit(r):>7.1f}, M_n,max = {step_growth_limit(r) * m0:>9,.0f} g/mol  (excess of B = {100 * (1 / r - 1):.1f} %)"
    )
print("Weighing errors of 1 % already limit the molar mass to ~20 kg/mol - this is why nylon salt is")
print("recrystallised to fix the 1:1 diamine/diacid ratio before polymerisation.\n")

target_xn = 150.0  # typical nylon-6,6 for fibres (M_n ~ 17 kg/mol)
print(f"Target X_n = {target_xn:.0f} (M_n = {target_xn * m0:,.0f} g/mol):")
for r in (1.0, 0.995, 0.99):
    try:
        p_req = conversion_for_degree(target_xn, r)
        print(f"  r = {r}: conversion needed p = {p_req:.4f}")
    except ValueError as err:
        print(f"  r = {r}: {err}")

# monofunctional additive: nylon-6,6 with acetic acid as a chain stopper
moles_diamine, moles_diacid = 1.000, 1.000
for mono in (0.0, 0.005, 0.010, 0.020):
    r_eff = monofunctional_ratio(moles_diamine, moles_diacid, mono)  # r = N_A / (N_B + 2 N_B')
    print(
        f"  {mono * 100:>4.1f} mol % acetic acid (per mol diacid): r_eff = {r_eff:.4f}, X_n at p = 0.999 -> {carothers(0.999, r_eff):>6.1f}, limit {step_growth_limit(r_eff):>6.1f}"
    )
print("Each monofunctional molecule caps one chain end; 1 mol % stops the chain length at ~200 units,")
print("so molar mass can be set by the recipe independently of how far the reaction is pushed.")
