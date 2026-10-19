"""Example 5 - Gel point of a branched step-growth polymerisation (Flory-Stockmayer).

When some monomers carry f >= 3 functional groups the growing molecules branch, and at a
critical conversion p_c an infinite network (gel) appears. Flory-Stockmayer theory gives
p_c = 1 / sqrt(r (1 + rho (f - 2))) for A groups reacting with B groups, where rho is the
fraction of A groups on branching units and r the A/B stoichiometric ratio. Gelation in a
reactor is a disaster, so the recipe is designed to stop (or vitrify) safely below p_c.

Reading: R&C Section 6.4 (mean-field gelation); Hiemenz & Lodge Section 2.7.
"""

from polyphys.polymerization import gel_point, gel_point_af

print("Critical conversion p_c = 1/sqrt(r (1 + rho (f - 2))) for A_f branching units + B_2 (rho = 1)")
print(f"{'f':>4} " + " ".join(f"{'r=' + str(r):>8}" for r in (1.0, 0.9, 0.8, 0.7)))
for f in (3, 4, 6):
    print(f"{f:>4} " + " ".join(f"{gel_point(f, r):>8.3f}" for r in (1.0, 0.9, 0.8, 0.7)))
print("Lower r (excess B) delays the gel point; higher functionality brings it forward.")

print("\nSelf-condensation of A_f monomers: p_c = 1/(f - 1)")
for f in (3, 4, 6):
    print(f"  f = {f}: p_c = {gel_point_af(f):.3f}")

# A concrete recipe: glycerol (A_3, three OH) + ethylene glycol (A_2) + adipic acid (B_2)
print("\nRecipe: glycerol (A_3) + ethylene glycol (A_2) + adipic acid (B_2)")
print(f"{'glycerol [mol]':>14} {'glycol [mol]':>13} {'acid [mol]':>11} {'rho':>6} {'r':>6} {'p_c':>7} {'outcome':<16}")
for n_gly, n_eg, n_ad in ((1.0, 0.0, 1.5), (1.0, 1.0, 2.5), (0.5, 2.0, 2.75), (1.0, 3.0, 4.5), (1.0, 3.0, 6.5)):
    n_a = 3 * n_gly + 2 * n_eg  # OH groups
    n_b = 2 * n_ad  # COOH groups
    r = min(n_a, n_b) / max(n_a, n_b)  # r <= 1 by convention
    rho = 3 * n_gly / n_a  # fraction of OH groups on the trifunctional unit
    pc = gel_point(3, r, rho)
    note = "gels (p_c < 1)" if pc < 1.0 else "never gels"
    print(f"{n_gly:>14.2f} {n_eg:>13.2f} {n_ad:>11.2f} {rho:>6.3f} {r:>6.3f} {pc:>7.3f} {note:<16}")
print("A large excess of diacid (last row, r = 0.69) keeps p_c above 1: the resin can be cooked to completion.")

print("\nThe Flory-Stockmayer p_c ignores intramolecular loops, so real gel points are a few percent higher.")
print("Rule of thumb: stop the alkyd cook well before p_c, or dilute the trifunctional monomer.")
