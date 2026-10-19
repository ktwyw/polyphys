"""Elementary Polymer Physics - Week 1 - Example 9: gelation (Flory-Stockmayer theory).

When some monomers have three or more functional groups the growing molecules branch,
and at a critical conversion p_c one molecule spans the whole reactor: the gel point.
Flory-Stockmayer: for A-A + B_f (fraction rho of A on branch units, stoichiometric ratio r)
p_c = 1 / sqrt(r (1 + rho (f - 2))); for self-condensing A_f monomers p_c = 1 / (f - 1).
Beyond p_c the system is an insoluble network (thermosets: epoxies, alkyds, polyurethane foams).
Reading: R&C Section 6.1 (introduction to gelation); Hiemenz & Lodge Section 2.7.
"""

from polyphys.polymerization import carothers, gel_point, gel_point_af

print("Self-condensation of A_f monomers (e.g. a triol with a triacid counted per group):")
for f in (3, 4, 6):
    print(f"  f = {f}: gel point p_c = {gel_point_af(f):.3f}")
print("More functional groups per monomer -> earlier gelation.\n")

print("A-A + B_3 systems (diacid + glycerol-type triol), stoichiometric (r = 1):")
print(f"{'rho (fraction of A on branch units)':>36} {'p_c':>7} {'X_n at p_c (Carothers)':>24}")
for rho in (1.0, 0.5, 0.2, 0.1, 0.05):
    pc = gel_point(3, r=1.0, rho=rho)
    print(f"{rho:>36.2f} {pc:>7.3f} {carothers(pc):>24.1f}")
print("rho = 1: every B is on a triol -> p_c = 0.707. Diluting the branch units with difunctional")
print("monomer postpones gelation but the sol at the gel point still has a SMALL X_n:")
print("gelation happens while most molecules are oligomers (the weight average diverges, not X_n).\n")

print("Effect of stoichiometric imbalance (A-A + B_3, rho = 1):")
for r in (1.0, 0.9, 0.8, 0.7, 0.6):
    pc = gel_point(3, r=r, rho=1.0)
    status = "gels" if pc <= 1.0 else "never gels (p_c > 1)"
    print(f"  r = {r}: p_c = {pc:.3f}  -> {status}")
print("With a large excess of B groups the A groups run out before the network connects.\n")

# Alkyd resin example: phthalic anhydride (A-A) + glycerol (B-3) + a fatty acid (monofunctional A)
print("Experimental gel points are a few percent ABOVE Flory-Stockmayer because intramolecular")
print("rings waste some bonds: e.g. glycerol/phthalic anhydride gels at p ~ 0.77 instead of 0.707.")
print("The theory is nevertheless the recipe tool: it tells how much polyol or chain stopper keeps a")
print("varnish soluble (p < p_c) until it is applied, and when a cast thermoset will set.")
