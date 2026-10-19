"""Elementary Polymer Physics - Week 1 - Example 11: copolymer composition drift with conversion.

In a radical copolymerisation the instantaneous copolymer composition F_1 follows the
Mayo-Lewis equation F_1 = (r_1 f_1^2 + f_1 f_2) / (r_1 f_1^2 + 2 f_1 f_2 + r_2 f_2^2).
Unless the feed is azeotropic (F_1 = f_1), the more reactive monomer is used up faster,
the feed f_1 drifts and chains made late differ from chains made early (Skeist equation,
d f_1 / d ln M = f_1 - F_1). The batch product is a blend of compositions.
Reading: Hiemenz & Lodge Chapter 5 (copolymers); Odian Sections 6.2-6.5.
"""

from polyphys.polymerization import azeotrope, composition_drift, copolymer_type, mayo_lewis

# Styrene (1) / methyl methacrylate (2) at 60 degC: r_1 = 0.52, r_2 = 0.46 (Polymer Handbook, rounded)
# Styrene (1) / vinyl acetate (2) at 60 degC:      r_1 = 55,   r_2 = 0.01
systems = [("styrene / MMA", 0.52, 0.46), ("styrene / vinyl acetate", 55.0, 0.01)]

for name, r1, r2 in systems:
    az = azeotrope(r1, r2)
    print(f"{name}: r_1 = {r1}, r_2 = {r2}, r_1 r_2 = {r1 * r2:.3f} (library class: {copolymer_type(r1, r2)})")
    print(f"  azeotropic feed f_1 = {az:.3f}" if az is not None else "  no azeotrope")
    print(f"  {'f_1':>5} " + " ".join(f"{f:>6.2f}" for f in (0.1, 0.3, 0.5, 0.7, 0.9)))
    print(f"  {'F_1':>5} " + " ".join(f"{mayo_lewis(f, r1, r2):>6.3f}" for f in (0.1, 0.3, 0.5, 0.7, 0.9)))
    print()

# Batch drift: 50/50 molar feed, follow f_1 and F_1 with conversion and the cumulative composition
f1_0 = 0.5
print(f"Batch copolymerisation from f_1 = {f1_0} - instantaneous (F_1) and cumulative (<F_1>) composition")
print(f"{'':>10} | {'styrene / MMA':^20} | {'styrene / vinyl acetate':^23}")
print(f"{'conversion':>10}" + f" | {'f_1':>6} {'F_1':>6} {'<F_1>':>6}" * 2)
tables = {name: composition_drift(f1_0, r1, r2, conversion=0.99, steps=4000) for name, r1, r2 in systems}
for target in (0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99):
    row = f"{target:>10.2f}"
    for name, _, _ in systems:
        rows = tables[name]
        conv, f1, big_f1 = min(rows, key=lambda r: abs(r[0] - target))
        # mole balance: monomer-1 already in polymer = f1_0 - (1 - X) f1, divided by X
        cum = big_f1 if conv < 1e-9 else (f1_0 - (1.0 - conv) * f1) / conv
        row += f" | {f1:>6.3f} {big_f1:>6.3f} {cum:>6.3f}"
    print(row)

print("\nS/MMA (r_1 r_2 ~ 0.24) is close to its azeotrope (f_1 = 0.53): F_1 barely moves, the product is uniform.")
print("S/VAc has a moderate r_1 r_2 but r_1 >> 1 >> r_2: each radical strongly prefers styrene.")
print("So the first ~50 % conversion makes almost pure polystyrene, then the feed runs out of styrene and the")
print("rest is nearly pure PVAc - a blend, not a copolymer. Industrially the faster monomer is fed")
print("continuously ('starved feed') to hold f_1, and hence F_1, constant.")
