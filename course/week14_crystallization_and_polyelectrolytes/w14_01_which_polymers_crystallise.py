"""Elementary Polymer Physics - Week 14 - Example 1: which polymers crystallise?

Only chains that are regular enough to pack into a lattice crystallise: linear PE, isotactic
PP, PEO, PDMS and cis-1,4-PI do; atactic PS, PMMA and random PB do not (their Tm is None
in the database). A semicrystalline polymer has TWO transitions, a glass transition of the
amorphous fraction and a melting point, and the empirical "two-thirds rule" Tg/Tm ~ 0.5-0.8
(Boyer-Beaman) links them. We check the rule against the database.
Reading: Hiemenz & Lodge, Sections 13.1-13.2; Strobl, Chapter 5.
"""

from polyphys.polymers import POLYMERS

REGULARITY = {
    "PE": "linear, no side groups",
    "PP": "isotactic grade crystallises (atactic does not)",
    "PIB": "two CH3 per repeat; crystallises only on stretching",
    "PS": "atactic: random phenyl placement",
    "PMMA": "atactic: random ester placement",
    "PDMS": "flexible, regular; crystallises below -40 degC",
    "PEO": "regular, helical crystals",
    "PI": "cis-1,4 (natural rubber): slow, strain-induced",
    "PB": "mixed cis/trans: irregular",
}

print("Thermal transitions of common polymers (database values, Tm = equilibrium melting point)")
print(
    f"{'polymer':>7} {'Tg [K]':>7} {'Tg [degC]':>9} {'Tm [K]':>7} {'Tm [degC]':>9} {'Tg/Tm':>6}  regularity / comment"
)
ratios = []
for key, p in POLYMERS.items():
    tg_c = p.Tg - 273.15
    if p.Tm is None:
        print(f"{key:>7} {p.Tg:>7.0f} {tg_c:>9.0f} {'-':>7} {'-':>9} {'-':>6}  amorphous: {REGULARITY[key]}")
        continue
    ratio = p.Tg / p.Tm  # both in kelvin: the rule only makes sense on the absolute scale
    ratios.append(ratio)
    print(f"{key:>7} {p.Tg:>7.0f} {tg_c:>9.0f} {p.Tm:>7.0f} {p.Tm - 273.15:>9.0f} {ratio:>6.2f}  {REGULARITY[key]}")

mean = sum(ratios) / len(ratios)
print(f"\nMean Tg/Tm of the crystallisable polymers: {mean:.2f} (rule of thumb 0.5-0.8, 'about 2/3').")
print("Symmetric chains such as PE and PDMS sit near 1/2; chains with bulky or polar side groups move towards 0.8.")
print("The ratio is useful: knowing Tg of a new crystallisable polymer gives a first guess of Tm (and vice versa).")

print("\nWhat the two transitions mean for use:")
print("  T < Tg       : glassy amorphous phase + crystals  -> stiff, often brittle (PET bottle at room temperature)")
print("  Tg < T < Tm  : rubbery amorphous phase + crystals -> tough, leathery (HDPE, PP at room temperature)")
print("  T > Tm       : melt                                -> processing window")
for key in ("PE", "PP", "PDMS", "PEO"):
    p = POLYMERS[key]
    state = "glassy + crystalline" if 298.15 < p.Tg else ("rubbery + crystalline" if 298.15 < p.Tm else "melt")
    print(f"  {key:>5} at 25 degC: {state}")
print("\nRemember: Tg and Tm are kinetic/thermodynamic quantities of different phases; a sample at 25 degC is never")
print("100 % crystalline, so the properties are a mixture of both phases (Example 2).")
