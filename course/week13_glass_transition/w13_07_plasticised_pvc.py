"""Elementary Polymer Physics - Week 13 - Example 7: plasticising PVC with DOP.

Rigid PVC (window frames, pipes) has Tg ~ 81 degC. Mixing in a low-Tg, compatible liquid such as
di(2-ethylhexyl) phthalate (DOP/DEHP, Tg ~ -85 degC) lowers Tg like a miscible blend and turns it into
flexible PVC (cables, flooring, tubing). Formulators quote the plasticiser in phr (parts per hundred
resin by mass). We use the Fox equation to tabulate Tg(phr) and to size the DOP needed for given targets,
and comment on why plasticisers migrate out.
Reading: Hiemenz & Lodge Chapter 12; Sears & Darby, The Technology of Plasticizers (1982).
"""

from polyphys.glass_transition import fox_equation, plasticizer_fraction_for_tg

TG_PVC, TG_DOP = 354.0, 188.0  # K
print(f"PVC Tg = {TG_PVC:.0f} K ({TG_PVC - 273.15:.0f} degC), DOP Tg = {TG_DOP:.0f} K ({TG_DOP - 273.15:.0f} degC)\n")


def phr(w):
    return 100.0 * w / (1.0 - w)


print(f"{'DOP [phr]':>10} {'w_DOP':>6} {'Tg Fox [K]':>11} {'Tg [degC]':>10}  state at 23 degC")
for p in (0, 10, 20, 30, 40, 50, 60, 80, 100):
    w = p / (100.0 + p)
    tg = fox_equation([1.0 - w, w], [TG_PVC, TG_DOP])
    state = "glassy, rigid" if tg > 296.15 + 10 else ("leathery (near Tg)" if tg > 296.15 - 15 else "rubbery, flexible")
    print(f"{p:>10d} {w:>6.3f} {tg:>11.1f} {tg - 273.15:>10.1f}  {state}")

print("\nHow much DOP for a given application?")
print(f"{'application':>28} {'target Tg [degC]':>17} {'w_DOP':>6} {'phr':>5}")
for label, target_c in (
    ("semi-rigid sheet", 40.0),
    ("garden hose (flexible at 23)", 0.0),
    ("cable sheath (to -20 degC)", -30.0),
):
    w = plasticizer_fraction_for_tg(target_c + 273.15, TG_PVC, TG_DOP)
    print(f"{label:>28} {target_c:>17.0f} {w:>6.3f} {phr(w):>5.0f}")

print("\nWhat this means: 40-60 phr DOP (the range used for flexible PVC) puts Tg well below room temperature.")
print("Fox is only a first estimate: real plasticised PVC has a very broad transition (concentration")
print("fluctuations) and its residual crystallinity keeps it from flowing. Because the plasticiser is a small")
print("molecule it diffuses and evaporates out over years - old PVC turns brittle as Tg climbs back up.")
