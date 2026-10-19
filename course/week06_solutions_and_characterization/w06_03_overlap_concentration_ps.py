"""Elementary Polymer Physics - Week 6 - Example 3: the overlap concentration c* of polystyrene.

Chains start to touch when the solution concentration equals the concentration inside one coil,
    c* = M / (N_A (4/3) pi R_g^3)   ~ M^(1 - 3 nu):  M^-1/2 (theta), M^-0.76 (good solvent).
Long chains overlap at remarkably low concentrations: a 1 % solution of a high polymer is usually
semidilute. A practical estimate uses the intrinsic viscosity, c* ~ 1/[eta] (the coil's hydrodynamic
volume per mass). Definitions differ by factors of 2-3; only the scaling is sharp.
Reading: R&C Section 1.7 and Chapter 5; Hiemenz & Lodge Chapter 9; de Gennes, Scaling Concepts, Chapter III.
"""

from polyphys.polymers import MARK_HOUWINK, POLYMERS
from polyphys.solutions import concentration_regime, overlap_concentration

ps = POLYMERS["PS"]
mh = MARK_HOUWINK[("PS", "toluene")]


def rg_good(M: float) -> float:
    """Approximate empirical R_g of PS in a good solvent (toluene/benzene), 0.0123 M^0.594 nm."""
    return 0.01234 * M**0.594


print("Overlap concentration of polystyrene (c* = 3 M / (4 pi N_A R_g^3); 1 kg/m3 = 1 g/L = 0.1 wt% approx.)")
print(
    f"{'M [kg/mol]':>10} {'R_g theta [nm]':>15} {'c* theta [g/L]':>15} {'R_g good [nm]':>14}"
    f" {'c* good [g/L]':>14} {'1/[eta] toluene [g/L]':>22}"
)
for M in (1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7):
    rg0, rg = ps.radius_of_gyration(M), rg_good(M)
    c_inv_eta = 1.0 / mh.intrinsic_viscosity(M) * 1e3  # (mL/g)^-1 = g/mL -> g/L
    print(
        f"{M / 1e3:>10.0f} {rg0:>15.1f} {overlap_concentration(M, rg0):>15.1f} {rg:>14.1f}"
        f" {overlap_concentration(M, rg):>14.1f} {c_inv_eta:>22.1f}"
    )

print("\nA tenfold increase in M lowers c* by 10^0.5 = 3.2 (theta) or 10^0.78 = 6 (good solvent).")
print("1/[eta] tracks the good-solvent c* within ~30 %, so viscometry gives a quick estimate.\n")

M = 1.0e6
cs = overlap_concentration(M, rg_good(M))
print(f"Which regime? PS {M / 1e3:.0f} kg/mol in toluene (c* = {cs:.1f} g/L)")
for c in (0.5, 2.0, 10.0, 50.0, 200.0):
    print(f"  c = {c:>6.1f} g/L  c/c* = {c / cs:>6.2f}  -> {concentration_regime(c, cs, c_double_star=300.0)}")
print("A 1 wt% solution (~10 g/L) of 1000 kg/mol PS is already ~2.5 c*: semidilute, the coils interpenetrate.")
