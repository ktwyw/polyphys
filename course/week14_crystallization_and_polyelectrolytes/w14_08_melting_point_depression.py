"""Elementary Polymer Physics - Week 14 - Example 8: melting-point depression by a diluent (and comonomers).

A diluent lowers the chemical potential of the amorphous phase, so crystals melt lower. Equating the
Flory-Huggins chemical potential of a repeat unit in solution with that in the crystal gives
1/T_m - 1/T_m^0 = (R V_u / (dH_u V_1)) (phi_1 - chi phi_1^2). Plotting (1/T_m - 1/T_m^0)/phi_1 against
phi_1 yields dH_u from the intercept and chi from the slope - the classic way to measure the heat of
fusion per repeat unit without knowing the crystallinity. Non-crystallisable comonomers (branches in
LLDPE) act similarly: 1/T_m - 1/T_m^0 = -(R/dH_u) ln X_A.
Reading: Flory, Principles of Polymer Chemistry Ch. XIII; Mandelkern, Crystallization of Polymers Vol. 1;
Hiemenz & Lodge Chapter 13.
"""

import random

from polyphys.constants import R_GAS
from polyphys.crystallization import (
    entropy_of_fusion,
    melting_point_depression_copolymer,
    melting_point_depression_diluent,
    melting_point_molar_mass,
)

TM0 = 418.7  # K, PE
DH_U = 8220.0  # J/mol per -CH2-CH2- repeat (293 J/g x 28.05 g/mol)
V_U = 28.05 / 0.853  # cm^3/mol, amorphous repeat-unit volume
print(
    f"PE: T_m^0 = {TM0} K, dH_u = {DH_U:.0f} J/mol, V_u = {V_U:.1f} cm^3/mol, "
    f"dS_u = {entropy_of_fusion(DH_U, TM0):.1f} J/(mol K)\n"
)

DILUENTS = {
    "p-xylene (chi 0.35)": (123.0, 0.35),
    "a-chloronaphthalene (chi 0.15)": (136.0, 0.15),
    "poor diluent (chi 0.9)": (123.0, 0.9),
}
print(f"{'phi_diluent':>11} " + " ".join(f"{k:>31}" for k in DILUENTS))
for phi in (0.0, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9):
    row = [melting_point_depression_diluent(TM0, phi, chi, DH_U, V_U, v1) - 273.15 for v1, chi in DILUENTS.values()]
    print(f"{phi:>11.1f} " + " ".join(f"{t:>26.1f} degC" for t in row))
print("For chi > 1/2 the curve turns back up: the solution splits into two liquids (a monotectic), and the")
print("melting point stops falling - a poor diluent hardly depresses T_m.")

# Illustrative data: PE in p-xylene; recover dH_u and chi from the linearised Flory plot.
rng = random.Random(8)
phis = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
tms = [melting_point_depression_diluent(TM0, p, 0.35, DH_U, V_U, 123.0) + rng.uniform(-0.3, 0.3) for p in phis]
xs = phis
ys = [(1.0 / t - 1.0 / TM0) / p for t, p in zip(tms, phis)]
n = len(xs)
mx, my = sum(xs) / n, sum(ys) / n
slope = sum((a - mx) * (b - my) for a, b in zip(xs, ys)) / sum((a - mx) ** 2 for a in xs)
intercept = my - slope * mx
dh_fit = R_GAS * V_U / (123.0 * intercept)  # intercept = R V_u / (dH_u V_1)
chi_fit = -slope / intercept  # slope = -chi * intercept
print("\nIllustrative T_m of PE gels in p-xylene, and the Flory plot")
print(f"{'phi_1':>6} {'T_m [degC]':>11} {'(1/T_m - 1/T_m^0)/phi_1 [1/K]':>31}")
for p, t, y in zip(phis, tms, ys):
    print(f"{p:>6.1f} {t - 273.15:>11.1f} {y:>31.3e}")
print(f"Fit: dH_u = {dh_fit:.0f} J/mol ({dh_fit / 28.05:.0f} J/g), chi = {chi_fit:.2f}  (input 8220 J/mol, 0.35)")

print("\nComonomer and chain-end depression (Flory)")
for xa in (1.0, 0.99, 0.98, 0.95, 0.90):
    t = melting_point_depression_copolymer(TM0, xa, DH_U)
    print(
        f"  X_A = {xa:.2f} crystallisable units ({(1 - xa) * 100:.0f} mol% comonomer): T_m^eq = {t - 273.15:.1f} degC"
    )
for mn in (1e3, 5e3, 2e4, 1e5):
    t = melting_point_molar_mass(TM0, mn, 28.05, DH_U)
    print(f"  M_n = {mn:>8.0f} g/mol: T_m^eq = {t - 273.15:.1f} degC")
print("\nWhat this means: dissolving a semicrystalline polymer needs T above the depressed T_m (PE dissolves in")
print("hot xylene at ~110-120 degC, never at room temperature). Copolymer depressions are equilibrium values;")
print("real LLDPE melts lower still because the short ethylene sequences make thin lamellae (Example 5).")
