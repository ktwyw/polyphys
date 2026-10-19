"""Elementary Polymer Physics - Week 14 - Example 9: the two electrostatic lengths, Bjerrum and Debye.

Two lengths control charged polymers in solution. The Bjerrum length l_B = e^2/(4 pi eps_0 eps_r k T)
is the distance at which two elementary charges interact with k T (0.71 nm in water at 25 degC); it
depends on the solvent and temperature. The Debye length kappa^-1 = (8 pi l_B N_A I)^(-1/2) is the range
over which salt screens a charge; it depends on the ionic strength I = 1/2 sum c_i z_i^2. We tabulate
both for common solvents and salt solutions, including physiological buffer.
Reading: Dobrynin & Rubinstein, Prog. Polym. Sci. 30, 1049 (2005);
Israelachvili, Intermolecular and Surface Forces, Ch. 3 and 14.
"""

from polyphys.polyelectrolytes import bjerrum_length, debye_length, ionic_strength

print("Bjerrum length in different solvents at 25 degC")
print(f"{'solvent':>10} {'eps_r':>6} {'l_B [nm]':>9}")
for name, eps in (
    ("water", 78.4),
    ("DMSO", 46.7),
    ("methanol", 32.7),
    ("ethanol", 24.5),
    ("THF", 7.5),
    ("hexane", 1.9),
):
    print(f"{name:>10} {eps:>6.1f} {bjerrum_length(298.15, eps):>9.2f}")
print("In low-eps solvents l_B >> ion size: ions pair up and the 'polyelectrolyte' is effectively neutral.")

print("\nWater at different temperatures (eps_r falls with T, so l_B barely changes)")
for t_c, eps in ((0.0, 87.9), (25.0, 78.4), (50.0, 69.9), (90.0, 58.3)):
    print(f"  {t_c:>4.0f} degC: eps_r = {eps:.1f}, l_B = {bjerrum_length(t_c + 273.15, eps):.3f} nm")

print("\nIonic strength and Debye length of aqueous salt solutions at 25 degC")
print(f"{'solution':>24} {'I [mol/L]':>10} {'1/kappa [nm]':>13}")
cases = [
    ("pure water (pH 7)", [1e-7, 1e-7], [1, -1]),
    ("1 mM NaCl", [1e-3, 1e-3], [1, -1]),
    ("10 mM NaCl", [1e-2, 1e-2], [1, -1]),
    ("10 mM CaCl2", [1e-2, 2e-2], [2, -1]),
    ("10 mM MgSO4", [1e-2, 1e-2], [2, -2]),
    ("PBS (~150 mM NaCl)", [0.150, 0.150], [1, -1]),
    ("0.5 M NaCl (seawater)", [0.5, 0.5], [1, -1]),
    ("1 M NaCl", [1.0, 1.0], [1, -1]),
]
for name, conc, val in cases:
    i_s = ionic_strength(conc, val)
    print(f"{name:>24} {i_s:>10.2e} {debye_length(i_s):>13.2f}")
print(f"Rule of thumb in water: 1/kappa = 0.304 nm / sqrt(I [M]) (check at 0.1 M: {debye_length(0.1):.3f} nm)")
print("\nWhat this means: in physiological buffer electrostatics is screened beyond ~0.8 nm, about one l_B -")
print("so charged polymers behave almost like neutral ones. In deionised water the range is ~1 um and charges")
print("dominate everything (chain stretching, high solution viscosity, Examples 10-12). Divalent ions screen")
print("more strongly per mole because I weighs z^2.")
