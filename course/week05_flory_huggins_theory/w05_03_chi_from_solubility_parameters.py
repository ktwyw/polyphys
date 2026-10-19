"""Elementary Polymer Physics - Week 5 - Example 3: estimating chi from Hildebrand solubility parameters.

The solubility parameter delta = sqrt(cohesive energy density) = sqrt((dH_vap - R T) / V) measures how
strongly molecules of a liquid hold together. Regular-solution theory gives the contact part of chi
as V_1 (delta_1 - delta_2)^2 / (R T), with V_1 the solvent molar volume; an empirical entropic term
~0.34 is added:   chi ~ 0.34 + V_1 (delta_1 - delta_2)^2 / (R T).
"Like dissolves like": a solvent is good when |delta_1 - delta_2| < ~2-3 MPa^1/2. The estimate
ignores polarity and hydrogen bonding, and fails when those matter (Hansen parameters fix this).
Reading: R&C Section 4.2; Hiemenz & Lodge Chapter 7; Hansen, Solubility Parameters (2007).
"""

import math

from polyphys.constants import R_GAS
from polyphys.real_chain import solvent_quality

T = 298.15
RT = R_GAS * T

# delta from the heat of vaporisation (25 degC): delta^2 = (dH_vap - RT) / V
print("Solubility parameter from the cohesive energy density, 25 degC")
print(f"{'solvent':<12} {'dH_vap [kJ/mol]':>16} {'V [cm3/mol]':>12} {'delta [MPa^1/2]':>16}")
for name, dh, v in [("n-hexane", 31.6, 131.6), ("cyclohexane", 33.0, 108.7), ("toluene", 38.0, 106.8)]:
    ced = (dh * 1e3 - RT) / (v * 1e-6)  # J/m^3 = Pa
    print(f"{name:<12} {dh:>16.1f} {v:>12.1f} {math.sqrt(ced) / 1e3:>16.1f}")
print("(sqrt(Pa) / 1000 = MPa^1/2)\n")

SOLVENTS = {  # delta [MPa^1/2], molar volume [cm^3/mol]  (typical handbook values)
    "n-hexane": (14.9, 131.6),
    "cyclohexane": (16.8, 108.7),
    "toluene": (18.2, 106.8),
    "chloroform": (19.0, 80.7),
    "THF": (19.4, 81.7),
    "acetone": (20.0, 74.0),
    "ethanol": (26.5, 58.5),
    "methanol": (29.6, 40.7),
    "water": (47.8, 18.0),
}
POLYMERS = {"PS": 18.6, "PMMA": 19.0}  # delta [MPa^1/2]
KNOWN = {  # what experiment says for high-molar-mass polymer at room temperature
    ("PS", "cyclohexane"): "theta at 34.5 degC (poor below)",
    ("PS", "acetone"): "NON-solvent (Hildebrand fails)",
    ("PS", "toluene"): "good (chi ~ 0.44)",
    ("PS", "THF"): "good",
    ("PS", "chloroform"): "good",
    ("PS", "n-hexane"): "non-solvent",
    ("PS", "ethanol"): "non-solvent",
    ("PS", "methanol"): "non-solvent (precipitant)",
    ("PS", "water"): "non-solvent",
    ("PMMA", "n-hexane"): "non-solvent",
    ("PMMA", "cyclohexane"): "non-solvent",
    ("PMMA", "chloroform"): "good",
    ("PMMA", "THF"): "good",
    ("PMMA", "ethanol"): "non-solvent at 25 degC",
    ("PMMA", "acetone"): "good",
    ("PMMA", "toluene"): "good",
    ("PMMA", "methanol"): "non-solvent (precipitant)",
    ("PMMA", "water"): "non-solvent",
}


def chi_hildebrand(delta_p: float, delta_s: float, v_s: float) -> float:
    """chi = 0.34 + V_1 (delta_1 - delta_2)^2 / (R T); delta in MPa^1/2, V in cm^3/mol."""
    return 0.34 + v_s * (delta_s - delta_p) ** 2 / RT  # cm^3/mol * MPa = J/mol


for poly, dp in POLYMERS.items():
    print(f"{poly} (delta = {dp} MPa^1/2) at 25 degC")
    print(f"{'solvent':<12} {'delta':>6} {'|d1-d2|':>8} {'chi est.':>9} {'predicted':>10}  experiment")
    for name, (ds, vs) in sorted(SOLVENTS.items(), key=lambda kv: kv[1][0]):
        chi = chi_hildebrand(dp, ds, vs)
        quality = solvent_quality(chi, tol=0.02)
        print(f"{name:<12} {ds:>6.1f} {abs(ds - dp):>8.1f} {chi:>9.3f} {quality:>10}  {KNOWN.get((poly, name), '')}")
    print()

print("The ranking is right: hexane, alcohols and water are precipitants, aromatic and chlorinated")
print("solvents dissolve PS. But acetone (polar, delta close to PS) is a non-solvent for high-M PS, and")
print("the absolute chi for PS/toluene (0.35 predicted vs 0.44 measured) is off: use Hildebrand to screen")
print("solvents, then measure chi (osmometry, light scattering, Week 6) for anything quantitative.")
