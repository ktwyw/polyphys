"""Elementary Polymer Physics - Week 14 - Example 2: degree of crystallinity from density and from DSC.

A semicrystalline polymer is (to first order) a two-phase mixture of crystal and amorphous material.
Density: 1/rho = X_c/rho_c + (1 - X_c)/rho_a gives the mass crystallinity
X_c = (rho_c/rho)(rho - rho_a)/(rho_c - rho_a). DSC: X_c = (dH_m - dH_cc)/(dH_m^0 (1 - w_filler)),
where dH_m^0 is the enthalpy of fusion of a 100 % crystal and dH_cc any cold crystallisation during the
scan. We apply both to illustrative samples and discuss why the two numbers rarely agree.
Reading: Hiemenz & Lodge Chapter 13; Strobl Chapter 4; Wunderlich, Macromolecular Physics Vol. 3.
"""

from polyphys.crystallization import (
    PE_ENTHALPY_OF_FUSION,
    crystallinity_from_density,
    crystallinity_from_dsc,
    volume_crystallinity_from_density,
)

# Reference data: crystal density, amorphous density [g/cm^3], dH_m^0 [J/g] (approximate literature values).
REF = {
    "PE": (1.000, 0.853, PE_ENTHALPY_OF_FUSION),
    "iPP": (0.946, 0.854, 207.0),
    "PET": (1.455, 1.335, 140.0),
    "PEO": (1.239, 1.124, 197.0),
}
# Illustrative samples: polymer, density, dH_m, dH_cc (cold crystallisation) [J/g], filler mass fraction.
SAMPLES = [
    ("LDPE film", "PE", 0.920, 120.0, 0.0, 0.0),
    ("HDPE bottle", "PE", 0.960, 205.0, 0.0, 0.0),
    ("iPP injection moulding", "iPP", 0.905, 98.0, 0.0, 0.0),
    ("PET bottle wall", "PET", 1.380, 48.0, 0.0, 0.0),
    ("quenched PET sheet", "PET", 1.337, 36.0, 33.0, 0.0),
    ("PEO 100k powder", "PEO", 1.205, 140.0, 0.0, 0.0),
]

print(f"{'polymer':>7} {'rho_c':>6} {'rho_a':>6} {'dH_m^0 [J/g]':>13}")
for k, (rc, ra, h0) in REF.items():
    print(f"{k:>7} {rc:>6.3f} {ra:>6.3f} {h0:>13.0f}")

print(
    f"\n{'sample':>23} {'rho':>6} {'X_c,mass (rho)':>15} {'X_c,vol (rho)':>14} {'dH_m':>5} {'dH_cc':>6} {'X_c (DSC)':>10}"
)
for name, poly, rho, hm, hcc, wf in SAMPLES:
    rc, ra, h0 = REF[poly]
    x_rho = crystallinity_from_density(rho, rc, ra)
    x_vol = volume_crystallinity_from_density(rho, rc, ra)
    x_dsc = crystallinity_from_dsc(hm, h0, hcc, wf)
    print(f"{name:>23} {rho:>6.3f} {x_rho:>15.3f} {x_vol:>14.3f} {hm:>5.0f} {hcc:>6.0f} {x_dsc:>10.3f}")

# Filled compound: the polymer crystallinity must be normalised by the polymer mass only.
hm_filled, wf = 68.0, 0.30
print(f"\n30 wt% glass-fibre iPP, dH_m = {hm_filled:.0f} J/g of compound:")
print(
    f"  naive X_c = {crystallinity_from_dsc(hm_filled, 207.0):.3f}; corrected for filler = "
    f"{crystallinity_from_dsc(hm_filled, 207.0, filler_fraction=wf):.3f}"
)

print("\nWhat this means: density usually gives a higher X_c than DSC. The two-phase model ignores the")
print("interphase (and voids), and dH_m^0 is quoted at T_m^0, whereas real crystals melt lower with less")
print("enthalpy. Always quote the method. The quenched PET sheet melts only what it crystallised during the")
print("scan (dH_m ~ dH_cc), so it was essentially amorphous before the measurement - as its density says.")
