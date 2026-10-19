"""Example 42 - Degree of crystallinity of polyethylene and PET by density and by DSC.

A semicrystalline polymer is (to first order) a two-phase mixture of crystal and amorphous
material. Its density gives the mass crystallinity X_c = (rho_c/rho)(rho - rho_a)/(rho_c - rho_a);
its DSC melting endotherm gives X_c = (dH_m - dH_cc)/dH_m^0, where any cold crystallisation on
heating (dH_cc) must be subtracted and fillers removed from the sample mass. The two methods
measure different things and rarely agree to better than a few per cent.
The sample values below are illustrative but typical of commercial grades.

Reading: Strobl, "The Physics of Polymers", Chapter 4; Wunderlich, "Thermal Analysis of Polymeric Materials".
"""

from polyphys.crystallization import (
    PE_ENTHALPY_OF_FUSION,
    crystallinity_from_density,
    crystallinity_from_dsc,
    volume_crystallinity_from_density,
)

# reference values: crystal and amorphous density [g/cm^3], enthalpy of fusion of the 100 % crystal [J/g]
PE = {"rho_c": 1.000, "rho_a": 0.853, "dH0": PE_ENTHALPY_OF_FUSION}
PET = {"rho_c": 1.455, "rho_a": 1.335, "dH0": 140.0}

# name, density, dH_melting, dH_cold_crystallisation, filler mass fraction
pe_samples = [
    ("LDPE film", 0.918, 135.0, 0.0, 0.0),
    ("LLDPE", 0.925, 148.0, 0.0, 0.0),
    ("MDPE pipe", 0.935, 170.0, 0.0, 0.0),
    ("HDPE bottle", 0.960, 215.0, 0.0, 0.0),
    ("UHMWPE (nascent)", 0.945, 225.0, 0.0, 0.0),
]
pet_samples = [
    ("PET preform (quenched)", 1.337, 32.0, 30.0, 0.0),
    ("PET bottle wall (stretched)", 1.360, 38.0, 10.0, 0.0),
    ("PET fibre (drawn, annealed)", 1.385, 58.0, 0.0, 0.0),
    ("PET + 30 % glass fibre", None, 35.0, 0.0, 0.30),
]


def table(title, ref, samples):
    print(f"{title}: rho_c = {ref['rho_c']} g/cm^3, rho_a = {ref['rho_a']} g/cm^3, dH_m^0 = {ref['dH0']:.0f} J/g")
    print(
        f"{'sample':<28} {'rho':>6} {'X_c mass':>9} {'X_c vol':>8} {'dH_m':>6} {'dH_cc':>6} {'X_c DSC':>8} {'diff':>6}"
    )
    for name, rho, dhm, dhcc, filler in samples:
        x_dsc = crystallinity_from_dsc(dhm, ref["dH0"], dhcc, filler)
        if rho is None:
            print(f"{name:<28} {'-':>6} {'-':>9} {'-':>8} {dhm:>6.0f} {dhcc:>6.0f} {x_dsc:>8.3f} {'-':>6}")
            continue
        x_rho = crystallinity_from_density(rho, ref["rho_c"], ref["rho_a"])
        x_vol = volume_crystallinity_from_density(rho, ref["rho_c"], ref["rho_a"])
        print(
            f"{name:<28} {rho:>6.3f} {x_rho:>9.3f} {x_vol:>8.3f} {dhm:>6.0f} {dhcc:>6.0f} {x_dsc:>8.3f} "
            f"{x_dsc - x_rho:>+6.3f}"
        )
    print()


table("Polyethylene", PE, pe_samples)
table("Poly(ethylene terephthalate)", PET, pet_samples)

print("Sensitivity of the density method: dX_c/d rho for HDPE")
rho = 0.960
dx = (crystallinity_from_density(rho + 0.001, 1.0, 0.853) - crystallinity_from_density(rho, 1.0, 0.853)) / 0.001
print(f"   an error of 0.001 g/cm^3 in rho changes X_c by {dx * 0.001:.3f} (absolute)")

print("\nWhat this means:")
print("  - Branching (LDPE, LLDPE) limits PE crystallinity to 40-55 %; linear HDPE reaches 70-75 %.")
print("  - Without subtracting cold crystallisation the quenched preform would look ~23 % crystalline; it is")
print("    essentially amorphous. Oriented PET has a denser amorphous phase, so density overestimates X_c.")
print("  - Nascent UHMWPE reactor powder is porous: voids lower its density, so only DSC is meaningful.")
print("  - The density method fails for filled samples; DSC works if dH is divided by the polymer fraction.")
print("  - Volume crystallinity is always below mass crystallinity because the crystal is denser.")
