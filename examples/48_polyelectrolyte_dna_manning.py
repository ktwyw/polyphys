"""Example 48 - Polyelectrolytes: Bjerrum and Debye lengths, Manning condensation and DNA stiffness versus salt.

Two lengths control charged polymers in water. The Bjerrum length l_B = e^2/(4 pi eps k T) ~ 0.7 nm
is where two unit charges interact with k T; the Debye length kappa^-1 = 0.304 nm / sqrt(I [M])
is the range of screened electrostatics. If charges along a chain are closer than l_B (Manning
parameter xi = l_B/A > 1), counterions condense until the effective spacing is l_B. Unscreened
repulsion stiffens the chain: Odijk-Skolnick-Fixman add l_OSF = l_B/(4 kappa^2 A^2) to the
intrinsic persistence length. DNA (two phosphates per 0.34 nm base pair, A = 0.17 nm) is the
textbook example.

Reading: R&C Section 6.6 (polyelectrolyte solutions); Manning, J. Chem. Phys. 51, 924 (1969);
Odijk, J. Polym. Sci. Polym. Phys. 15, 477 (1977); Skolnick & Fixman, Macromolecules 10, 944 (1977).
"""

from polyphys.constants import KELVIN_OFFSET as C
from polyphys.ideal_chain import DNA_RISE_PER_BASE_PAIR
from polyphys.polyelectrolytes import (
    bjerrum_length,
    condensed_fraction,
    debye_length,
    effective_charge_spacing,
    ionic_strength,
    manning_parameter,
    osf_persistence_length,
    total_persistence_length,
)

print("1) Bjerrum length in different solvents")
print(f"{'solvent':<12} {'eps_r':>6} {'T [degC]':>9} {'l_B [nm]':>9}")
for name, eps, tc in (("water", 78.4, 25), ("water", 55.5, 100), ("methanol", 32.6, 25), ("ethanol", 24.5, 25)):
    print(f"{name:<12} {eps:>6.1f} {tc:>9} {bjerrum_length(tc + C, eps):>9.3f}")

print("\n2) Debye screening length in water at 25 degC")
print(f"{'salt':<26} {'I [mol/L]':>10} {'1/kappa [nm]':>13}")
salts = [
    ("pure water (pH 7)", ionic_strength([1e-7, 1e-7], [1, -1])),
    ("1 mM NaCl", ionic_strength([1e-3, 1e-3], [1, -1])),
    ("10 mM NaCl", ionic_strength([1e-2, 1e-2], [1, -1])),
    ("10 mM MgCl2", ionic_strength([1e-2, 2e-2], [2, -1])),
    ("physiological (150 mM)", ionic_strength([0.15, 0.15], [1, -1])),
    ("seawater (~0.7 M)", 0.7),
    ("1 M NaCl", ionic_strength([1.0, 1.0], [1, -1])),
]
for name, ion in salts:
    print(f"{name:<26} {ion:>10.2g} {debye_length(ion):>13.3g}")

print("\n3) Manning condensation for several polyelectrolytes (25 degC, water)")
A_DNA = DNA_RISE_PER_BASE_PAIR / 2.0
chains = [
    ("ds-DNA", A_DNA),
    ("NaPSS (fully sulfonated)", 0.25),
    ("sodium polyacrylate", 0.25),
    ("hyaluronan", 1.0),
    ("50 % charged PSS", 0.50),
]
print(f"{'polyelectrolyte':<26} {'A [nm]':>7} {'xi':>6} {'condensed z=1':>14} {'z=2':>6} {'z=3':>6} {'A_eff [nm]':>11}")
for name, a in chains:
    print(
        f"{name:<26} {a:>7.3f} {manning_parameter(a):>6.2f} {condensed_fraction(a, 1):>14.2f} "
        f"{condensed_fraction(a, 2):>6.2f} {condensed_fraction(a, 3):>6.2f} {effective_charge_spacing(a):>11.3f}"
    )
print(f"   DNA keeps only {1 - condensed_fraction(A_DNA):.0%} of its bare charge with Na+, and ~8 % with trivalent")
print("   spermidine - which is why multivalent ions can collapse ('condense') DNA into compact toroids.")

print("\n4) Persistence length of DNA versus NaCl concentration (OSF, with Manning-renormalised charge)")
l0 = 46.0  # nm, intrinsic (high-salt) persistence length of DNA
print(f"   intrinsic l_0 = {l0:.0f} nm")
print(f"{'NaCl [mM]':>10} {'1/kappa [nm]':>13} {'l_OSF [nm]':>11} {'l_p total [nm]':>15}")
for mm in (0.5, 1, 2, 5, 10, 20, 50, 100, 150, 500, 1000):
    ion = mm * 1e-3
    print(
        f"{mm:>10g} {debye_length(ion):>13.2f} {osf_persistence_length(A_DNA, ion):>11.2f} "
        f"{total_persistence_length(l0, A_DNA, ion):>15.1f}"
    )

print("\n   A flexible polyelectrolyte (NaPSS, l_0 ~ 1 nm) is affected far more:")
for mm in (1, 10, 100, 1000):
    ion = mm * 1e-3
    lp = total_persistence_length(1.0, 0.25, ion)
    print(f"   {mm:>5} mM NaCl: l_p = {lp:6.1f} nm  ({lp / 1.0:.1f} x the intrinsic value)")

print("\nWhat this means:")
print("  - Above ~10 mM salt, electrostatics are screened within a few nm and DNA's l_p is ~50 nm - mostly intrinsic.")
print("  - Below ~1 mM salt the electrostatic part dominates: DNA stiffens towards l_p ~ 80-100 nm.")
print(
    "  - For flexible chains the OSF result is debated: some theories and experiments find l_e ~ 1/kappa, not 1/kappa^2."
)
print("  - Condensation caps the effective charge density at one charge per l_B, independent of chemistry.")
