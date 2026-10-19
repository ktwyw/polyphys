"""Elementary Polymer Physics - Week 14 - Example 10: Manning counterion condensation on DNA and other polyions.

Treat a polyelectrolyte as a line of charges with axial spacing A. If the Manning parameter
xi = l_B / A exceeds 1/z (z = counterion valence), the electrostatic attraction beats the entropy of
releasing counterions to infinity and a fraction 1 - 1/(z xi) of them "condenses" onto the chain,
renormalising the effective spacing to l_B / z. Double-stranded DNA (two phosphates per 0.34 nm rise,
A = 0.17 nm) has xi ~ 4.2: three quarters of its Na+ ions are condensed. We tabulate xi and the condensed
fraction for DNA, NaPSS and partially neutralised poly(acrylic acid).
Reading: Manning, J. Chem. Phys. 51, 924 (1969); Dobrynin &
Rubinstein, Prog. Polym. Sci. 30, 1049 (2005), Section 3.
"""

from polyphys.polyelectrolytes import bjerrum_length, condensed_fraction, effective_charge_spacing, manning_parameter

lb = bjerrum_length()
print(f"Water, 25 degC: l_B = {lb:.3f} nm\n")
print(f"{'polyion':>28} {'A [nm]':>7} {'xi':>6} {'condensed (z=1)':>16} {'A_eff [nm]':>11} {'net charge left':>16}")
CASES = [
    ("dsDNA", 0.17),
    ("NaPSS (fully sulfonated)", 0.25),
    ("PAA, 100 % ionised", 0.25),
    ("PAA, 50 % ionised", 0.50),
    ("PAA, 25 % ionised", 1.00),
    ("ssDNA (stretched)", 0.60),
    ("hyaluronan", 1.00),
]
for name, a in CASES:
    xi = manning_parameter(a)
    f = condensed_fraction(a)
    print(f"{name:>28} {a:>7.2f} {xi:>6.2f} {f:>16.2f} {effective_charge_spacing(a):>11.2f} {1.0 - f:>16.2f}")

print("\nDNA with counterions of different valence (z xi > 1 -> condensation)")
for z, ion in ((1, "Na+ / K+"), (2, "Mg2+"), (3, "spermidine3+"), (4, "spermine4+")):
    f = condensed_fraction(0.17, valence=z)
    print(f"  z = {z} ({ion:>13}): fraction of phosphate charge neutralised by condensed ions = {f:.3f}")
print("\nWhat this means: however highly charged the backbone, the effective charge spacing cannot drop below")
print("l_B (~0.7 nm) for monovalent ions - adding charges beyond that only adds condensed counterions.")
print("With trivalent and tetravalent ions ~90 % of the DNA charge is neutralised and DNA condenses into")
print("compact toroids (as in viruses and sperm heads).")
