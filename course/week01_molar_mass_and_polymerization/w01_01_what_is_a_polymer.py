"""Elementary Polymer Physics - Week 1 - Example 1: what makes a molecule a polymer?

A polymer is a chain of N repeat units (monomers) of molar mass M_mon, so M = N M_mon.
Properties stop depending on N once N is large (hundreds to tens of thousands), which is
why one molecule of polyethylene with N = 10 000 behaves nothing like the gas ethylene.
Here we tabulate common polymers from the polyphys database and estimate how long and
how thin a single chain is.
Reading: R&C Chapter 1 (Sections 1.1-1.2); Hiemenz & Lodge Chapter 1.
"""

from polyphys.polymers import POLYMERS

M = 1.0e5  # g/mol, a typical commercial molar mass (100 kg/mol)

print(f"Common polymers (chain data from Rubinstein & Colby, Table 2.1) at M = {M:.0e} g/mol\n")
print(
    f"{'polymer':<6} {'repeat unit':<24} {'M_mon':>7} {'N':>6} {'bonds':>7} {'R_max [nm]':>11} {'rho [g/cm3]':>11} {'Tg [degC]':>9}"
)
for key, p in POLYMERS.items():
    n_units = p.degree_of_polymerization(M)  # N = M / M_mon
    n_bonds = p.backbone_bonds(M)  # backbone bonds n = N * bonds per monomer
    tg = f"{p.Tg - 273.15:>9.0f}" if p.Tg else f"{'-':>9}"
    print(
        f"{key:<6} {p.repeat_unit:<24} {p.monomer_mass:>7.1f} {n_units:>6.0f} {n_bonds:>7.0f} {p.contour_length(M):>11.0f} {p.density:>11.3f} {tg}"
    )

pe = POLYMERS["PE"]
print("\nHow 'one-dimensional' is a chain? Take polyethylene at 100 kg/mol:")
print(f"  fully stretched length  R_max = {pe.contour_length(M):.0f} nm = {pe.contour_length(M) / 1000:.2f} um")
print(f"  thickness ~ one monomer     d ~ {pe.monomer_volume ** (1 / 3):.2f} nm   (from v_mon = M_mon / (rho N_A))")
print(f"  aspect ratio                   ~ {pe.contour_length(M) / pe.monomer_volume ** (1 / 3):.0f} : 1")
print("A polymer is a long, thin, flexible object; its physics is dominated by the number of ways")
print("such a chain can be arranged (conformational entropy), not by its chemistry alone.")

print("\nDegree of polymerisation needed before 'polymer' properties appear (rule of thumb N > ~100):")
for key in ("PE", "PS", "PDMS"):
    p = POLYMERS[key]
    print(
        f"  {key:<5} N = 100 corresponds to M = {100 * p.monomer_mass:>7.0f} g/mol;  the entanglement mass is M_e = {p.entanglement_mass:>6.0f} g/mol"
    )
print("Mechanical strength (strong films, fibres) needs chains long enough to entangle, M >> M_e.")
