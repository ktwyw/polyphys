"""Elementary Polymer Physics - Week 9 - Example 7: interfacial width and tension (Helfand-Tagami).

Between two strongly segregated homopolymers a chain loop entering the other phase gains only
chi kT per monomer, so the interface is narrow. Balancing the conformational entropy against the
contact energy (Helfand & Tagami 1971, infinite N) gives
    w = 2 b / sqrt(6 chi),        gamma = (b kT / v) sqrt(chi / 6)
with b the statistical segment length and v the segment volume. Finite chains broaden the interface,
w(N) = w_inf [1 + 2 ln 2 / (chi N)]^(1/2) (Broseta, Fredrickson, Helfand & Leibler 1990).
Reading: R&C Section 4.7 (problems); Jones & Richards "Polymers at Surfaces and Interfaces" Ch. 4.
"""

from polyphys.blends import finite_chain_interfacial_width, interfacial_tension, interfacial_width
from polyphys.polymers import CHI_PARAMETERS, get_polymer

ps_pmma = CHI_PARAMETERS[("PS", "PMMA")]
ps_pi = CHI_PARAMETERS[("PI", "PS")]
T = 450.0  # K, a typical melt-processing temperature
# (name, chi, segment length b [nm], segment volume v [nm^3]) per monomer / per reference segment
pairs = [
    ("PS / PMMA", ps_pmma.chi(T), 0.70, 0.17),
    ("PS / PI", ps_pi.chi(T), 0.63, 0.118),
    ("weakly incompatible pair", 0.005, 0.70, 0.17),
]
print(f"Strong-segregation interfaces at T = {T:.0f} K (N -> infinity):")
print(f"{'pair':<26} {'chi':>7} {'b [nm]':>7} {'v [nm^3]':>9} {'w [nm]':>7} {'gamma [mN/m]':>13}")
for name, chi, b, v in pairs:
    w = interfacial_width(chi, b)
    gamma = interfacial_tension(chi, b, v, T) * 1e3
    print(f"{name:<26} {chi:>7.4f} {b:>7.2f} {v:>9.3f} {w:>7.2f} {gamma:>13.2f}")
print("Measured for PS/PMMA: w ~ 5 nm (neutron reflectivity, Anastasiadis et al. 1990) and gamma ~ 1-2 mN/m:")
print("the infinite-N theory gets the order of magnitude, with w somewhat too small (capillary waves add width).")

chi, b = ps_pmma.chi(T), 0.70
print(f"\nFinite chain length broadens the PS/PMMA interface (chi = {chi:.4f}):")
print(f"{'N':>7} {'chi N':>7} {'w(N) [nm]':>10} {'w(N)/w_inf':>11}")
for n in (100, 300, 1000, 3000, 10000):
    w_n = finite_chain_interfacial_width(chi, b, n)
    print(f"{n:>7} {chi * n:>7.1f} {w_n:>10.2f} {w_n / interfacial_width(chi, b):>11.3f}")

ps = get_polymer("PS")
print(f"\nCompare with the PS tube diameter a = {ps.tube_diameter:.1f} nm and R_g of a 100 kg/mol PS chain,")
print(f"R_g = {ps.radius_of_gyration(1e5):.1f} nm. The interface is narrower than one entanglement mesh: few")
print("chains entangle across it, which is why immiscible blends are mechanically weak (poor adhesion)")
print("unless a compatibiliser stitches the two phases together (Example 8).")
