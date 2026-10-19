"""Elementary Polymer Physics - Week 9 - Example 1: why polymers do not mix.

Mixing two small-molecule liquids gains an entropy of about k_B per molecule. Joining the
molecules into chains of N monomers divides that entropy by N per lattice site:
    -T S_mix / (kT per site) = (phi/N_A) ln phi + ((1-phi)/N_B) ln(1-phi)
so a vanishingly small unfavourable interaction chi > chi_c = 2/N (symmetric blend) is enough to
demix. Almost all polymer pairs have chi ~ 0.01-0.1, so almost all blends are immiscible.
Reading: R&C Section 4.1-4.3; Hiemenz & Lodge Section 7.3.
"""

from polyphys.blends import blend_free_energy, critical_chi

phi = 0.5  # 50/50 blend by volume
print("Entropy of mixing per lattice site at phi = 0.5 (units of k_B) and the critical chi:")
print(f"{'N':>7} {'-S_mix/k_B per site':>20} {'chi_c = 2/N':>12} {'kT chi_c at 400 K [J/mol]':>26}")
for n in [1, 10, 100, 1000, 10000]:
    s_mix = -blend_free_energy(phi, n, n, 0.0)  # chi = 0: pure entropy, f = -S/k_B per site
    chi_c = critical_chi(n, n)
    print(f"{n:>7} {s_mix:>20.4f} {chi_c:>12.4f} {chi_c * 8.314 * 400:>26.1f}")
print("\nFor N = 1 (small molecules) the entropy gain is ln 2 = 0.69 k_B per site; for N = 1000 it is a")
print("thousand times smaller. A positive chi of only 0.002 (about 7 J/mol at 400 K, far below the")
print("thermal energy of 3.3 kJ/mol) then wins: the blend demixes.")

print("\nFree energy of mixing per site, f/kT, for a symmetric blend N = 1000 at several chi:")
print(f"{'chi':>7} {'chi N':>7} {'f(0.5)/kT':>12} {'f(0.1)/kT':>12}  state")
for chi in [0.0, 0.001, 0.002, 0.004, 0.01]:
    f_half = blend_free_energy(0.5, 1000, 1000, chi)
    f_tenth = blend_free_energy(0.1, 1000, 1000, chi)
    state = "miscible" if chi <= critical_chi(1000, 1000) else "two phases"
    print(f"{chi:>7.3f} {chi * 1000:>7.1f} {f_half:>12.5f} {f_tenth:>12.5f}  {state}")
print("\nchi N is the control parameter: miscible for chi N < 2, phase separated for chi N > 2.")
print("Even when f(0.5) is still negative (chi = 0.004), the curve is no longer convex: the blend can lower")
print("its free energy further by splitting into two phases.")

print("\nTypical chi values (per monomer, around 400 K) and the chain length at which the pair demixes:")
pairs = [("PS / PMMA", 0.038), ("PS / PVME (LCST side)", 0.005), ("PS / PI", 0.09), ("PE / PP", 0.02)]
for name, chi in pairs:
    print(f"  {name:<24} chi ~ {chi:.3f}  ->  immiscible once N > 2/chi = {2 / chi:>6.0f} monomers")
print("Commercial polymers have N ~ 10^3-10^4: only deliberately chosen pairs (specific interactions, chi < 0) mix.")
