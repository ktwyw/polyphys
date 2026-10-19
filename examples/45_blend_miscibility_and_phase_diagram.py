"""Example 45 - Miscibility of polymer blends: chi(T), critical points and phase diagrams.

For two polymers the Flory-Huggins combinatorial entropy is tiny, so the critical value
chi_c = (1/2)(N_A^-1/2 + N_B^-1/2)^2 ~ 2/N is of order 10^-3 for real molar masses: a very small
unfavourable interaction makes long chains immiscible. With chi(T) = A + B/T the blend has an
upper critical solution temperature (UCST) if B > 0 and a lower one (LCST) if B < 0. PS/PMMA
(UCST type) is immiscible at practical molar masses; PS/PVME (LCST type) mixes at room temperature
and demixes on heating. Interaction parameters are per monomer of the respective polymer, so N is
the degree of polymerisation (approximate, from the polyphys database).

Reading: R&C Sections 4.1-4.4; Russell et al., Macromolecules 23, 890 (1990); Han et al. (1988) on PS/PVME.
"""

from polyphys.blends import (
    critical_chi,
    critical_composition,
    critical_temperature,
    decomposition_mechanism,
    is_miscible,
    temperature_phase_diagram,
)
from polyphys.constants import KELVIN_OFFSET as C
from polyphys.polymers import CHI_PARAMETERS

ps_pmma = CHI_PARAMETERS[("PS", "PMMA")]
ps_pvme = CHI_PARAMETERS[("PS", "PVME")]
print("chi(T) = A + B/T:")
for pair in (ps_pmma, ps_pvme):
    print(f"   {pair.pair[0]}/{pair.pair[1]:<5} A = {pair.A:+.4f}, B = {pair.B:+6.1f} K   ({pair.notes})")
print(f"{'T [degC]':>9} {'chi PS/PMMA':>12} {'chi PS/PVME':>12}")
for tc in (25, 100, 150, 200, 250):
    print(f"{tc:>9} {ps_pmma.chi(tc + C):>12.4f} {ps_pvme.chi(tc + C):>12.4f}")

print("\n1) Critical point of symmetric blends (N_A = N_B = N) versus chain length")
print(f"{'N':>7} {'chi_c':>9} {'PS/PMMA T_c':>12} {'PS/PVME T_c':>12}   (PS/PMMA mixes above T_c, PS/PVME below)")
for N in (20, 50, 100, 300, 1000, 3000, 10000):
    t1 = critical_temperature(N, N, ps_pmma.A, ps_pmma.B)
    t2 = critical_temperature(N, N, ps_pvme.A, ps_pvme.B)
    # UCST below ~0 degC: always miscible in practice; LCST above ~350 degC: PS degrades first
    s1 = "never" if t1 is None else ("always" if t1 < C else f"{t1 - C:.0f} C")
    s2 = "never" if t2 is None else ("> 350 C" if t2 > C + 350 else f"{t2 - C:.0f} C")
    print(f"{N:>7} {critical_chi(N, N):>9.5f} {s1:>12} {s2:>12}")
n_max = 2.0 / ps_pmma.chi(200 + C)
print(
    f"   PS/PMMA is miscible at 200 degC only if N < 2/chi(200 C) = {n_max:.0f} (M ~ {n_max * 100:.0f} g/mol): oligomers."
)

print("\n2) A real PS/PVME blend: M_PS = 100 kg/mol (N = 960), M_PVME = 60 kg/mol (N = 1030)")
NA, NB = 960.0, 1030.0
tc = critical_temperature(NA, NB, ps_pvme.A, ps_pvme.B)
phi_c = critical_composition(NA, NB)
print(f"   chi_c = {critical_chi(NA, NB):.5f}, phi_c(PS) = {phi_c:.3f}, LCST = {tc - C:.0f} degC")
print(
    f"   miscible at 25 degC: {is_miscible(NA, NB, ps_pvme.chi(25 + C))}, at 180 degC: {is_miscible(NA, NB, ps_pvme.chi(180 + C))}"
)
print(f"{'T [degC]':>9} {'chi':>8} {'binodal phi_PS':>16} {'spinodal phi_PS':>17}")
rows = temperature_phase_diagram(NA, NB, ps_pvme.A, ps_pvme.B, [tc + d for d in (0.5, 2, 5, 10, 20, 40, 70)])
for T, b_lo, b_hi, s_lo, s_hi in rows:
    print(f"{T - C:>9.1f} {ps_pvme.chi(T):>8.5f} {b_lo:>7.3f} - {b_hi:<6.3f} {s_lo:>8.3f} - {s_hi:<6.3f}")

print(f"\n3) What happens on heating to {tc - C + 10:.0f} degC (10 K above the LCST)?")
chi = ps_pvme.chi(tc + 10)
for phi in (0.05, 0.15, 0.3, 0.5, 0.7, 0.9):
    print(f"   phi_PS = {phi:.2f}: {decomposition_mechanism(phi, NA, NB, chi)}")

print("\nWhat this means:")
print("  - chi_c falls as 1/N: doubling both molar masses halves the interaction a blend can tolerate.")
print("  - PS/PMMA has chi ~ 0.035 at all accessible temperatures: only chains shorter than ~60 monomers mix.")
print("  - PS/PVME is held together by a weak specific attraction (chi < 0 at room temperature) and phase-")
print("    separates on heating; the gap between binodal and spinodal is the metastable (nucleation) window.")
