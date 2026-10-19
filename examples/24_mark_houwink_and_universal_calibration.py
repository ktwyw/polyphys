"""Example 24 - Mark-Houwink relation, viscosity-average molar mass and universal calibration.

For a given polymer-solvent pair [eta] = K M^a with a = 3 nu - 1 (0.5 in a theta solvent, ~0.7-0.8
in a good solvent). For a polydisperse sample [eta] = sum w_i K M_i^a = K M_v^a, which defines the
viscosity average M_n < M_v <= M_w. Size-exclusion chromatography separates by hydrodynamic volume,
proportional to [eta] M (Flory-Fox), so a column calibrated with polystyrene works for any polymer
whose K and a are known: [eta]_PS M_PS = [eta]_X M_X (Grubisic, Rempp & Benoit 1967).

Reading: Hiemenz & Lodge Sections 9.4 and 9.7; R&C Section 8.7.
"""

from polyphys.characterization import hydrodynamic_volume, mark_houwink_exponent_from_flory, universal_calibration
from polyphys.constants import FLORY_EXPONENT_GOOD, FLORY_EXPONENT_THETA
from polyphys.molar_mass import schulz_zimm
from polyphys.polymers import MARK_HOUWINK

print("Mark-Houwink exponent from the Flory exponent, a = 3 nu - 1:")
print(f"  theta solvent nu = 0.5   -> a = {mark_houwink_exponent_from_flory(FLORY_EXPONENT_THETA):.2f}")
print(f"  good solvent  nu = 0.588 -> a = {mark_houwink_exponent_from_flory(FLORY_EXPONENT_GOOD):.2f}")
print(f"  rigid rod     nu = 1     -> a = {mark_houwink_exponent_from_flory(1.0):.2f}\n")

print("Database parameters and [eta] at three molar masses:")
print(f"{'polymer/solvent':<20} {'T [K]':>7} {'K [mL/g]':>9} {'a':>6} {'1e4':>8} {'1e5':>8} {'1e6':>8}  [mL/g]")
for (poly, solv), mh in MARK_HOUWINK.items():
    vals = "".join(f"{mh.intrinsic_viscosity(m):>8.1f}" for m in (1e4, 1e5, 1e6))
    print(f"{poly + '/' + solv:<20} {mh.temperature:>7.1f} {mh.K:>9.4f} {mh.a:>6.3f} {vals}")

# 1. Viscosity average of a polydisperse sample
mh = MARK_HOUWINK[("PS", "THF")]
print(f"\nPolydisperse PS in THF (K = {mh.K}, a = {mh.a}): [eta] measured -> M_v")
print(f"{'dispersity':>10} {'M_n':>9} {'M_w':>9} {'[eta] [mL/g]':>13} {'M_v from [eta]':>15} {'M_v/M_w':>8}")
for k in (50.0, 4.0, 1.0, 0.5):  # Schulz-Zimm D = 1 + 1/k
    dist = schulz_zimm(1.0e5, k)
    eta = sum(w * mh.intrinsic_viscosity(m) for m, w in zip(dist.molar_masses, dist.weight_fractions))
    mv = mh.molar_mass(eta)
    print(f"{dist.dispersity:>10.2f} {dist.Mn:>9,.0f} {dist.Mw:>9,.0f} {eta:>13.2f} {mv:>15,.0f} {mv / dist.Mw:>8.3f}")
print("M_v lies ~7 % below M_w for a most-probable (D = 2) distribution: much closer to M_w than to M_n, as a ~ 0.7.\n")

# 2. Universal calibration: PMMA run on a PS-calibrated SEC column in THF
ps, pmma = MARK_HOUWINK[("PS", "THF")], MARK_HOUWINK[("PMMA", "THF")]
print("Universal calibration: PMMA in THF on a column calibrated with PS standards")
print(
    f"{'M_PS-equiv':>11} {'M_PMMA (true)':>14} {'ratio':>6} {'[eta]M PS [mL/mol]':>19} {'[eta]M PMMA':>12} {'V_h [nm^3]':>11}"
)
for m_ps in (1e4, 3e4, 1e5, 3e5, 1e6):
    m_x = universal_calibration(m_ps, ps.K, ps.a, pmma.K, pmma.a)
    h_ps = ps.intrinsic_viscosity(m_ps) * m_ps
    h_x = pmma.intrinsic_viscosity(m_x) * m_x
    print(
        f"{m_ps:>11.0e} {m_x:>14,.0f} {m_x / m_ps:>6.3f} {h_ps:>19.3e} {h_x:>12.3e} {hydrodynamic_volume(pmma.intrinsic_viscosity(m_x), m_x):>11.0f}"
    )

# 3. PDMS vs PS in toluene: a bigger correction
ps_t, pdms_t = MARK_HOUWINK[("PS", "toluene")], MARK_HOUWINK[("PDMS", "toluene")]
print("\nPDMS in toluene against PS standards (very different K and a):")
print(f"{'M_PS-equiv':>11} {'M_PDMS (true)':>14} {'ratio':>6}")
for m_ps in (1e4, 1e5, 1e6):
    m_x = universal_calibration(m_ps, ps_t.K, ps_t.a, pdms_t.K, pdms_t.a)
    print(f"{m_ps:>11.0e} {m_x:>14,.0f} {m_x / m_ps:>6.2f}")

print("\nWhat this means: the column sees only the hydrodynamic volume. A PMMA chain is slightly more")
print("compact per gram than PS, so its PS-equivalent value underestimates its molar mass by 12-15 %;")
print("for PDMS the correction depends on M because the two exponents differ. Always quote")
print("'PS-equivalent' unless a universal calibration or a light-scattering detector was used.")
