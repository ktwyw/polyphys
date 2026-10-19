"""Elementary Polymer Physics - Week 13 - Example 5: Tg versus molar mass (Flory-Fox).

Every chain end carries extra free volume theta, so the free volume per gram grows as 2 N_A theta / M_n.
Requiring the same free volume at Tg gives Tg = Tg,inf - K / M_n: short chains are plasticised by their
own ends. We fit illustrative DSC data for anionic polystyrene standards and ask how large M_n must be
for Tg to be within 1 % of its high-molar-mass value.
Reading: Hiemenz & Lodge Chapter 12; Fox & Flory, J. Appl. Phys. 21, 581 (1950).
"""

from polyphys.constants import N_A
from polyphys.glass_transition import fit_flory_fox, flory_fox_tg, free_volume_fraction_at_tg
from polyphys.polymers import POLYMERS

# Illustrative DSC midpoints (10 K/min) for narrow PS standards; consistent with Tg,inf = 373 K, K ~ 1.0e5 K g/mol.
MN = [1.2e3, 2.5e3, 4.0e3, 9.0e3, 2.0e4, 5.0e4, 1.1e5, 4.0e5]  # g/mol
TG = [289.0, 333.5, 348.2, 361.5, 368.4, 371.2, 372.3, 373.1]  # K

tg_inf, K = fit_flory_fox(MN, TG)
print("Illustrative Tg of polystyrene standards (DSC, 10 K/min)")
print(f"{'M_n [g/mol]':>12} {'1/M_n [mol/g]':>14} {'Tg data [K]':>12} {'Tg fit [K]':>11} {'resid [K]':>10}")
for m, t in zip(MN, TG):
    fit = flory_fox_tg(m, tg_inf, K)
    print(f"{m:>12.0f} {1.0 / m:>14.2e} {t:>12.1f} {fit:>11.1f} {t - fit:>+10.1f}")
print(f"\nFit: Tg,inf = {tg_inf:.1f} K ({tg_inf - 273.15:.1f} degC), K = {K:.2e} K g/mol (literature PS: ~1e5)")

ps = POLYMERS["PS"]
for tol in (0.01, 0.003):
    m_needed = K / (tol * tg_inf)
    print(
        f"Tg within {tol:.1%} ({tol * tg_inf:.1f} K) of Tg,inf for M_n > {m_needed:,.0f} g/mol "
        f"(= {m_needed / ps.entanglement_mass:.1f} M_e)"
    )

# Free volume per chain end: K = 2 rho N_A theta / alpha_f -> theta = K alpha_f / (2 rho N_A)
alpha_f = free_volume_fraction_at_tg() / 51.6
theta = K * alpha_f / (2.0 * ps.density * N_A) * 1e21  # cm^3 -> nm^3
print(f"\nImplied excess free volume per chain end: theta = K alpha_f / (2 rho N_A) = {theta:.3f} nm^3")
print(f"(compare the volume of one styrene repeat unit, {ps.monomer_volume:.3f} nm^3)")
print("What this means: chain ends matter only for oligomers. Above ~ 10 kg/mol Tg is essentially constant,")
print("but a low-M tail (or residual monomer) in a commercial resin can lower Tg noticeably.")
