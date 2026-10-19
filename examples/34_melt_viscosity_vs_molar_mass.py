"""Example 34 - Zero-shear viscosity of polystyrene melts versus molar mass at 180 degC.

Short chains in a melt follow Rouse dynamics, eta_0 ~ M. Above a critical molar mass
M_c ~ 2-3 M_e the chains are entangled and eta_0 ~ M^3.4 (reptation alone predicts M^3; contour-
length fluctuations and constraint release make the observed exponent steeper). We anchor the
curve on the classic Berry-Fox correlation for PS at 217 degC, shift it to 180 degC with the WLF
equation, extract the Kuhn-monomer friction from the Rouse branch and compare with reptation.
Saves melt_viscosity.png.

Reading: R&C Sections 8.6 and 9.4 (Fig. 9.10); Berry & Fox, Adv. Polym. Sci. 5, 261 (1968).
# requires: matplotlib
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from polyphys.dynamics import (
    EntangledMelt,
    monomer_friction_from_melt_viscosity,
    plateau_modulus,
    viscosity_molar_mass_scaling,
)
from polyphys.glass_transition import wlf_log_shift
from polyphys.polymers import get_polymer

ps = get_polymer("PS")
T = 453.15  # 180 degC
Me = ps.entanglement_mass
Mc = 2.4 * Me  # critical molar mass of PS, ~32 kg/mol


def berry_fox_217(M: float) -> float:
    """Empirical eta_0 of PS at 217 degC: log10 eta [poise] = 3.4 log10 M - 13.40 (entangled branch)."""
    return 0.1 * 10 ** (3.4 * math.log10(M) - 13.40)


# shift 217 degC -> 180 degC using WLF constants referenced to Tg
log_shift = wlf_log_shift(T, ps.Tg) - wlf_log_shift(490.15, ps.Tg)
eta_c = berry_fox_217(Mc) * 10**log_shift  # viscosity at M_c, 180 degC
print(f"Polystyrene at {T - 273.15:.0f} degC:  M_e = {Me / 1e3:.1f} kg/mol,  M_c = 2.4 M_e = {Mc / 1e3:.1f} kg/mol")
print(f"WLF shift 217 -> 180 degC: factor 10^{log_shift:.2f} = {10**log_shift:.0f}")
print(f"Anchor: eta_0(M_c) = {eta_c:.0f} Pa s\n")

# Rouse branch: friction coefficient of a Kuhn monomer from eta_0(M_c)
zeta = monomer_friction_from_melt_viscosity(eta_c, Mc, ps, T)
G_N = plateau_modulus(ps.density, Me, T)
print(f"Kuhn-monomer friction from the Rouse branch: zeta = {zeta:.2e} kg/s")
print(f"Plateau modulus (4/5) rho R T / M_e = {G_N / 1e6:.2f} MPa (measured for PS: ~0.20 MPa)\n")

print(
    f"{'M [kg/mol]':>10} {'Z = M/M_e':>9} {'eta_0 emp. [Pa s]':>18} {'reptation [Pa s]':>17} "
    f"{'tau [s]':>11} {'regime':>11}"
)
masses = [5e3, 1e4, 2e4, 3.2e4, 5e4, 1e5, 2e5, 4e5, 1e6]
for M in masses:
    eta = viscosity_molar_mass_scaling(M, Mc, eta_c)
    melt = EntangledMelt(ps, M, T, zeta)
    rep = f"{melt.viscosity:>17.3g}" if melt.is_entangled else f"{'-':>17}"
    tau = f"{melt.tau_rep:>11.3g}" if melt.is_entangled else f"{melt.tau_R:>11.3g}"
    regime = "entangled" if M > Mc else "Rouse"
    print(f"{M / 1e3:>10.0f} {M / Me:>9.1f} {eta:>18.3g} {rep} {tau} {regime:>11}")

print("\nWhat this means:")
print("  - Doubling M above M_c raises eta_0 by 2^3.4 = 10.6x; a 1000 kg/mol PS barely flows at 180 degC.")
print("  - Pure reptation overestimates eta_0 ~10x near M_c: contour-length fluctuations let short entangled")
print("    chains relax faster. Its M^3 law converges toward the data at large Z (the '3 versus 3.4' problem).")
print("  - tau is tau_R (Rouse) below M_c and tau_rep above. Short chains also have a lower Tg, so real")
print("    eta_0 falls below the M^1 line for M < ~10 kg/mol.")

grid = [10 ** (3.3 + k * 0.02) for k in range(160)]
fig, ax = plt.subplots(figsize=(6.0, 4.4))
ax.loglog([m / 1e3 for m in grid], [viscosity_molar_mass_scaling(m, Mc, eta_c) for m in grid], lw=2, label="empirical")
rep_grid = [m for m in grid if m > 2 * Me]
ax.loglog(
    [m / 1e3 for m in rep_grid],
    [EntangledMelt(ps, m, T, zeta).viscosity for m in rep_grid],
    "--",
    label="Doi-Edwards reptation",
)
ax.axvline(Mc / 1e3, color="grey", ls=":", lw=1)
ax.text(Mc / 1e3 * 1.1, eta_c / 30, r"$M_c$", color="grey")
ax.text(3, 110, r"$\eta_0 \sim M$")
ax.text(300, 3e5, r"$\eta_0 \sim M^{3.4}$")
ax.set(xlabel="M [kg/mol]", ylabel=r"$\eta_0$ [Pa s]", title=f"Polystyrene melt, {T - 273.15:.0f} °C")
ax.grid(alpha=0.3, which="both")
ax.legend()
fig.tight_layout()
fig.savefig("melt_viscosity.png", dpi=150)
print("\nSaved melt_viscosity.png")
