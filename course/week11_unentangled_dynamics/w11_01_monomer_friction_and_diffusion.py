"""Elementary Polymer Physics - Week 11 - Example 1: friction and Brownian motion of a single monomer.

A monomer (Kuhn segment, size b) dragged through a liquid feels a friction force f = zeta v;
for a sphere of diameter b in a solvent of viscosity eta_s, Stokes gives zeta = 3 pi eta_s b.
Thermal kicks make it diffuse with the Einstein relation D = kT / zeta, and the natural time
unit of polymer dynamics is the time a monomer needs to diffuse its own size, tau ~ b^2 / D.
Reading: R&C Sections 8.1-8.2 (Stokes law, Einstein relation, monomer relaxation time).
"""

from polyphys.constants import kT
from polyphys.dynamics import monomer_friction_from_viscosity, monomer_time, stokes_einstein_diffusion
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
b = ps.kuhn_length  # Kuhn length of polystyrene [nm]
T = 298.15  # K
print(
    f"Polystyrene Kuhn monomer: b = {b} nm, M_K = {ps.kuhn_mass:.0f} g/mol, kT = {kT(T) * 1e21:.2f} zJ at {T:.0f} K\n"
)

# (medium, viscosity [Pa s]) - the last row is an illustrative melt value (zeta from the Rouse
# viscosity of PS oligomers, see w11_06), where the "solvent" is the other chains.
media = [
    ("water", 0.89e-3),
    ("toluene", 0.55e-3),
    ("glycerol", 1.4),
]
print(
    f"{'medium':<22} {'eta_s [mPa s]':>13} {'zeta [kg/s]':>12} {'D [m2/s]':>10} {'b^2/D [s]':>10} {'tau_0 Rouse [s]':>16}"
)
for name, eta_s in media:
    zeta = monomer_friction_from_viscosity(eta_s, b)  # 3 pi eta_s b  [kg/s]
    D = kT(T) / zeta  # Einstein relation [m^2/s]
    t_b = (b * 1e-9) ** 2 / D  # time to diffuse one Kuhn length [s]
    print(f"{name:<22} {eta_s * 1e3:>13.3g} {zeta:>12.2e} {D:>10.2e} {t_b:>10.2e} {monomer_time(b, zeta, T):>16.2e}")
zeta_melt, T_melt = 1e-6, 413.15  # illustrative Kuhn-monomer friction in a PS melt at 140 degC [kg/s]
D_melt = kT(T_melt) / zeta_melt
print(
    f"{'PS melt 140 degC (ill.)':<22} {'-':>13} {zeta_melt:>12.2e} {D_melt:>10.2e} "
    f"{(b * 1e-9) ** 2 / D_melt:>10.2e} {monomer_time(b, zeta_melt, T_melt):>16.2e}"
)

print("\nStokes-Einstein for a 'monomer' sphere of radius b/2 (same as 3 pi eta_s b with d = b):")
print(f"  D = kT / (6 pi eta_s R) = {stokes_einstein_diffusion(b / 2, 0.55e-3, T):.2e} m2/s in toluene")
print("\nInterpretation: in a low-viscosity solvent a monomer explores its own size in a few nanoseconds;")
print("in a melt near Tg + 40 K the local friction is 10^5-10^6 times larger and the same step takes ~ms.")
print("All chain relaxation times of this week are built from this elementary time (tau_0) times powers of N.")
print("Note: the Rouse convention tau_0 = zeta b^2 / (3 pi^2 kT) is ~30 times shorter than b^2/D.")
