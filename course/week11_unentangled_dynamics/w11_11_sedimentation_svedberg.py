"""Elementary Polymer Physics - Week 11 - Example 11: sedimentation in the ultracentrifuge - the Svedberg equation.

In a centrifugal field w^2 r a chain of mass M / N_A feels the buoyant force (M / N_A)(1 - v rho) w^2 r and
drifts at the speed where friction f balances it. The sedimentation coefficient is
    s = v_drift / (w^2 r) = M (1 - v rho) / (N_A f)        [1 svedberg (S) = 1e-13 s]
With the Einstein relation f = kT / D this gives the Svedberg equation M = s R T / (D (1 - v rho)): s and D
together measure M without calibration. For a Zimm coil f ~ eta_s R ~ M^nu, so s ~ M^(1 - nu).
Reading: R&C Section 8.2 (Eq. 8.11-8.14); Hiemenz & Lodge Section 9.5; Svedberg & Pedersen "The Ultracentrifuge" (1940).
"""

import math

from polyphys.constants import N_A, R_GAS, kT
from polyphys.dynamics import monomer_friction_from_viscosity, zimm_diffusion
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T, eta_s, rho_s = 307.65, 0.75e-3, 0.765  # cyclohexane at the theta temperature: Pa s, g/mL
v_bar = 0.930  # partial specific volume of PS in cyclohexane [mL/g]
buoy = 1.0 - v_bar * rho_s
print(f"PS in cyclohexane at 34.5 degC: v = {v_bar} mL/g, rho = {rho_s} g/mL, buoyancy factor 1 - v rho = {buoy:.3f}\n")

print(f"{'M [g/mol]':>10} {'R_0 [nm]':>9} {'f_Zimm [kg/s]':>14} {'s_Zimm [S]':>11} {'s_Rouse [S]':>12}")
zeta = monomer_friction_from_viscosity(eta_s, ps.kuhn_length)
rows = []
for M in [1e4, 1e5, 1e6, 1e7]:
    R = ps.end_to_end_distance(M)
    f_z = kT(T) / zimm_diffusion(R, eta_s, T)  # non-draining coil friction
    f_r = ps.kuhn_segments(M) * zeta  # free-draining (Rouse) friction N zeta
    s_z = M * 1e-3 * buoy / (N_A * f_z)  # [s]
    s_r = M * 1e-3 * buoy / (N_A * f_r)
    rows.append((M, s_z))
    print(f"{M:>10.0e} {R:>9.1f} {f_z:>14.3e} {s_z * 1e13:>11.2f} {s_r * 1e13:>12.3f}")
slope = math.log(rows[-1][1] / rows[0][1]) / math.log(rows[-1][0] / rows[0][0])
print(f"Zimm: s ~ M^{slope:.2f} (theta solvent, 1 - nu = 0.5); a free-draining chain would have s independent of M -")
print(
    "its mass and its friction both grow as N. Fractionation by sedimentation works only because coils are non-draining."
)

# Svedberg equation check on a globular protein (bovine serum albumin in water at 20 degC)
s_bsa, d_bsa, v_bsa, rho_w, T20 = 4.4e-13, 5.9e-11, 0.734, 0.9982, 293.15
M_bsa = s_bsa * R_GAS * T20 / (d_bsa * (1 - v_bsa * rho_w)) * 1e3  # kg/mol -> g/mol
print(f"\nSvedberg equation for BSA: s = {s_bsa * 1e13:.1f} S, D = {d_bsa:.1e} m2/s, v = {v_bsa} mL/g")
print(f"  M = s R T / (D (1 - v rho)) = {M_bsa:,.0f} g/mol  (sequence: 66,430 g/mol)")

# How long does a run take? Boundary position r(t) = r_0 exp(s w^2 t)
rpm, r0, r1 = 60_000, 6.0, 7.0  # rotor speed and boundary travel [cm]
w = 2 * math.pi * rpm / 60
print(f"\nRotor at {rpm} rpm: w = {w:.0f} rad/s, field w^2 r = {w**2 * 0.065 / 9.81:,.0f} g at 6.5 cm")
print(f"{'sample':>14} {'s [S]':>7} {'time for boundary 6 -> 7 cm':>28}")
for name, s in [("PS 1e5 g/mol", rows[1][1]), ("PS 1e6 g/mol", rows[2][1]), ("BSA", s_bsa)]:
    t = math.log(r1 / r0) / (s * w**2)
    print(f"{name:>14} {s * 1e13:>7.2f} {t / 60:>24.0f} min")
print("\nInterpretation: s grows only as M^(1/2) in a theta solvent, so high-M polymers sediment in tens of minutes")
print("while small chains need hours; combined with D from DLS, the Svedberg equation gives M absolutely.")
