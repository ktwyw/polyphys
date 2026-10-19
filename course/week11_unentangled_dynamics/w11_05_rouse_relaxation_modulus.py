"""Elementary Polymer Physics - Week 11 - Example 5: Rouse stress relaxation modulus G(t) and viscosity ~ N.

After a step strain every Rouse mode stores kT per chain and relaxes with tau_p / 2 = tau_R / (2 p^2), so
    G(t) = nu kT sum_p exp(-2 p^2 t / tau_R)  ~  (nu kT N)(t / tau_0)^(-1/2)   for tau_0 < t < tau_R.
Integrating, eta = int G dt = (pi^2 / 12) nu kT tau_R. With nu = rho N_A / M ~ 1/N and tau_R ~ N^2 the
viscosity of an unentangled melt grows linearly with chain length: eta ~ N.
Reading: R&C Section 8.4.3 (Eq. 8.47-8.53, Fig. 8.8); Doi, "Introduction to Polymer Physics" Section 6.2.
"""

import math

from polyphys.constants import N_A, kT
from polyphys.dynamics import Rouse, rouse_modulus, rouse_viscosity
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T, zeta = 413.15, 1e-6  # PS melt at 140 degC; illustrative Kuhn friction [kg/s] (see w11_06)
rho = ps.density * 1e3  # kg/m^3

# --- 1. G(t) of a 12 kg/mol melt (below M_e = 13.3 kg/mol, so Rouse applies)
M = 12_000.0
N = ps.kuhn_segments(M)
chain = Rouse(N=N, b=ps.kuhn_length, zeta=zeta, temperature=T)
nu = rho * N_A / (M * 1e-3)  # chains per m^3
G_chain = nu * kT(T)  # kT per chain [Pa]
print(f"PS M = {M:.0f} g/mol at 140 degC: N = {N:.1f}, nu = {nu:.2e} chains/m3, nu kT = {G_chain / 1e3:.1f} kPa")
print(f"tau_0 = {chain.tau_0:.2e} s, tau_R = {chain.tau_R:.2e} s\n")
print(f"{'t [s]':>9} {'t/tau_R':>8} {'G(t) [Pa]':>10} {'G / nu kT':>10} {'sqrt(pi tau_R / 8t) - 1/2':>26}")
for t in [chain.tau_0, 1e-4, 3e-4, 1e-3, chain.tau_R, 2 * chain.tau_R, 5 * chain.tau_R]:
    g = chain.relaxation_modulus(t, nu)
    approx = math.sqrt(math.pi * chain.tau_R / (8 * t)) - 0.5  # sum over p replaced by an integral (Euler-Maclaurin)
    approx_txt = f"{approx:.3f}" if t < 0.5 * chain.tau_R else "- (not valid)"
    print(f"{t:>9.2e} {t / chain.tau_R:>8.3f} {g:>10.4g} {g / G_chain:>10.3f} {approx_txt:>26}")
print("The power-law form holds for t << tau_R; for t > tau_R only the first mode is left:")
print("G ~ nu kT exp(-2 t / tau_R) and the melt flows like a liquid.")

# --- 2. The -1/2 power law needs a wide window between tau_0 and tau_R: use a long (hypothetical) Rouse chain
print("\nLocal slope d ln G / d ln t for a Rouse chain with N = 1000 (reduced units: tau_R = 1, nu kT = 1):")
print(f"{'t / tau_R':>10} {'G / nu kT':>10} {'slope':>7}")
for t in [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]:
    g1 = rouse_modulus(t, 1.0, 1.0 / kT(T), T, N=1000)
    g2 = rouse_modulus(1.05 * t, 1.0, 1.0 / kT(T), T, N=1000)
    print(f"{t:>10.0e} {g1:>10.3g} {math.log(g2 / g1) / math.log(1.05):>7.3f}")
print("The slope is -1/2 over the whole Rouse window and steepens only near tau_R (terminal relaxation).")

# --- 3. Viscosity = area under G(t); eta ~ M
print("\nZero-shear viscosity: (pi^2/12) nu kT tau_R versus the numerical integral of G(t) (finite N modes):")
print(f"{'M [g/mol]':>10} {'N':>6} {'tau_R [s]':>10} {'eta formula [Pa s]':>19} {'eta integral':>13} {'eta / M':>9}")
for M in [2000, 4000, 8000, 12000]:
    c = Rouse(N=ps.kuhn_segments(M), b=ps.kuhn_length, zeta=zeta, temperature=T)
    nu_m = rho * N_A / (M * 1e-3)
    eta = rouse_viscosity(nu_m, T, c.tau_R)
    # trapezoid rule on a logarithmic time grid (G is smooth in ln t)
    ts = [c.tau_R * 10 ** (k / 40) for k in range(-400, 81)]
    gs = [c.relaxation_modulus(t, nu_m) for t in ts]
    area = sum(0.5 * (gs[i] + gs[i + 1]) * (ts[i + 1] - ts[i]) for i in range(len(ts) - 1))
    print(f"{M:>10} {c.N:>6.1f} {c.tau_R:>10.2e} {eta:>19.4g} {area:>13.4g} {eta / M:>9.4f}")
print("\nInterpretation: eta / M is constant - the Rouse melt viscosity is linear in M (nu ~ 1/M, tau_R ~ M^2).")
print("The integral falls below (pi^2/12) nu kT tau_R because a real chain has only N modes, not infinitely many -")
print("noticeable for the shortest chains (N < 5), a few % for N > 10;")
print("the modulus at t ~ tau_0 is ~ nu kT N ~ kT per Kuhn monomer volume (MPa), the glassy end of the Rouse regime.")
