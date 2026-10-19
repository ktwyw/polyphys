"""Elementary Polymer Physics - Week 5 - Example 4: chi(T) = A + B/T - upper and lower critical solution temperatures.

Measured interaction parameters are fitted to chi(T) = A + B/T. The B/T part is enthalpic
(chi_H = -T dchi/dT = B/T) and the constant A is an entropic correction (chi_S). With B > 0 the
solvent improves on heating: phase separation below an upper critical solution temperature (UCST),
e.g. PS in cyclohexane. With B < 0 (and A > 1/2) the solvent gets worse on heating: a lower critical
solution temperature (LCST), typical of hydrogen-bonded aqueous systems such as PNIPAM or PEO in water.
The theta temperature, where chi = 1/2, is the critical temperature of an infinitely long chain.
Reading: R&C Sections 4.4-4.5; Hiemenz & Lodge Chapter 7.
"""

from polyphys.blends import critical_temperature
from polyphys.constants import KELVIN_OFFSET
from polyphys.polymers import CHI_PARAMETERS, ChiModel
from polyphys.solutions import critical_point, theta_temperature

ucst = CHI_PARAMETERS[("PS", "cyclohexane")]
lcst = ChiModel(("PNIPAM-like", "water"), 1.20, -213.5, "illustrative LCST model, theta = 305 K")
print(f"UCST: PS/cyclohexane          chi = {ucst.A:.4f} + {ucst.B:.1f}/T   (library value)")
print(f"LCST: {lcst.pair[0]}/water    chi = {lcst.A:.2f} {lcst.B:+.1f}/T    (illustrative)\n")

print(f"{'T [degC]':>8} | {'chi':>6} {'chi_H':>6} {'chi_S':>6} {'quality':>8} | {'chi':>6} {'chi_H':>7} {'quality':>8}")
for t_c in (10, 20, 25, 30, 34.5, 40, 50, 60):
    T = t_c + KELVIN_OFFSET
    c1, c2 = ucst.chi(T), lcst.chi(T)
    q1, q2 = (("theta" if abs(c - 0.5) < 0.002 else "good" if c < 0.5 else "poor") for c in (c1, c2))
    print(f"{t_c:>8.1f} | {c1:>6.3f} {ucst.B / T:>6.3f} {ucst.A:>6.3f} {q1:>8} | {c2:>6.3f} {lcst.B / T:>7.3f} {q2:>8}")
th1 = theta_temperature(ucst.A, ucst.B)
th2 = lcst.B / (0.5 - lcst.A)  # theta_temperature() only accepts A < 1/2 (UCST form)
print(
    f"\nTheta temperatures: PS/cyclohexane {th1:.1f} K ({th1 - KELVIN_OFFSET:.1f} degC),"
    f" LCST model {th2:.1f} K ({th2 - KELVIN_OFFSET:.1f} degC)"
)
print("In the LCST system chi_H < 0 (favourable contacts, e.g. hydrogen bonds) but chi_S > 1/2: water is")
print("ordered around the chain, and that entropy penalty wins at high temperature.\n")

# critical temperatures for finite chains: chi(T_c) = chi_c(N)
v_bar, v1 = 0.93, 108.7  # PS partial specific volume [cm3/g], cyclohexane molar volume [cm3/mol]
print("Critical temperature versus chain length (N = lattice sites per chain = M v_bar / V_1 for PS)")
print(f"{'M [kg/mol]':>10} {'N':>7} {'chi_c':>7} {'T_c UCST [degC]':>16} {'T_c LCST [degC]':>16}")
for m in (1e4, 3e4, 1e5, 3e5, 1e6, 1e7):
    N = m * v_bar / v1
    chi_c = critical_point(N)[1]
    t1 = critical_temperature(N, 1.0, ucst.A, ucst.B)
    t2 = critical_temperature(N, 1.0, lcst.A, lcst.B)
    s1 = f"{t1 - KELVIN_OFFSET:16.1f}" if t1 else f"{'none':>16}"
    s2 = f"{t2 - KELVIN_OFFSET:16.1f}" if t2 else f"{'none':>16}"
    print(f"{m / 1e3:>10.0f} {N:>7.0f} {chi_c:>7.4f} {s1} {s2}")
print("\nThe UCST rises towards theta and the LCST falls towards theta as M grows: theta is the limit for")
print("infinite M. With this constant-chi model the PS/cyclohexane T_c lies ~30 K below theta for")
print("100 kg/mol, whereas measured cloud points are only ~10 K below (Example 10): real chi also depends on phi.")
