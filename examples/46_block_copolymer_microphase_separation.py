"""Example 46 - Diblock copolymers: Leibler's spinodal, morphologies and the domain period.

Joining an A and a B chain end to end stops macroscopic phase separation: an A-B diblock melt
orders into nanometre domains when chi N exceeds ~10.5 (mean-field, f = 1/2). Leibler's random-phase
approximation gives the structure factor S(q)/N = 1/[F(x, f) - 2 chi N] with x = q^2 R_g^2; it
peaks at q* ~ 1.95/R_g, and its divergence defines the spinodal. Deep in the ordered state the
lamellar period grows as d ~ b N^(2/3) chi^(1/6) (strong segregation). We apply this to
polystyrene-polyisoprene with chi(T) = -0.0857 + 71.4/T (Khandpur et al.), b ~ 0.63 nm.

Reading: Leibler, Macromolecules 13, 1602 (1980); Bates & Fredrickson, Annu. Rev. Phys. Chem. 41,
525 (1990); Khandpur et al., Macromolecules 28, 8796 (1995).
"""

import math

from polyphys.blends import (
    Diblock,
    diblock_structure_factor,
    lamellar_period,
    leibler_peak_position,
    leibler_spinodal,
    morphology,
    weak_segregation_period,
)
from polyphys.constants import KELVIN_OFFSET as C
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solvers import linear_fit

ps_pi = CHI_PARAMETERS[("PI", "PS")]
B = 0.63  # nm, statistical segment length per reference segment

print("1) Mean-field spinodal and peak position versus composition")
print(f"{'f':>5} {'(chi N)_s':>10} {'q* R_g':>7}   strong-segregation morphology")
for f in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
    print(f"{f:>5.2f} {leibler_spinodal(f):>10.2f} {math.sqrt(leibler_peak_position(f)):>7.3f}   {morphology(f)}")
print("   Asymmetric diblocks need a larger chi N to order: the minority block must stretch to fill space.")

print("\n2) Symmetric PS-PI: order-disorder temperature versus N (mean field)")
print(f"{'N':>6} {'M ~ [kg/mol]':>12} {'T_ODT [degC]':>13}")
chi_s = leibler_spinodal(0.5)
for N in (80, 100, 150, 200, 300, 500, 1000):
    # chi(T) = A + B/T = chi_s / N  ->  T = B / (chi_s/N - A)
    t_odt = ps_pi.B / (chi_s / N - ps_pi.A)
    print(f"{N:>6} {N * 0.070:>12.1f} {t_odt - C:>13.0f}")
print("   (M from ~70 g/mol per 118 A^3 reference segment; fluctuations shift the real ODT to higher chi N.)")

print("\n3) Disordered melt: the RPA peak grows on cooling towards the spinodal (N = 150, f = 0.5)")
N = 150
rg = B * math.sqrt(N / 6.0)
q_star = math.sqrt(leibler_peak_position(0.5)) / rg
print(f"   R_g = {rg:.2f} nm, q* = {q_star:.3f} 1/nm, period near the ODT 2 pi/q* = {2 * math.pi / q_star:.1f} nm")
print(f"{'T [degC]':>9} {'chi N':>7} {'S(q*)/N':>9} {'S(q*/2)/N':>10} {'S(2q*)/N':>9}")
for tc in (300, 250, 220, 200, 192, 188, 180):
    chi = ps_pi.chi(tc + C)
    if chi * N >= chi_s:
        print(f"{tc:>9} {chi * N:>7.2f}   ordered (below the mean-field ODT): RPA no longer applies")
        continue
    s = [diblock_structure_factor(k * q_star, 0.5, N, chi, B) for k in (1.0, 0.5, 2.0)]
    print(f"{tc:>9} {chi * N:>7.2f} {s[0]:>9.3f} {s[1]:>10.3f} {s[2]:>9.3f}")
print("   Only the q* component diverges: the melt becomes unstable to a composition wave of period 2 pi/q*.")

print("\n4) Domain period of symmetric PS-PI at 120 degC versus N")
chi120 = ps_pi.chi(120 + C)
print(f"   chi(120 degC) = {chi120:.4f}")
print(f"{'N':>6} {'chi N':>7} {'regime':>19} {'d weak [nm]':>12} {'d strong [nm]':>14} {'d used [nm]':>12}")
ns, ds = [], []
for N in (200, 300, 500, 1000, 2000, 5000):
    bcp = Diblock(N=N, f=0.5, chi=chi120, b=B)
    d_w = weak_segregation_period(N, B)
    d_s = lamellar_period(N, chi120, B)
    print(f"{N:>6} {bcp.chi_n:>7.1f} {bcp.regime:>19} {d_w:>12.1f} {d_s:>14.1f} {bcp.period:>12.1f}")
    if bcp.regime == "strong segregation":
        ns.append(math.log(N))
        ds.append(math.log(bcp.period))
slope, _, _ = linear_fit(ns, ds)
print("   The two estimates do not join smoothly at chi N = 50; measured periods interpolate, d ~ N^0.6-0.8.")
print(f"   Fitted exponent in the strong-segregation regime: d ~ N^{slope:.3f}  (theory 2/3; weak segregation 1/2)")

print("\nWhat this means:")
print("  - A ~10 kg/mol symmetric PS-PI orders below ~190 degC (mean field) into lamellae ~10-15 nm apart.")
print("  - Domains are set by molecular size, which is why block copolymers are used for nanolithography.")
print("  - Chains are stretched in ordered domains: d grows faster than the coil size R_g ~ N^(1/2).")
