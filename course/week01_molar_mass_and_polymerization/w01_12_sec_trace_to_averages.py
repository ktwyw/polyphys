"""Elementary Polymer Physics - Week 1 - Example 12: from a SEC (GPC) trace to M_n, M_w and M_z.

Size-exclusion chromatography separates chains by hydrodynamic size: large chains elute first.
A calibration with narrow standards gives log10 M = A - B V_e. The refractive-index detector
signal h(V) is proportional to the MASS of polymer eluting, so on equal elution-volume slices
(equal steps in log M) the heights are weight fractions: M_w = sum h_i M_i / sum h_i and
M_n = sum h_i / sum (h_i / M_i). Treating h_i as number fractions is a classic mistake.
Reading: Hiemenz & Lodge Section 9.7 (size-exclusion chromatography); R&C Chapter 1.
"""

import math

from polyphys._solvers import linear_fit
from polyphys.molar_mass import Distribution, from_gpc_trace

# 1. Calibration with narrow PS standards (illustrative elution volumes, mL)
standards = [(2.0e6, 13.10), (6.0e5, 14.31), (2.0e5, 15.40), (6.0e4, 16.62), (2.0e4, 17.70), (5.0e3, 19.05)]
slope, intercept, r2 = linear_fit([v for _, v in standards], [math.log10(m) for m, _ in standards])
print("Calibration log10 M = A - B V_e from narrow PS standards (illustrative)")
print(f"{'M [g/mol]':>10} {'V_e [mL]':>9} {'M from fit':>11}")
for m, v in standards:
    print(f"{m:>10.1e} {v:>9.2f} {10 ** (intercept + slope * v):>11.2e}")
print(f"A = {intercept:.3f}, B = {-slope:.3f} per mL, r^2 = {r2:.5f}\n")


def calibrated_mass(v):
    return 10 ** (intercept + slope * v)


# 2. An RI trace of a broad sample: a Gaussian peak in V_e (illustrative, baseline-subtracted)
v_peak, width = 15.6, 0.55  # mL
volumes = [13.0 + 0.05 * i for i in range(121)]  # 13.0 ... 19.0 mL in equal slices
heights = [math.exp(-0.5 * ((v - v_peak) / width) ** 2) for v in volumes]
masses = [calibrated_mass(v) for v in volumes]

d = from_gpc_trace(masses, heights)  # RI heights on equal V slices = weight fractions
print("Selected slices of the RI trace:")
print(f"{'V_e [mL]':>9} {'h (RI)':>7} {'M_i [g/mol]':>12}")
for i in range(0, len(volumes), 15):
    print(f"{volumes[i]:>9.2f} {heights[i]:>7.3f} {masses[i]:>12,.0f}")

print("\nAverages from the trace (h treated correctly as weight fractions):")
print(f"  M_n = {d.Mn:>10,.0f} g/mol")
print(f"  M_w = {d.Mw:>10,.0f} g/mol")
print(f"  M_z = {d.Mz:>10,.0f} g/mol")
print(f"  M_peak = {calibrated_mass(v_peak):>7,.0f} g/mol,  D = {d.dispersity:.2f}")

# A Gaussian in V is a log-normal in M: D = exp(sigma^2) with sigma = B ln(10) * width
sigma = -slope * math.log(10.0) * width
print(f"  check: Gaussian in V_e = log-normal in M, D = exp(sigma^2) = {math.exp(sigma**2):.2f}")

wrong = Distribution(masses, heights)  # the mistake: heights used as number fractions
print(f"\nMistake: treating h as NUMBER fractions gives 'M_n' = {wrong.Mn:,.0f} g/mol (that is really M_w)")
print(f"and 'M_w' = {wrong.Mw:,.0f} g/mol (really M_z) - every average shifts up one level.")
print("Remember: a conventional calibration with PS standards gives 'PS-equivalent' molar masses;")
print("for other polymers use universal calibration ([eta] M vs V_e) or a light-scattering detector.")
