"""Example 27 - Size-exclusion chromatography: calibration with narrow standards and M_n, M_w, M_z.

SEC (GPC) separates chains by hydrodynamic size: large coils are excluded from the pores and elute
first. Over the working range of a column log10 M is close to linear in the elution volume V_e,
so a set of narrow standards gives log10 M = a - b V_e. A refractive-index detector measures the
mass concentration in each equal-volume slice, so the trace h_i is directly the weight fraction w_i
of chains of molar mass M_i(V_e), from which all the averages follow.

Reading: Hiemenz & Lodge Section 9.7; Striegel, Yau, Kirkland & Bly, "Modern Size-Exclusion
Liquid Chromatography", 2nd ed. (2009), Chapter 9.
"""

import math

from polyphys.characterization import gpc_calibration, gpc_molar_mass
from polyphys.molar_mass import from_gpc_trace

# 1. Calibration with narrow PS standards (illustrative peak elution volumes, THF, 1 mL/min)
standards = [  # (M_p [g/mol], V_e [mL])
    (2_930, 18.94),
    (9_860, 17.53),
    (19_600, 16.82),
    (52_000, 15.65),
    (113_000, 14.86),
    (216_000, 14.17),
    (498_000, 13.25),
    (1_090_000, 12.40),
    (2_950_000, 11.31),
]
masses = [m for m, _ in standards]
volumes = [v for _, v in standards]
a, b = gpc_calibration(volumes, masses)
print(f"Calibration: log10 M = {a:.3f} - {b:.4f} V_e   (one decade of M per {1 / b:.2f} mL)")
print(f"{'M_p [g/mol]':>12} {'V_e [mL]':>9} {'M_cal':>11} {'error [%]':>10}")
for m, v in standards:
    mc = gpc_molar_mass(v, a, b)
    print(f"{m:>12,} {v:>9.2f} {mc:>11,.0f} {100 * (mc / m - 1):>10.1f}")
print("A straight line fits within ~7 %; real column sets curve at the ends (total exclusion and")
print("total permeation), where a cubic calibration is used instead.\n")

# 2. A sample trace: RI signal every 0.1 mL (illustrative, Gaussian in V_e around 14.6 mL)
v_peak, width = 14.60, 0.60  # mL
v_slices = [12.0 + 0.1 * i for i in range(53)]  # 12.0 ... 17.2 mL
signal = [100.0 * math.exp(-0.5 * ((v - v_peak) / width) ** 2) for v in v_slices]
m_slices = [gpc_molar_mass(v, a, b) for v in v_slices]
dist = from_gpc_trace(m_slices, signal)

print("Sample trace (every 5th slice shown)")
print(f"{'V_e [mL]':>9} {'RI signal':>10} {'M [g/mol]':>12} {'mass eluted':>12}")
total, eluted = sum(signal), 0.0
for i, (v, h, m) in enumerate(zip(v_slices, signal, m_slices)):
    eluted += h / total
    if i % 5 == 0:
        print(f"{v:>9.1f} {h:>10.2f} {m:>12,.0f} {eluted:>12.3f}")

print(
    f"\nFrom the slices: M_n = {dist.Mn:,.0f}  M_w = {dist.Mw:,.0f}  M_z = {dist.Mz:,.0f} g/mol,  D = {dist.dispersity:.3f}"
)
s = width * b * math.log(10)  # standard deviation of ln M
mu = math.log(gpc_molar_mass(v_peak, a, b))
print(
    f"Log-normal check (sigma_lnM = b ln10 sigma_V = {s:.3f}): M_n = {math.exp(mu - s * s / 2):,.0f}, "
    f"M_w = {math.exp(mu + s * s / 2):,.0f}, M_z = {math.exp(mu + 1.5 * s * s):,.0f}, D = {math.exp(s * s):.3f}"
)
print(f"Peak molar mass M_p = {gpc_molar_mass(v_peak, a, b):,.0f} g/mol lies between M_n and M_w.")

print("\nWhat this means: a peak with sigma = 0.6 mL spans a factor ~10 in M (+-2 sigma), so the slope b sets")
print("the dispersity: a 10 % error in b changes D by ~0.09. Band broadening also widens every peak, so")
print("even a perfect standard looks polydisperse; and the M values are 'PS-equivalent' unless the")
print("sample is PS or a universal calibration (Example 24) or light-scattering detector is used.")
