"""Example 2 - Molar-mass averages of a mixture and of a GPC-like histogram.

A synthetic polymer is a mixture of chains of different lengths. Colligative methods
(osmometry) count chains and give M_n = sum n_i M_i; light scattering weighs them and gives
M_w = sum w_i M_i; sedimentation gives M_z. Their ratio, the dispersity D = M_w / M_n >= 1,
measures the breadth of the distribution. Here both averages are computed for a three-component
blend and for a histogram of the kind produced by size-exclusion chromatography.

Reading: R&C Section 1.6; Hiemenz & Lodge Chapter 1.
"""

from polyphys.molar_mass import Distribution, log_normal
from polyphys.polymers import MARK_HOUWINK

# 1. A blend of three narrow PS standards, by mass
masses = [20_000.0, 100_000.0, 500_000.0]  # g/mol
grams = [2.0, 5.0, 3.0]  # g of each standard
blend = Distribution(masses, weight_fractions=grams)
print("Blend of three narrow standards (mass 2 g : 5 g : 3 g)")
print(f"{'M [g/mol]':>10} {'w_i':>7} {'n_i':>7}")
for m, w, n in zip(blend.molar_masses, blend.weight_fractions, blend.number_fractions):
    print(f"{m:>10,.0f} {w:>7.3f} {n:>7.3f}")
print(f"  {blend.summary()}")
print("  -> Mn is dominated by the many short chains, Mw and Mz by the heavy ones.\n")

# 2. A GPC-style histogram: detector signal (proportional to mass) in logarithmic M slices (illustrative)
m_slices = [10 ** (3.5 + 0.25 * i) for i in range(13)]  # 3.2 kg/mol ... 3.2 Mg/mol
signal = [0.5, 2.0, 6.0, 14.0, 24.0, 30.0, 28.0, 20.0, 11.0, 5.0, 1.8, 0.5, 0.1]  # arbitrary units
gpc = Distribution(m_slices, weight_fractions=signal)
print("GPC histogram (illustrative concentration-detector trace)")
print(f"{'M [g/mol]':>12} {'signal':>7} {'w_i':>7} {'cum. w':>7}")
for m, s, w in zip(gpc.molar_masses, signal, gpc.weight_fractions):
    print(f"{m:>12,.0f} {s:>7.1f} {w:>7.3f} {gpc.cumulative_weight_fraction(m):>7.3f}")
print(f"  {gpc.summary()}")
a = MARK_HOUWINK[("PS", "THF")].a
print(f"  Mv (Mark-Houwink a = {a}) = {gpc.Mv(a):,.0f} g/mol: Mn < Mv < Mw, as always\n")

# 3. Compare with a log-normal distribution of the same Mw and dispersity
model = log_normal(gpc.Mw, gpc.dispersity)
print(f"Log-normal model with the same Mw and D: Mn = {model.Mn:,.0f}, Mz = {model.Mz:,.0f} g/mol")
print(f"  Mz/Mw of the data = {gpc.Mz / gpc.Mw:.3f}, of the log-normal = {model.Mz / model.Mw:.3f}")
print("  (for a log-normal distribution Mz/Mw = Mw/Mn exactly)")
