"""Elementary Polymer Physics - Week 9 - Example 9: Leibler's RPA for diblocks, (chi N)_s = 10.495 and q*.

In the disordered melt of an A-B diblock (fraction f of A) the RPA structure factor is
    N / S(q) = F(x, f) - 2 chi N,      x = q^2 R_g^2      (Leibler 1980)
S(0) = 0 (the "correlation hole": a chain cannot change its overall composition), so S(q) peaks at a finite
q* R_g ~ 1.95 that is independent of chi. The peak diverges at (chi N)_s = min F / 2 = 10.495 for f = 1/2.
Fluctuations shift the order-disorder transition upwards (Fredrickson-Helfand 1987):
(chi N)_ODT = 10.495 + 41.0 Nbar^(-1/3),  Nbar = N (b^3 / v)^2.
Reading: R&C Section 4.7 (problems); Leibler, Macromolecules 13, 1602 (1980); Bates & Fredrickson, Annu. Rev. 1990.
"""

import math

from polyphys.blends import diblock_structure_factor, leibler_peak_position, leibler_spinodal
from polyphys.polymers import CHI_PARAMETERS

print("Mean-field spinodal and peak position versus composition:")
print(f"{'f':>5} {'(chi N)_s':>10} {'q* R_g':>8}")
for f in (0.5, 0.45, 0.4, 0.35, 0.3, 0.25, 0.2, 0.15, 0.1):
    print(f"{f:>5.2f} {leibler_spinodal(f):>10.3f} {math.sqrt(leibler_peak_position(f)):>8.3f}")
print("Asymmetric diblocks need a much larger chi N to order: the short minority block gains little by segregating.\n")

# --- S(q)/N for a symmetric diblock as chi N approaches the spinodal
N, b = 300, 0.65  # segments and segment length [nm] (PS-PI-like reference segment)
rg = b * math.sqrt(N / 6.0)
q_star = math.sqrt(leibler_peak_position(0.5)) / rg
print(
    f"Symmetric diblock N = {N}, R_g = {rg:.2f} nm: q* = {q_star:.3f} 1/nm, period 2 pi / q* = {2 * math.pi / q_star:.1f} nm"
)
chi_ns = (0.0, 5.0, 8.0, 10.0, 10.4)
print(f"{'q R_g':>7}" + "".join(f"{f'S/N chiN={c}':>15}" for c in chi_ns))
for qrg in (0.1, 0.5, 1.0, 1.5, 1.946, 2.5, 3.5, 5.0):
    q = qrg / rg
    row = "".join(f"{diblock_structure_factor(q, 0.5, N, c / N, b):>15.4f}" for c in chi_ns)
    print(f"{qrg:>7.3f}{row}")
print("S(q) -> 0 as q -> 0 for every chi N (correlation hole), and the peak stays at q* R_g = 1.946 while its")
print("height diverges as 1/(10.495 - chi N): SAXS/SANS see a broad peak even in the disordered melt.\n")

# --- PS-PI: estimate the order-disorder temperature
model = CHI_PARAMETERS[("PI", "PS")]
v = 0.118  # reference segment volume [nm^3] used by Khandpur et al.
n_bar = N * (b**3 / v) ** 2
chi_n_mf = leibler_spinodal(0.5)
chi_n_fh = chi_n_mf + 41.0 * n_bar ** (-1.0 / 3.0)
m_total = N * v * 0.9 * 602.2  # g/mol, melt density ~0.9 g/cm^3: 1 nm^3 holds 0.9 * 602 g/mol
print(f"Symmetric PS-PI with N = {N} reference segments, M ~ {m_total / 1e3:.0f} kg/mol ({model.notes}):")
print(f"  Nbar = {n_bar:.0f};  (chi N)_ODT mean field = {chi_n_mf:.2f},  with fluctuations = {chi_n_fh:.2f}")
for label, chi_n in (("mean field", chi_n_mf), ("Fredrickson-Helfand", chi_n_fh)):
    t_odt = model.B / (chi_n / N - model.A)
    print(f"  {label:<20}: chi_ODT = {chi_n / N:.4f}  ->  T_ODT = {t_odt:.0f} K ({t_odt - 273.15:.0f} degC)")
print("Fluctuations lower T_ODT by tens of kelvin for realistic Nbar ~ 10^3; the mean-field result is")
print("recovered only for very long chains (Nbar -> infinity).")
