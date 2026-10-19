"""Elementary Polymer Physics - Week 6 - Example 11: SEC universal calibration - true molar masses of PMMA.

SEC separates by hydrodynamic volume V_h ~ [eta] M, not by molar mass. A calibration made with PS
standards therefore gives "PS-equivalent" molar masses for any other polymer. Benoit's universal
calibration (1967) states that all flexible polymers eluting at the same volume have the same [eta] M:
    K_PS M_PS^(1 + a_PS) = K_X M_X^(1 + a_X)   ->   M_X = (K_PS M_PS^(1 + a_PS) / K_X)^(1 / (1 + a_X)).
With Mark-Houwink constants of both polymers in the eluent, each slice of the chromatogram can be
converted. Calibration and trace are *illustrative* (THF, 25 degC; same column set as Week 1, Example 12).
Reading: Hiemenz & Lodge Section 9.7; Grubisic, Rempp & Benoit, J. Polym. Sci. B 5, 753 (1967).
"""

import math

from polyphys.characterization import gpc_calibration, gpc_molar_mass, universal_calibration
from polyphys.molar_mass import from_gpc_trace
from polyphys.polymers import MARK_HOUWINK

mh_ps, mh_pmma = MARK_HOUWINK[("PS", "THF")], MARK_HOUWINK[("PMMA", "THF")]
standards = [(2.0e6, 13.10), (6.0e5, 14.31), (2.0e5, 15.40), (6.0e4, 16.62), (2.0e4, 17.70), (5.0e3, 19.05)]
A, B = gpc_calibration([v for _, v in standards], [m for m, _ in standards])
print(f"PS calibration: log10 M = {A:.3f} - {B:.3f} V_e  (narrow PS standards, illustrative)")
print(f"Mark-Houwink in THF: PS K = {mh_ps.K}, a = {mh_ps.a};  PMMA K = {mh_pmma.K}, a = {mh_pmma.a}\n")

print("Universal calibration curve: same [eta] M at the same elution volume")
print(f"{'V_e [mL]':>9} {'M_PS':>10} {'[eta]M PS [mL/mol]':>19} {'M_PMMA':>10} {'[eta]M PMMA':>12} {'M_PMMA/M_PS':>12}")
for v in (13.5, 14.5, 15.5, 16.5, 17.5, 18.5):
    m_ps = gpc_molar_mass(v, A, B)
    m_pm = universal_calibration(m_ps, mh_ps.K, mh_ps.a, mh_pmma.K, mh_pmma.a)
    print(
        f"{v:>9.1f} {m_ps:>10.3g} {mh_ps.intrinsic_viscosity(m_ps) * m_ps:>19.3e} {m_pm:>10.3g}"
        f" {mh_pmma.intrinsic_viscosity(m_pm) * m_pm:>12.3e} {m_pm / m_ps:>12.2f}"
    )
print("PMMA is more compact per unit mass than PS in THF, so at the same elution volume it is ~12-15 %")
print("heavier.\n")

# RI trace of a PMMA sample (Gaussian in V_e, illustrative)
v_peak, width = 15.3, 0.5
volumes = [13.0 + 0.05 * i for i in range(121)]
heights = [math.exp(-0.5 * ((v - v_peak) / width) ** 2) for v in volumes]
m_ps = [gpc_molar_mass(v, A, B) for v in volumes]
m_true = [universal_calibration(m, mh_ps.K, mh_ps.a, mh_pmma.K, mh_pmma.a) for m in m_ps]
d_ps, d_true = from_gpc_trace(m_ps, heights), from_gpc_trace(m_true, heights)
print("PMMA sample (RI heights = weight fractions on equal V slices)")
print(f"{'':<26} {'M_n [kg/mol]':>13} {'M_w [kg/mol]':>13} {'D':>6}")
print(f"{'PS-equivalent (wrong)':<26} {d_ps.Mn / 1e3:>13.1f} {d_ps.Mw / 1e3:>13.1f} {d_ps.dispersity:>6.2f}")
print(f"{'universal calibration':<26} {d_true.Mn / 1e3:>13.1f} {d_true.Mw / 1e3:>13.1f} {d_true.dispersity:>6.2f}")
print("\nReporting PS-equivalent values would underestimate the PMMA molar mass by ~12 %. The dispersity is")
print("nearly unchanged because the conversion is close to a constant factor. Without Mark-Houwink constants,")
print("an online light-scattering or viscometer detector gives absolute M directly.")
