"""Elementary Polymer Physics - Week 6 - Example 12: end-group analysis versus the other molar-mass methods.

Counting chain ends (titration of -COOH/-OH groups, or 1H NMR integrals of an initiator fragment) gives
M_n directly, with no calibration - but the signal per gram falls as 1/M_n, so the method fades out
above ~20-50 kg/mol. Colligative methods (osmometry) also count molecules (M_n); light scattering weighs
them (M_w); viscometry gives M_v between M_n and M_w; SEC gives the whole distribution but needs a
calibration. For a polydisperse sample the different averages genuinely differ, so a method must be
chosen for the average one needs. Titration and NMR numbers below are *illustrative*.
Reading: R&C Section 1.7; Hiemenz & Lodge Chapters 1, 7, 8 and 9 (Section 9.7 for SEC).
"""

from polyphys.characterization import end_group_molar_mass
from polyphys.molar_mass import schulz_zimm
from polyphys.polymers import MARK_HOUWINK

# 1. a titration: carboxyl-terminated polyester, two COOH per chain
mass, c_koh, v_koh = 1.000, 0.0100, 8.40e-3  # g, mol/L, L (8.40 mL to the end point)
mn = end_group_molar_mass(mass, c_koh * v_koh, ends_per_chain=2)
print(f"Titration: {mass:.3f} g polyester uses {v_koh * 1e3:.2f} mL of {c_koh} M KOH -> M_n = {mn:,.0f} g/mol")
print(f"(A +/-0.05 mL burette reading gives +/-{0.05 / (v_koh * 1e3):.1%} in M_n)\n")

print("Sensitivity of end-group methods (1 g sample, 2 ends per chain; NMR: CH3O- end of PEG vs backbone)")
print(f"{'M_n [g/mol]':>11} {'mmol ends/g':>12} {'0.01 M KOH [mL]':>16} {'NMR end/backbone':>17}")
for m in (1e3, 5e3, 2e4, 5e4, 2e5):
    ends = 2.0 / m  # mol of ends per gram
    x = m / 44.05  # EO repeat units
    print(f"{m:>11,.0f} {ends * 1e3:>12.3f} {ends / c_koh * 1e3:>16.2f} {3 / (4 * x):>17.2e}")
print("Once the titre falls to ~1 mL, or the NMR integral ratio below ~1e-3, the ends are lost in the noise")
print("(and in impurities): end-group analysis is a method for oligomers and polymers below ~20-50 kg/mol.\n")

# 2. which average does each method report? Schulz-Zimm sample, D = 1.5
d = schulz_zimm(Mn=5.0e4, k=2.0)
a = MARK_HOUWINK[("PS", "toluene")].a
rows = [
    ("end groups (titration, NMR)", "M_n", d.Mn, "< ~5e4"),
    ("membrane / vapour osmometry", "M_n", d.Mn, "1e3 - 1e6"),
    ("dilute-solution viscometry", f"M_v (a = {a})", d.Mv(a), "1e3 - 1e7 (needs K, a)"),
    ("static light scattering", "M_w", d.Mw, "1e4 - 1e8"),
    ("sedimentation equilibrium", "M_z (and M_w)", d.Mz, "1e3 - 1e7"),
    ("SEC with RI detector", "whole distribution", float("nan"), "1e3 - 1e7 (calibrated)"),
]
print(f"Schulz-Zimm sample, M_n = 50 kg/mol, D = {d.dispersity:.2f}: what each method reports")
print(f"{'method':<30} {'average':>16} {'value [kg/mol]':>15}  {'useful M range [g/mol]':<24}")
for name, avg, val, rng in rows:
    v = f"{val / 1e3:15.1f}" if val == val else f"{'all':>15}"
    print(f"{name:<30} {avg:>16} {v}  {rng:<24}")
print(
    f"\nM_n < M_v < M_w < M_z ({d.Mn / 1e3:.0f} < {d.Mv(a) / 1e3:.0f} < {d.Mw / 1e3:.0f} < {d.Mz / 1e3:.0f} kg/mol):"
    " two techniques that disagree"
)
print("are not necessarily in error. M_w / M_n from end groups + light scattering is itself a measure of")
print("dispersity, and properties follow different averages (brittleness ~ M_n, melt viscosity ~ M_w).")
