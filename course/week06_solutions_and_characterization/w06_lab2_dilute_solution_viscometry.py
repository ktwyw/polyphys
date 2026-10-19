"""Elementary Polymer Physics - Week 6 - Lab Assignment #2: dilute-solution viscometry with an Ubbelohde viscometer.

Flow times of pure solvent (t_0) and of five dilutions of a polystyrene sample in toluene at 25.0 degC
are measured in an Ubbelohde capillary viscometer. For dilute solutions the density equals that of the
solvent and kinetic-energy corrections are negligible, so eta_r = t / t_0. The analysis:
  1. eta_r, eta_sp = eta_r - 1, reduced viscosity eta_sp/c and inherent viscosity ln(eta_r)/c;
  2. Huggins plot   eta_sp/c   = [eta] + k_H [eta]^2 c  and
     Kraemer plot   ln(eta_r)/c = [eta] - k_K [eta]^2 c, both extrapolated to c = 0;
  3. check k_H + k_K ~ 1/2 and c [eta] < 1 (dilute), then M_v from Mark-Houwink [eta] = K M^a;
  4. coil size from Flory-Fox.
The flow times are *illustrative* (three runs per solution). Saves lab2_viscometry.png.
Reading: Hiemenz & Lodge Chapter 9; R&C Chapter 8; ASTM D2857 (dilute-solution viscosity).

# requires: matplotlib
"""

import math

import matplotlib

matplotlib.use("Agg")

from polyphys import viz
from polyphys.characterization import (
    end_to_end_from_intrinsic_viscosity,
    fit_huggins,
    fit_kraemer,
    intrinsic_viscosity_double_extrapolation,
    mark_houwink_molar_mass,
)
from polyphys.polymers import MARK_HOUWINK

T = 298.15
t0_runs = [98.42, 98.37, 98.45]  # s, pure toluene
DATA = {  # c [g/mL]: three flow times [s]  (illustrative)
    0.0010: [107.55, 107.52, 107.61],
    0.0020: [117.24, 117.31, 117.22],
    0.0030: [127.65, 127.58, 127.63],
    0.0040: [138.46, 138.52, 138.47],
    0.0050: [149.91, 149.96, 149.89],
}

t0 = sum(t0_runs) / len(t0_runs)
print(f"Lab Assignment #2 - polystyrene in toluene, Ubbelohde viscometer, {T - 273.15:.1f} degC")
print(f"Solvent flow time t_0 = {t0:.2f} s (runs: {', '.join(f'{t:.2f}' for t in t0_runs)})\n")
print(
    f"{'c [g/mL]':>9} {'t_mean [s]':>11} {'s.d. [s]':>9} {'eta_r':>7} {'eta_sp':>7} {'eta_sp/c [mL/g]':>16}"
    f" {'ln(eta_r)/c [mL/g]':>19}"
)
conc, eta_r = [], []
for c, runs in DATA.items():
    tm = sum(runs) / len(runs)
    sd = math.sqrt(sum((t - tm) ** 2 for t in runs) / (len(runs) - 1))
    er = tm / t0
    conc.append(c)
    eta_r.append(er)
    print(f"{c:>9.4f} {tm:>11.2f} {sd:>9.3f} {er:>7.4f} {er - 1:>7.4f} {(er - 1) / c:>16.2f} {math.log(er) / c:>19.2f}")

eta_h, k_h = fit_huggins(conc, eta_r)
eta_k, k_k = fit_kraemer(conc, eta_r)
eta_int = intrinsic_viscosity_double_extrapolation(conc, eta_r)
print(f"\nHuggins intercept  [eta] = {eta_h:.1f} mL/g,  k_H = {k_h:.3f}")
print(f"Kraemer intercept  [eta] = {eta_k:.1f} mL/g,  k_K = {k_k:.3f}")
print(f"Average            [eta] = {eta_int:.1f} mL/g;  k_H + k_K = {k_h + k_k:.3f} (theory 0.5)")
print(f"Highest c [eta] = {max(conc) * eta_int:.2f}  (< 1: all solutions dilute; eta_r between 1.1 and 1.5 is ideal)")

mh = MARK_HOUWINK[("PS", "toluene")]
mv = mark_houwink_molar_mass(eta_int, mh.K, mh.a)
r = end_to_end_from_intrinsic_viscosity(mv, eta_int)
print(f"\nMark-Houwink (PS/toluene, 25 degC): K = {mh.K} mL/g, a = {mh.a}")
print(f"Viscosity-average molar mass M_v = {mv:,.0f} g/mol  ({mv / 1e3:.0f} kg/mol)")
for label, e in (("Huggins only", eta_h), ("Kraemer only", eta_k)):
    print(f"  ({label}: M_v = {mark_houwink_molar_mass(e, mh.K, mh.a) / 1e3:.0f} kg/mol)")
print(
    f"Flory-Fox coil size in toluene: R = ([eta] M / Phi)^(1/3) = {r:.1f} nm;  c* ~ 1/[eta] = {1e3 / eta_int:.1f} g/L"
)
print(f"Sensitivity: a 1 % error in [eta] gives {1 / mh.a:.1f} % in M_v (exponent 1/a).")
print("\nk_H ~ 0.35 is typical of a good solvent (~0.5 near theta). The two intercepts should agree within ~1 %;")
print("their average is the reported value. M_v lies between M_n and M_w, closer to M_w.")

# figure: Huggins and Kraemer plots with the extrapolations to c = 0
cs = [0.0] + conc
with viz.style("paper"):
    fig, ax = viz.figure(width="onehalf", aspect=0.65)
    ax.plot(
        [c * 1e3 for c in conc],
        [(e - 1) / c for c, e in zip(conc, eta_r)],
        "o",
        color=viz.COLORS["blue"],
        label=r"Huggins: $\eta_{sp}/c$",
    )
    ax.plot([c * 1e3 for c in cs], [eta_h + k_h * eta_h**2 * c for c in cs], "-", color=viz.COLORS["blue"], lw=0.8)
    ax.plot(
        [c * 1e3 for c in conc],
        [math.log(e) / c for c, e in zip(conc, eta_r)],
        "s",
        color=viz.COLORS["vermillion"],
        label=r"Kraemer: ln $\eta_r$ / c",
    )
    ax.plot(
        [c * 1e3 for c in cs], [eta_k - k_k * eta_k**2 * c for c in cs], "-", color=viz.COLORS["vermillion"], lw=0.8
    )
    ax.plot(0, eta_int, "k*", ms=7, label=rf"[$\eta$] = {eta_int:.1f} mL/g")
    ax.set(
        xlabel="c [mg/mL]",
        ylabel="reduced / inherent viscosity [mL/g]",
        title=f"Lab 2: PS in toluene, M$_v$ = {mv / 1e3:.0f} kg/mol",
        xlim=(-0.1, 5.5),
    )
    ax.legend(loc="upper left")
    fig.savefig("lab2_viscometry.png", dpi=150)
print("Saved lab2_viscometry.png")
