"""Example 50 - Monte Carlo propagation of measurement errors into molar-mass estimates.

How good is a molar mass from dilute-solution viscometry? Flow times, concentrations and the
Mark-Houwink constants all carry uncertainty, and the double extrapolation to c -> 0 amplifies
some of it. Instead of differentiating formulas we simulate: perturb every input by its
uncertainty, redo the whole analysis, and look at the spread of results. The same is done for
membrane osmometry, where the 1/M_n intercept becomes tiny (and hard to measure) for long chains.
Only the standard-library `random` module is used. Data are illustrative.

Reading: Hiemenz & Lodge, "Polymer Chemistry", Chapters 7 and 9; JCGM 101:2008 (GUM Supplement 1, Monte Carlo).
"""

import math
import random
import statistics

from polyphys.characterization import intrinsic_viscosity_double_extrapolation, mark_houwink, mark_houwink_molar_mass
from polyphys.polymers import MARK_HOUWINK
from polyphys.solutions import fit_virial, virial_osmotic_pressure

rng = random.Random(50)
TRIALS = 4000

# ---------------------------------------------------------------------------- viscometry
mh = MARK_HOUWINK[("PS", "toluene")]
M_TRUE, K_H = 2.0e5, 0.35
eta_true = mark_houwink(M_TRUE, mh.K, mh.a)
concs = [0.002, 0.004, 0.006, 0.008]  # g/mL
t0 = 100.0  # s, solvent flow time in an Ubbelohde viscometer
times = [t0 * (1 + eta_true * c + K_H * (eta_true * c) ** 2) for c in concs]

U_T, U_C = 0.05, 0.005  # s (stopwatch/timer), relative error of each concentration (dilution)
U_K, U_A = 0.08, 0.01  # relative error of K, absolute error of a (literature scatter)

print(f"Viscometry of PS in toluene (25 degC): true M_v = {M_TRUE:.3g} g/mol, [eta] = {eta_true:.1f} mL/g")
print(f"   Mark-Houwink K = {mh.K} mL/g, a = {mh.a}; flow times {', '.join(f'{t:.2f}' for t in times)} s (t0 = {t0} s)")
print(f"   uncertainties (1 sigma): times {U_T} s, concentrations {U_C:.1%}, K {U_K:.0%}, a +-{U_A}\n")


def one_trial(timing=True, conc=True, K_err=True, a_err=True, pivot=None):
    """One simulated measurement and analysis; returns (M_v, [eta])."""
    t0_m = t0 + (rng.gauss(0, U_T) if timing else 0.0)
    eta_r = [(t + (rng.gauss(0, U_T) if timing else 0.0)) / t0_m for t in times]
    c_m = [c * (1 + (rng.gauss(0, U_C) if conc else 0.0)) for c in concs]
    eta = intrinsic_viscosity_double_extrapolation(c_m, eta_r)
    a = mh.a + (rng.gauss(0, U_A) if a_err else 0.0)
    if pivot is None:
        K = mh.K * (1 + (rng.gauss(0, U_K) if K_err else 0.0))
    else:  # K and a correlated: the calibration line pivots about [eta] at M = pivot
        K = mark_houwink(pivot, mh.K, mh.a) * (1 + (rng.gauss(0, 0.02) if K_err else 0.0)) / pivot**a
    return mark_houwink_molar_mass(eta, K, a), eta


def summarise(label, samples):
    ms = sorted(m for m, _ in samples)
    mean, sd = statistics.fmean(ms), statistics.stdev(ms)
    lo, hi = ms[int(0.025 * len(ms))], ms[int(0.975 * len(ms))]
    print(f"{label:<44} {mean:>10.4g} {sd / mean:>7.1%} {lo:>10.4g} {hi:>10.4g}")


print(f"{'error sources included':<44} {'mean M_v':>10} {'rel sd':>7} {'2.5 %':>10} {'97.5 %':>10}")
summarise("flow times only", [one_trial(True, False, False, False) for _ in range(TRIALS)])
summarise("concentrations only", [one_trial(False, True, False, False) for _ in range(TRIALS)])
summarise("K only", [one_trial(False, False, True, False) for _ in range(TRIALS)])
summarise("a only", [one_trial(False, False, False, True) for _ in range(TRIALS)])
summarise("all, K and a independent", [one_trial() for _ in range(TRIALS)])
summarise("all, K and a correlated (pivot 1e5 g/mol)", [one_trial(pivot=1.0e5) for _ in range(TRIALS)])

eta_sd = statistics.stdev(e for _, e in [one_trial(True, True, False, False) for _ in range(TRIALS)])
print(f"\n   [eta] itself is known to {eta_sd / eta_true:.2%}: the measurement is precise, the calibration is not.")
print(
    f"   Sensitivity: d ln M / d ln [eta] = 1/a = {1 / mh.a:.2f}, and an error da shifts ln M by ln(M) da / a = "
    f"{math.log(M_TRUE) * U_A / mh.a:.2f}."
)

# ---------------------------------------------------------------------------- osmometry
print("\nMembrane osmometry: M_n from the intercept of Pi/(R T c) vs c (PS in toluene, 25 degC)")
T, A2, U_PI = 298.15, 5.0e-4, 3.0  # K, mol m^3/kg^2, Pa (about 0.35 mm of toluene head)
cs = [2.0, 4.0, 6.0, 8.0, 10.0]  # kg/m^3
print(f"   A_2 = {A2} mol m^3/kg^2, concentrations {cs} kg/m^3, pressure error {U_PI} Pa (1 sigma)")
print(
    f"{'true M_n':>10} {'Pi at 2 kg/m3 [Pa]':>19} {'median M_n':>10} {'2.5 %':>10} {'97.5 %':>10} {'95 % half-width':>16}"
)
for Mn in (2.0e4, 5.0e4, 1.0e5, 2.0e5, 5.0e5, 1.0e6):
    pis = [virial_osmotic_pressure(c, Mn, T, A2) for c in cs]
    fits = []
    for _ in range(TRIALS):
        noisy = [p + rng.gauss(0, U_PI) for p in pis]
        try:
            fits.append(fit_virial(cs, noisy, T)[0])
        except ValueError:  # intercept <= 0: the data cannot distinguish M_n from infinity
            fits.append(math.inf)
    median = sorted(fits)[TRIALS // 2]
    lo, hi = sorted(fits)[int(0.025 * TRIALS)], sorted(fits)[int(0.975 * TRIALS)]
    hi_s = f"{hi:>10.3g}" if math.isfinite(hi) else f"{'infinite':>10}"
    width = f"{(hi - lo) / (2 * Mn):>16.0%}" if math.isfinite(hi) else f"{'-':>16}"
    print(f"{Mn:>10.3g} {pis[0]:>19.1f} {median:>10.3g} {lo:>10.3g} {hi_s} {width}")

print("\nWhat this means:")
print("  - In viscometry the Mark-Houwink constants, not the timer, limit the accuracy: ~20 % in M_v if K and a")
print("    are taken from different sources. From one calibration they are strongly correlated, and near the")
print("    calibrated range the error drops to a few per cent.")
print("  - Osmometry is excellent below ~5e4 g/mol but the intercept 1/M_n vanishes for long chains: above")
print("    ~2e5 g/mol the upper confidence limit runs away - use light scattering (Example 25) instead.")
