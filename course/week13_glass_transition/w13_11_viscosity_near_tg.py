"""Elementary Polymer Physics - Week 13 - Example 11: viscosity near Tg and the 1e12 Pa s definition.

For small-molecule and oligomeric glass formers Tg is often *defined* as the temperature where the
viscosity reaches 1e12 Pa s: with a glassy shear modulus G_g ~ 1e9 Pa the Maxwell time eta/G_g is then
~ 1000 s, longer than a laboratory experiment. WLF scaling then fixes eta(T) above Tg. For an entangled
polymer the same WLF shift applies, but the chain contribution multiplies the segmental viscosity, so
eta(Tg) is many decades above 1e12 Pa s. We also show how badly an Arrhenius extrapolation from the
processing window fails near Tg, and whether old cathedral windows really flow.
Reading: R&C Chapters 8-9; Angell, Science 267, 1924 (1995); Zanotto, Am. J. Phys. 66, 392 (1998).
"""

import math

from polyphys.constants import R_GAS
from polyphys.glass_transition import wlf_log_shift, wlf_viscosity

TG, G_GLASS = 373.0, 1.0e9  # PS: Tg [K], glassy shear modulus [Pa]
print("Segmental (oligomer-like) viscosity of PS with eta(Tg) = 1e12 Pa s and universal WLF constants")
print(f"{'T - Tg [K]':>10} {'T [degC]':>9} {'eta [Pa s]':>11} {'tau = eta/G_g [s]':>18}   familiar comparison")
for dT, comp in (
    (0, "glass: 'solid' on lab time scales"),
    (5, ""),
    (10, "~ pitch (pitch-drop experiment)"),
    (20, ""),
    (40, ""),
    (60, "~ peanut butter"),
    (100, "~ honey"),
    (150, "~ olive oil"),
):
    eta = wlf_viscosity(TG + dT, TG)
    print(f"{dT:>10d} {TG + dT - 273.15:>9.0f} {eta:>11.2e} {eta / G_GLASS:>18.2e}   {comp}")

# Entangled melt: 200 kg/mol PS has eta_0 ~ 1e4 Pa s at 190 degC (illustrative, order of magnitude).
T_PROC, ETA_PROC = 463.15, 1.0e4
print(f"\nEntangled PS (M = 200 kg/mol): eta_0 = {ETA_PROC:.0e} Pa s at {T_PROC - 273.15:.0f} degC (illustrative)")
shift_to_tg = -wlf_log_shift(T_PROC, TG)  # log10 [eta(Tg) / eta(T_proc)]
eta_tg_melt = ETA_PROC * 10**shift_to_tg
print(f"  WLF shift down to Tg: x 10^{shift_to_tg:.1f} -> eta(Tg) ~ {eta_tg_melt:.0e} Pa s")
print(f"  i.e. the chains add a factor ~ {eta_tg_melt / 1e12:.0e} to the segmental 1e12 Pa s")

# Arrhenius fitted in the processing window (T_proc +- 10 K) and extrapolated down to Tg.
t1, t2 = T_PROC - 10.0, T_PROC + 10.0
ea = R_GAS * math.log(10.0) * (wlf_log_shift(t1, TG) - wlf_log_shift(t2, TG)) / (1.0 / t1 - 1.0 / t2)
log_arr = ea / (R_GAS * math.log(10.0)) * (1.0 / TG - 1.0 / T_PROC)
print(f"\nArrhenius fit around {T_PROC - 273.15:.0f} degC: E_a = {ea / 1e3:.0f} kJ/mol; extrapolated to Tg it predicts")
print(
    f"  a viscosity increase of 10^{log_arr:.1f}, WLF gives 10^{shift_to_tg:.1f}: Arrhenius misses "
    f"{shift_to_tg - log_arr:.0f} decades"
)

# Do medieval windows flow? Glass at room temperature, a 1 cm pane sagging under its own weight.
rho, g, h = 2500.0, 9.81, 0.01
sigma = rho * g * h  # Pa
for label, eta in (
    ("held at its Tg (~550 degC, eta = 1e12 Pa s)", 1e12),
    ("at 25 degC (eta ~ 1e20 Pa s, estimate)", 1e20),
):
    rate = sigma / (3.0 * eta)  # Trouton: extensional viscosity 3 eta
    t10 = 0.1 / rate
    print(f"\n1 cm soda-lime pane {label}:\n  strain rate {rate:.1e} 1/s, 10 % strain after {t10 / 3.15e7:.1e} years")
print("\nWhat this means: at 1e12 Pa s the Maxwell time is ~1000 s - solid in a quick test, yet it would sag")
print("visibly over decades. Ten kelvin above Tg it flows within seconds; far below Tg it effectively never does.")
print("Uneven old windows are a manufacturing artefact, not flow.")
