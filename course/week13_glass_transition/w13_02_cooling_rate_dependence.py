"""Elementary Polymer Physics - Week 13 - Example 2: Tg depends on the cooling rate.

The glass falls out of equilibrium when the structural relaxation time tau(T) exceeds the time the
experiment spends near T, roughly tau(Tg) ~ (a few K) / q for cooling rate q. Faster cooling therefore
freezes the liquid at a higher temperature. Near Tg the apparent activation energy is
E_a = ln(10) m R Tg (fragility m), so for polystyrene Tg moves by about 3 K per decade of q. We compare
the Arrhenius-tangent formula with the full WLF solution from slow dilatometry
(0.01 K/min) to flash DSC (1e6 K/min).
Reading: Hiemenz & Lodge Chapter 12; Angell, Science 267, 1924 (1995); Strobl Chapter 6.
"""

import math

from polyphys.constants import R_GAS
from polyphys.glass_transition import WLF_C1, WLF_C2, fragility, tg_cooling_rate, wlf_log_shift

TG_REF, Q_REF = 373.0, 10.0  # PS: Tg = 373 K measured at 10 K/min (standard DSC)
m = fragility(TG_REF)  # steepness index from the universal WLF constants
Ea = math.log(10.0) * m * R_GAS * TG_REF  # apparent activation energy at Tg [J/mol]
print(f"Polystyrene: Tg = {TG_REF:.0f} K at {Q_REF:.0f} K/min, fragility m = {m:.0f}")
print(f"Apparent activation energy at Tg: E_a = ln10 m R Tg = {Ea / 1e3:.0f} kJ/mol\n")


def tg_wlf(rate):
    """Solve log10 a_T(Tg) = log10(q_ref / q): the relaxation time scales with 1/q."""
    target = math.log10(Q_REF / rate)
    dt = -WLF_C2 * target / (WLF_C1 + target)  # invert log a_T = -C1 dT / (C2 + dT)
    assert abs(wlf_log_shift(TG_REF + dt, TG_REF) - target) < 1e-9
    return TG_REF + dt


print(f"{'q [K/min]':>10} {'technique':>18} {'Tg Arrhenius [K]':>17} {'Tg WLF [K]':>11} {'shift [K]':>10}")
for rate, label in (
    (0.01, "slow dilatometry"),
    (0.1, "dilatometry"),
    (1.0, "slow DSC"),
    (10.0, "standard DSC"),
    (100.0, "fast DSC"),
    (1e4, "flash DSC"),
    (1e6, "flash DSC (max)"),
):
    t_arr = tg_cooling_rate(TG_REF, rate, Q_REF, Ea)
    t_w = tg_wlf(rate)
    print(f"{rate:>10.2g} {label:>18} {t_arr:>17.1f} {t_w:>11.1f} {t_w - TG_REF:>+10.1f}")

per_decade = tg_wlf(100.0) - TG_REF
print(f"\nShift per decade of cooling rate near 10 K/min: {per_decade:.1f} K (literature: 2-4 K per decade).")
print("The Arrhenius tangent is accurate within ~2 decades; further away the curvature of WLF/VFT matters:")
print("slower cooling gives ever smaller gains because tau(T) diverges towards the Vogel temperature Tg - C2.")
print("What this means: always quote Tg with its rate (and heating vs cooling). Flash DSC lets us measure")
print("Tg of polymers that would otherwise crystallise or degrade, by outrunning the slow processes.")
