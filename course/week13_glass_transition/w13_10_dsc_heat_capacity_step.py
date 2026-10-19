"""Elementary Polymer Physics - Week 13 - Example 10: reading Tg from a DSC heat-capacity step.

In differential scanning calorimetry the heat flow is m c_p q (mass m, heating rate q). At Tg the
liquid-like configurational degrees of freedom unfreeze and c_p jumps by Delta c_p (~0.3 J/(g K) for
PS) over a few kelvin. Standards (ISO 11357-2, ASTM E1356) report onset, midpoint (half step height)
and endset temperatures. We analyse an illustrative heating scan, convert to the signal an instrument
actually sees, and use Delta c_p to detect a rigid amorphous fraction in a semicrystalline polymer.
Reading: Hiemenz & Lodge Chapter 12; Wunderlich, Thermal Analysis of Polymeric Materials (2005), Ch. 2.
"""

import math

# Illustrative c_p(T) of PS heated at 10 K/min: glass and liquid baselines and a tanh-shaped step.
TG_TRUE, WIDTH = 375.0, 3.0  # K (heating Tg is a little above the cooling Tg), half-width of the step


def CP_G(T):
    """Glass baseline [J/(g K)]."""
    return 1.22 + 0.0040 * (T - 300.0)


def CP_L(T):
    """Liquid baseline [J/(g K)]."""
    return 1.82 + 0.0016 * (T - 375.0)


def cp(T):
    s = 0.5 * (1.0 + math.tanh((T - TG_TRUE) / WIDTH))
    return (1.0 - s) * CP_G(T) + s * CP_L(T)


temps = [340.0 + 0.5 * i for i in range(141)]  # 340 ... 410 K
cps = [cp(t) for t in temps]

# Inflection = steepest point; tangent there intersects the glass baseline (onset) and liquid baseline (endset).
slopes = [(cps[i + 1] - cps[i - 1]) / (temps[i + 1] - temps[i - 1]) for i in range(1, len(temps) - 1)]
i_inf = max(range(len(slopes)), key=lambda i: slopes[i]) + 1
t_inf, c_inf, s_inf = temps[i_inf], cps[i_inf], slopes[i_inf - 1]
onset = min(temps, key=lambda t: abs(c_inf + s_inf * (t - t_inf) - CP_G(t)))
endset = min(temps, key=lambda t: abs(c_inf + s_inf * (t - t_inf) - CP_L(t)))
# Midpoint: c_p halfway between the two baselines.
mid = min(temps, key=lambda t: abs(cp(t) - 0.5 * (CP_G(t) + CP_L(t))))
dcp = CP_L(mid) - CP_G(mid)

print("Illustrative DSC heating scan of polystyrene (10 K/min)")
print(f"{'T [K]':>7} {'c_p [J/(g K)]':>14}")
for t in range(350, 405, 5):
    print(f"{t:>7d} {cp(float(t)):>14.3f}")
print(f"\nOnset    Tg = {onset:.1f} K   (tangent at inflection meets glass baseline)")
print(f"Midpoint Tg = {mid:.1f} K   (half step height - the value usually quoted)")
print(f"Inflection  = {t_inf:.1f} K")
print(f"Endset      = {endset:.1f} K")
print(f"Delta c_p   = {dcp:.3f} J/(g K) = {dcp * 104.15:.1f} J/(mol K) per styrene unit")
print(f"  Wunderlich's rule ~11.3 J/(mol K) per mobile 'bead' -> {dcp * 104.15 / 11.3:.1f} beads per repeat unit")

m, q = 10e-3, 10.0 / 60.0  # sample mass [g], heating rate [K/s]
print(
    f"\nSignal for a {m * 1e3:.0f} mg sample at {q * 60:.0f} K/min: baseline heat flow m c_p q = "
    f"{m * CP_G(onset) * q * 1e3:.2f} mW, step = m Delta c_p q = {m * dcp * q * 1e3:.3f} mW"
)
print("  (doubling the rate doubles the step, but also shifts Tg up and broadens it - Example 2)")

print("\nSemicrystalline PET: the step measures only the MOBILE amorphous fraction")
DCP_AM = 0.40  # J/(g K) of fully amorphous PET (approximate)
for xc, dcp_meas in ((0.0, 0.40), (0.30, 0.20), (0.45, 0.12)):  # illustrative
    mobile = dcp_meas / DCP_AM
    print(
        f"  X_c = {xc:.2f}: Delta c_p = {dcp_meas:.2f} J/(g K) -> mobile amorphous {mobile:.2f}, "
        f"rigid amorphous {1.0 - xc - mobile:.2f}"
    )
print("\nWhat this means: Tg from DSC is a range, not a number - quote which one (midpoint) and at what rate.")
print("A step smaller than (1 - X_c) Delta c_p,amorphous reveals amorphous chains immobilised next to crystals.")
