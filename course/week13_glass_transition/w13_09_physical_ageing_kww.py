"""Elementary Polymer Physics - Week 13 - Example 9: physical ageing and the KWW stretched exponential.

A glass quenched below Tg holds excess volume (and enthalpy) relative to the extrapolated equilibrium
liquid. Held at an ageing temperature T_a it slowly densifies - physical ageing - and becomes stiffer
and more brittle. The relaxation is non-exponential and is usually described by the
Kohlrausch-Williams-Watts function phi(t) = exp[-(t/tau)^beta] with 0 < beta < 1 (a broad distribution
of relaxation times). We compute the volume recovery of polystyrene aged 15 K below Tg (illustrative
tau and beta) and compare with a single exponential of the same mean time.
Reading: Hiemenz & Lodge Chapter 12; Struik, Physical Aging in Amorphous Polymers (1978);
Hodge, J. Non-Cryst. Solids 169, 211 (1994).
"""

import math

from polyphys.glass_transition import wlf_log_shift

TG, DT = 373.0, 15.0  # K; ageing at Tg - 15 K
D_ALPHA = 3.5e-4  # alpha_l - alpha_g of PS [1/K]
delta0 = D_ALPHA * DT  # initial excess volume fraction after an instantaneous quench
TAU, BETA = 3.0e6, 0.35  # s, illustrative KWW parameters at T_a (non-equilibrium glass)
tau_mean = TAU / BETA * math.gamma(1.0 / BETA)  # <tau> = integral of phi(t) dt

print(f"PS quenched from above Tg to T_a = Tg - {DT:.0f} K = {TG - DT:.0f} K")
print(f"Initial excess volume delta_0 = (alpha_l - alpha_g) dT = {delta0:.2e} ({delta0:.2%})")
print(
    f"KWW: tau = {TAU:.1e} s ({TAU / 86400:.1f} d), beta = {BETA}; mean time <tau> = (tau/beta) Gamma(1/beta) = "
    f"{tau_mean:.2e} s ({tau_mean / 86400:.0f} d)"
)
log_at = wlf_log_shift(TG - DT, TG)
print(
    f"(WLF extrapolation of the EQUILIBRIUM tau at T_a: 10^{log_at:.1f} x tau(Tg) ~ {100 * 10**log_at / 3.15e7:.0f} years"
)
print(" - an overestimate: the glass, with its extra free volume, relaxes much faster than the equilibrium liquid.)\n")

print(f"{'ageing time':>12} {'t [s]':>9} {'phi KWW':>8} {'phi exp':>8} {'delta(t) [%]':>13} {'density gain [%]':>17}")
for label, t in (
    ("1 min", 60.0),
    ("1 h", 3600.0),
    ("1 day", 86400.0),
    ("1 week", 6.05e5),
    ("1 month", 2.6e6),
    ("1 year", 3.15e7),
    ("10 years", 3.15e8),
):
    phi_k = math.exp(-((t / TAU) ** BETA))
    phi_e = math.exp(-t / tau_mean)
    delta = delta0 * phi_k
    print(f"{label:>12} {t:>9.1e} {phi_k:>8.3f} {phi_e:>8.3f} {100 * delta:>13.3f} {100 * (delta0 - delta):>17.3f}")

print("\nStruik's rule: creep curves measured after ageing time t_e shift to longer times as a_te ~ t_e^mu, mu ~ 1.")
for te_h in (1, 10, 100, 1000):
    print(f"  aged {te_h:>5d} h: creep (and stress relaxation) {te_h:>5d}x slower than after 1 h")

print("\nWhat this means: the KWW function relaxes much faster at first (many fast modes) but has a long tail -")
print("after 10 years ~0.5 % of the excess volume remains, while the single exponential has long finished.")
print("Density changes of only ~0.1-0.5 % are enough to slow creep by decades: ageing must be controlled")
print("(or reset by annealing above Tg) before long-term mechanical tests on glassy plastics.")
