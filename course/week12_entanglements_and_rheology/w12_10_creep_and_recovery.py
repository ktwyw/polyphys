"""Elementary Polymer Physics - Week 12 - Example 10: creep and creep recovery.

Under a constant small stress sigma_0 a viscoelastic liquid deforms as gamma(t) = sigma_0 J(t). At long times
    J(t) -> J_e^0 + t / eta_0
the slope gives the viscosity and the intercept the steady-state (recoverable) compliance J_e^0. On removing the
stress at t_1 the Boltzmann principle gives the recoil gamma(t) = sigma_0 [J(t) - J(t - t_1)]: the elastic part
sigma_0 J_e^0 springs back, the viscous part sigma_0 t_1 / eta_0 stays. A Burgers model (Maxwell element in series
with a Kelvin-Voigt element) is the simplest J(t) of this form; a cross-linked rubber (standard linear solid)
creeps to a finite limit and recovers completely. Material parameters are *illustrative* (PS-like melt).
Reading: R&C Section 7.7.2 (Eq. 7.120-7.126); Ferry Ch. 1 and 3; Plazek, J. Polym. Sci. A-2 6, 621 (1968).
"""

from polyphys.viscoelasticity import KelvinVoigt, Maxwell, StandardLinearSolid

maxwell = Maxwell(G=1.0e6, tau=0.33)  # instantaneous modulus G_0 and eta_0 = G_0 tau = 3.3e5 Pa s
voigt = KelvinVoigt(G=6.0e4, eta=3.0e5)  # retarded elasticity, retardation time 5 s
rubber = StandardLinearSolid(G_e=5.0e4, G_1=1.0e6, tau=0.25)  # lightly cross-linked analogue


def J_burgers(t: float) -> float:
    """Burgers creep compliance J = 1/G_0 + t/eta_0 + (1/G_1)(1 - exp(-t/lambda)) [1/Pa]."""
    return maxwell.creep_compliance(t) + voigt.creep_compliance(t) if t >= 0 else 0.0


sigma0, t1 = 100.0, 60.0  # Pa (linear regime), loading time [s]
eta0, Je = maxwell.viscosity, 1 / maxwell.G + 1 / voigt.G
print(
    f"Burgers liquid: eta_0 = {eta0:.3g} Pa s, J_e^0 = 1/G_0 + 1/G_1 = {Je:.3e} 1/Pa, retardation time {voigt.retardation_time:.0f} s"
)
print(f"Creep at sigma_0 = {sigma0:.0f} Pa for {t1:.0f} s, then recovery at zero stress:\n")
print(f"{'t [s]':>6} {'gamma liquid':>13} {'gamma rubber (SLS)':>19}")
for t in [0.0, 1.0, 5.0, 10.0, 30.0, 59.9, 60.1, 65.0, 80.0, 120.0, 200.0]:
    g_liq = sigma0 * (J_burgers(t) - J_burgers(t - t1))
    g_rub = sigma0 * (rubber.creep_compliance(t) - (rubber.creep_compliance(t - t1) if t >= t1 else 0.0))
    print(f"{t:>6.1f} {g_liq:>13.5f} {g_rub:>19.5f}")

# Analyse the creep curve like an experimentalist: straight line through the last part of the loading curve
ta, tb = 40.0, 60.0
slope = (J_burgers(tb) - J_burgers(ta)) / (tb - ta)
intercept = J_burgers(tb) - slope * tb
print(
    f"\nFrom the creep curve (40-60 s): eta_0 = 1/slope = {1 / slope:.3g} Pa s, J_e^0 = intercept = {intercept:.3e} 1/Pa"
)
print(
    f"Recoverable strain sigma_0 J_e^0 = {sigma0 * Je:.5f}; permanent (viscous) strain sigma_0 t_1 / eta_0 = {sigma0 * t1 / eta0:.5f}"
)
print(f"Product eta_0 J_e^0 = {eta0 * Je:.2f} s - the terminal relaxation time of the liquid.")
print("\nInterpretation: creep separates the elastic memory of a melt (J_e^0, the 'die swell' parameter) from its")
print("flow (eta_0). The liquid keeps a permanent strain after recovery; the cross-linked rubber returns to zero.")
print("J_e^0 is very sensitive to the longest relaxation times, i.e. to small amounts of high-M material.")
