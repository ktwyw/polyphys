"""Elementary Polymer Physics - Week 10 - Example 7: thermoelastic inversion - stress versus T at fixed length.

For an entropic network G = nu k T, so a rubber held at fixed stretch pulls HARDER when heated (Gough 1805,
Joule 1859) - the opposite of a metal wire. But the rubber also expands on heating (linear expansion
coefficient alpha ~ 2.2e-4 1/K for natural rubber), which lowers the actual stretch lambda = L / L_0(T).
At small strains the expansion wins and the stress falls with T; above the thermoelastic inversion
strain eps_inv ~ alpha T (about 6-7 %) the entropic rise dominates.
Reading: R&C Section 7.1.1 and Figure 7.3; Treloar Ch. 2; Mark & Erman Ch. 5.
"""

from polyphys._solvers import bisect
from polyphys.rubber import force_temperature_coefficient

G_ref, T_ref = 0.4e6, 298.15  # Pa, K: modulus at the reference temperature
alpha = 2.2e-4  # 1/K, linear thermal expansion (volumetric 6.6e-4 1/K)


def stress_at(stretch_ref: float, temperature: float) -> float:
    """Force per unstretched area at T_ref [Pa] for a sample held at fixed length L = stretch_ref L_0(T_ref).

    Free energy (nu_0 V_0 k T / 2)(lambda_x^2 + lambda_y^2 + lambda_z^2 - 3) relative to the state at T_ref;
    heating expands the volume by s^3 = 1 + 3 alpha (T - T_ref), so lambda_y = lambda_z = (s^3 / lambda_x)^(1/2) and
    f / A_0 = G_ref (T / T_ref) (lambda_x - s^3 / lambda_x^2).
    """
    s3 = 1.0 + 3.0 * alpha * (temperature - T_ref)
    return G_ref * temperature / T_ref * (stretch_ref - s3 / stretch_ref**2)


temps = [273.15, 298.15, 323.15, 348.15, 373.15]
print(f"Natural rubber held at fixed length L = lambda_ref L_0(298 K), G(298 K) = {G_ref / 1e6:.1f} MPa")
print(f"{'lambda_ref':>10}" + "".join(f"{f'{t - 273.15:.0f} degC':>11}" for t in temps) + f"{'d sigma/dT':>13}")
print(f"{'':>10}" + "".join(f"{'[kPa]':>11}" for _ in temps) + f"{'[Pa/K]':>13}")
for lam in (1.02, 1.05, 1.07, 1.10, 1.30, 2.00, 3.00):
    row = [stress_at(lam, t) for t in temps]
    slope = (stress_at(lam, T_ref + 1) - stress_at(lam, T_ref - 1)) / 2.0
    print(f"{lam:>10.2f}" + "".join(f"{s / 1e3:>11.2f}" for s in row) + f"{slope:>13.1f}")

lam_inv = bisect(lambda lam: stress_at(lam, T_ref + 1) - stress_at(lam, T_ref - 1), 1.001, 1.5)
print(
    f"\nThermoelastic inversion at lambda = {lam_inv:.3f} (strain {100 * (lam_inv - 1):.1f} %); estimate alpha T = "
    f"{100 * alpha * T_ref:.1f} %"
)
s2 = stress_at(2.0, T_ref)
print(
    f"Ignoring expansion, an ideal entropic rubber at lambda = 2 obeys d sigma/dT = sigma/T = "
    f"{force_temperature_coefficient(s2, T_ref):.0f} Pa/K ({100 / T_ref:.2f} % per K)."
)
print("\nWhat this means: a stretched rubber band contracts when warmed (try a hair dryer on a loaded band) -")
print("direct evidence that rubber elasticity is entropic. Below ~6 % strain the measurement is dominated by")
print("thermal expansion, so thermoelastic experiments are done at fixed length AND correct for it (Example 8).")
