"""Example 18 - Critical temperature, chain length and the theta temperature (Shultz-Flory plot).

With chi(T) = A + B/T the Flory-Huggins critical point chi_c = (1 + N^-1/2)^2 / 2 becomes an upper
critical solution temperature T_c(N) that rises towards the theta temperature as N -> infinity.
Writing chi = 1/2 - psi (1 - theta/T) gives the Shultz-Flory relation
1/T_c = (1/theta) [1 + (1/psi)(1/sqrt N + 1/(2N))], so 1/T_c plotted against 1/sqrt N + 1/(2N)
extrapolates to 1/theta, and the slope gives the entropy-of-dilution parameter psi.

Reading: R&C Section 4.5; Shultz & Flory, J. Am. Chem. Soc. 74, 4760 (1952).
"""

from polyphys._solvers import linear_fit
from polyphys.blends import critical_temperature
from polyphys.polymers import CHI_PARAMETERS
from polyphys.solutions import critical_point

V1 = 108.7  # cm^3/mol, cyclohexane
v_bar = 0.952  # mL/g, PS
model = CHI_PARAMETERS[("PS", "cyclohexane")]
print(f"Database model: chi(T) = {model.A} + {model.B}/T  ->  theta = {model.theta_temperature:.1f} K")
print(f"  i.e. psi = 1/2 - A = {0.5 - model.A:.4f} and chi(25 degC) = {model.chi(298.15):.3f}\n")


def n_sites(M):
    """Lattice sites per chain: chain molar volume / solvent molar volume."""
    return M * v_bar / V1


# Illustrative critical temperatures of narrow PS fractions in cyclohexane, generated from the
# Shultz-Flory parameters theta = 307.2 K, psi = 1.056 with +-0.1 K scatter
THETA_SF, PSI_SF = 307.2, 1.056
masses = [4.36e4, 8.9e4, 2.5e5, 1.27e6, 2.7e6]  # g/mol
scatter = [0.1, -0.1, 0.05, -0.05, 0.08]  # K
tcs = []
for m, dt in zip(masses, scatter):
    x = 1.0 / n_sites(m) ** 0.5 + 1.0 / (2.0 * n_sites(m))
    tcs.append(1.0 / ((1.0 + x / PSI_SF) / THETA_SF) + dt)

print("Shultz-Flory analysis of (illustrative) cloud-point maxima")
print(
    f"{'M [g/mol]':>10} {'N':>7} {'phi_c':>7} {'x = N^-1/2 + 1/2N':>18} {'T_c [K]':>8} {'1000/T_c':>9} {'T_c (database chi)':>19}"
)
xs, ys = [], []
for m, tc in zip(masses, tcs):
    n = n_sites(m)
    x = 1.0 / n**0.5 + 1.0 / (2.0 * n)
    xs.append(x)
    ys.append(1.0 / tc)
    tc_db = critical_temperature(n, 1.0, model.A, model.B)
    print(f"{m:>10.3g} {n:>7.0f} {critical_point(n)[0]:>7.4f} {x:>18.4f} {tc:>8.2f} {1000 / tc:>9.4f} {tc_db:>19.1f}")

slope, intercept, r2 = linear_fit(xs, ys)
theta = 1.0 / intercept
psi = intercept / slope
print(f"\nLinear fit 1/T_c = {intercept:.6f} + {slope:.6f} x   (r^2 = {r2:.5f})")
print(f"  theta = 1/intercept = {theta:.1f} K ({theta - 273.15:.1f} degC);  psi = intercept/slope = {psi:.2f}")
A_fit, B_fit = 0.5 - psi, psi * theta
print(f"  equivalent chi(T) = {A_fit:.3f} + {B_fit:.0f}/T;  chi(25 degC) = {A_fit + B_fit / 298.15:.3f}")
print(f"  enthalpy parameter kappa = psi theta / T at theta = {psi:.2f}; heat of dilution is endothermic\n")

print("Critical temperature for longer chains (fitted chi):")
print(f"{'M [g/mol]':>10} {'T_c [degC]':>11} {'theta - T_c [K]':>16}")
for m in (1e4, 1e5, 1e6, 1e7, 1e8):
    tc = critical_temperature(n_sites(m), 1.0, A_fit, B_fit)
    note = "  (below the freezing point of cyclohexane, 6.5 degC)" if tc < 279.6 else ""
    print(f"{m:>10.0e} {tc - 273.15:>11.1f} {theta - tc:>16.2f}{note}")

print("\nWhat this means: the theta temperature is the critical temperature of an infinitely long chain;")
print("T_c approaches it only as N^-1/2, so even a 10^6 g/mol fraction separates ~3 K below theta.")
print("The database chi(T) has the right theta but a much smaller psi (0.30 vs ~1.06), so it predicts")
print("T_c 5-30 K too low - a reminder that a single concentration-independent chi cannot fit all data.")
