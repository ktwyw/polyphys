"""Elementary Polymer Physics - Week 12 - Example 4: self-diffusion of entangled chains - D ~ M^-2.

Along its tube the chain has the Rouse friction N zeta (curvilinear diffusion D_c = kT / N zeta). In tau_rep it
moves its own size R, so the 3D diffusion coefficient is D_rep ~ R^2 / tau_rep = kT N_e / (3 zeta N^2) ~ M^-2,
compared with D_R ~ M^-1 for unentangled chains. Tracer-diffusion experiments (forward recoil spectrometry,
FRES; pulsed-field NMR) find M^-2.3 for Z up to ~100, approaching M^-2 only for very long chains.
Data below are *illustrative* PS tracer diffusion coefficients at 140 degC.
Reading: R&C Section 9.4 (Eq. 9.20-9.22, Fig. 9.11); Lodge, Phys. Rev. Lett. 83, 3218 (1999).
"""

import math

from polyphys.dynamics import EntangledMelt, Rouse
from polyphys.polymers import POLYMERS
from polyphys.solvers import linear_fit

ps = POLYMERS["PS"]
T, zeta = 413.15, 1e-6
# (M [g/mol], D [m^2/s]) - unentangled below M_e, entangled above (illustrative)
data = [
    (3.0e3, 1.38e-15),
    (6.0e3, 7.0e-16),
    (1.0e4, 4.1e-16),
    (5.0e4, 1.58e-17),
    (1.0e5, 3.3e-18),
    (2.0e5, 7.0e-19),
    (4.0e5, 1.45e-19),
    (1.0e6, 1.9e-20),
]

print(
    f"{'M [g/mol]':>10} {'Z':>6} {'D meas [m2/s]':>14} {'Rouse kT/N zeta':>16} {'reptation':>11} {'D meas / model':>15}"
)
for M, d in data:
    N = ps.kuhn_segments(M)
    rouse = Rouse(N=N, b=ps.kuhn_length, zeta=zeta, temperature=T).D
    rep = EntangledMelt(ps, M, T, zeta).D
    model = rouse if M < ps.entanglement_mass else rep
    print(f"{M:>10.1e} {N / ps.entanglement_segments:>6.1f} {d:>14.2e} {rouse:>16.2e} {rep:>11.2e} {d / model:>15.2f}")

for label, sel in [
    ("unentangled (M < M_e)", lambda m: m < ps.entanglement_mass),
    ("entangled (M > 3 M_e)", lambda m: m > 3 * ps.entanglement_mass),
]:
    pts = [(m, d) for m, d in data if sel(m)]
    slope, _, r2 = linear_fit([math.log10(m) for m, _ in pts], [math.log10(d) for _, d in pts])
    print(f"Fit {label:<24}: D ~ M^{slope:.2f}  (R^2 = {r2:.4f})")

m = EntangledMelt(ps, 1e5, T, zeta)
r = ps.end_to_end_distance(1e5)
print(
    f"\nPS 100 kg/mol: in tau_rep = {m.tau_rep:.1f} s the chain moves sqrt(6 D tau_rep) = {(6 * m.D * m.tau_rep) ** 0.5 * 1e9:.1f} nm,"
)
print(
    f"comparable to its size R = {r:.1f} nm; to diffuse 1 micrometre takes {(1e-6) ** 2 / (6 * m.D) / 3600:.0f} hours."
)
print(
    "\nInterpretation: entanglement changes the exponent from -1 to ~ -2 (reptation); the measured -2.3 at moderate Z"
)
print("comes from contour-length fluctuations and constraint release, which speed up the shorter entangled chains.")
print("Diffusion this slow controls polymer-polymer welding, crack healing and interdiffusion in blends.")
