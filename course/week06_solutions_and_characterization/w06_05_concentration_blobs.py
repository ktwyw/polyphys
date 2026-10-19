"""Elementary Polymer Physics - Week 6 - Example 5: the concentration-blob picture of a semidilute solution.

Cut each chain into correlation blobs of size xi containing g monomers. Inside a blob the chain is a
swollen coil that does not see other chains, xi = b g^nu; neighbouring blobs fill space, so
phi = g b^3 / xi^3. Hence g = phi^(-1/(3 nu - 1)) and xi = b phi^(-nu/(3 nu - 1)). On scales larger than
xi excluded volume is screened and the chain is a random walk of N/g blobs:
    R = xi (N/g)^(1/2) ~ N^(1/2) phi^(-(2 nu - 1)/(2 (3 nu - 1))) = N^(1/2) phi^(-0.12).
Free energy ~k T per blob gives Pi ~ k T / xi^3. Scaling estimates with b^3 as the monomer volume.
Reading: R&C Chapter 5 (semidilute solutions); de Gennes, Scaling Concepts, Chapter III.
"""

import math

from polyphys.constants import K_B
from polyphys.polymers import POLYMERS
from polyphys.solutions import (
    correlation_length,
    monomers_per_blob,
    overlap_volume_fraction,
    semidilute_chain_size,
    semidilute_osmotic_pressure,
)

ps = POLYMERS["PS"]
M, T, nu = 1.0e6, 298.15, 0.588
N, b = ps.kuhn_segments(M), ps.kuhn_length
R = b * N**nu  # dilute good-solvent size (scaling, prefactor 1)
phi_star = overlap_volume_fraction(N, b, R)
print(
    f"PS {M / 1e3:.0f} kg/mol: N = {N:.0f} Kuhn monomers of b = {b} nm; R = b N^0.588 = {R:.0f} nm;"
    f" phi* = N b^3/R^3 = {phi_star:.4f}\n"
)

print(
    f"{'phi':>7} {'phi/phi*':>8} {'g':>7} {'xi [nm]':>8} {'blobs N/g':>10} {'R(phi) [nm]':>12}"
    f" {'xi sqrt(N/g)':>13} {'R/R_ideal':>10} {'kT/xi^3 [Pa]':>13} {'library Pi':>11}"
)
R_ideal = b * math.sqrt(N)
for phi in (phi_star, 0.01, 0.02, 0.05, 0.1, 0.2):
    g = monomers_per_blob(phi, phi_star, N, nu)
    xi = correlation_length(phi, phi_star, R, nu)
    r_phi = semidilute_chain_size(phi, phi_star, R, nu)
    pi_blob = K_B * T / (xi * 1e-9) ** 3
    pi_lib = semidilute_osmotic_pressure(phi, b, T, nu)
    print(
        f"{phi:>7.4f} {phi / phi_star:>8.1f} {g:>7.1f} {xi:>8.2f} {N / g:>10.1f} {r_phi:>12.1f}"
        f" {xi * math.sqrt(N / g):>13.1f} {r_phi / R_ideal:>10.2f} {pi_blob:>13.0f} {pi_lib:>11.0f}"
    )

print("\nThe two chain-size columns agree: a semidilute chain IS an ideal random walk of blobs. The chain")
print(
    f"shrinks slowly (phi^-0.12) from its swollen size towards the ideal size R_0 = b N^1/2 = {R_ideal:.0f} nm, which"
)
print("it reaches when the blob shrinks to the thermal blob (the concentrated regime, c**). The osmotic")
print("pressure is one k T per blob volume, identical to the library's des Cloizeaux expression.\n")

ps_star = overlap_volume_fraction(N, b, b * math.sqrt(N))
print(f"Theta solvent (nu = 1/2): phi* = N^-1/2 = {ps_star:.3f}; above it the blobs are ideal and xi = b / phi")
for phi in (0.05, 0.1, 0.2):
    xi = correlation_length(phi, ps_star, b * math.sqrt(N), 0.5)
    print(f"  phi = {phi:<5} xi = {xi:6.1f} nm  (b/phi = {b / phi:6.1f} nm)  Pi ~ phi^3")
