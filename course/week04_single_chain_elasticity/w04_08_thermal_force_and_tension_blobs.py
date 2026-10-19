"""Elementary Polymer Physics - Week 4 - Example 8: the thermal force scale and tension blobs.

A force f sets a length xi = k T / f: on scales smaller than xi the chain does not notice the force
and keeps its unperturbed statistics; on larger scales the "tension blobs" of size xi line up along
the force. Three regimes follow: f < k T / R (chain barely perturbed), k T / R < f < k T / b (string of
blobs), f > k T / b (blob smaller than a monomer - segments align, Langevin/WLC saturation).
Reading: R&C Section 3.2.1 (tension blobs); Hiemenz & Lodge Section 7.6.
"""

from polyphys.ideal_chain import DNA_PERSISTENCE_LENGTH
from polyphys.polymers import POLYMERS
from polyphys.real_chain import number_of_tension_blobs, tension_blob_size
from polyphys.single_chain import thermal_force_scale

T = 300.0  # K
print(f"Thermal force scale k T / b at {T:.0f} K (k T = {thermal_force_scale(1.0, T) * 1e12:.2f} pN nm)")
print(f"{'chain':<10} {'b [nm]':>7} {'kT/b [pN]':>10}")
for name, b in [
    ("PE", POLYMERS["PE"].kuhn_length),
    ("PS", POLYMERS["PS"].kuhn_length),
    ("dsDNA", 2 * DNA_PERSISTENCE_LENGTH),
]:
    print(f"{name:<10} {b:>7.1f} {thermal_force_scale(b, T) * 1e12:>10.3f}")
print("Flexible synthetic chains need ~3 pN before segments align; DNA only ~0.04 pN.\n")

# a swollen PS chain in a good solvent: N Kuhn monomers, size R ~ b N^nu
ps = POLYMERS["PS"]
N, b, nu = ps.kuhn_segments(1.0e6), ps.kuhn_length, 0.588
R = b * N**nu
f_low, f_high = thermal_force_scale(R, T), thermal_force_scale(b, T)
print(f"PS, M = 1000 kg/mol in a good solvent: N = {N:.0f}, R = b N^0.588 = {R:.0f} nm")
print(f"Crossover forces: k T / R = {f_low * 1e12:.4f} pN, k T / b = {f_high * 1e12:.2f} pN\n")
print(f"{'f [pN]':>8} {'xi = kT/f [nm]':>15} {'g per blob':>11} {'blobs N/g':>10}  regime")
for f_pn in (0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0):
    f = f_pn * 1e-12
    xi = tension_blob_size(f, T)
    n_blobs = number_of_tension_blobs(N, b, f, T, nu)
    if f < f_low:
        regime = "weakly perturbed coil (one blob holds the whole chain)"
    elif f < f_high:
        regime = "string of tension blobs (Pincus)"
    else:
        regime = "blob < Kuhn length: segments align, finite extensibility"
    g = N / n_blobs if n_blobs > 1 else N
    print(f"{f_pn:>8.3f} {xi:>15.1f} {min(g, N):>11.0f} {max(n_blobs, 1):>10.1f}  {regime}")

print("\nThe blob picture makes force-extension a counting problem: each blob stores ~k T of free")
print("energy and the extension is (number of blobs) x xi. It also explains why a stretched real chain")
print("is NOT a Gaussian spring: inside each blob the chain is still self-avoiding (Example 9).")
