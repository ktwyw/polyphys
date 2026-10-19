"""Elementary Polymer Physics - Week 4 - Example 1: the entropic spring constant of a Gaussian chain.

The end-to-end vector of an ideal chain is Gaussian, P(R) ~ exp(-3 R^2 / (2 N b^2)), so the
entropy S = k ln P falls quadratically with R and the free energy F = -T S = 3 k T R^2 / (2 N b^2)
is that of a harmonic spring with k_spring = 3 k T / (N b^2). Nothing is strained: the spring
exists only because stretched conformations are rare. Forces come out in piconewtons.
Reading: R&C Section 2.6 (free energy of an ideal chain); Hiemenz & Lodge Section 7.6.
"""

from polyphys.constants import K_B
from polyphys.ideal_chain import DNA_PERSISTENCE_LENGTH, dna_contour_length, entropic_spring_constant, gaussian_force
from polyphys.polymers import POLYMERS

T = 300.0  # K
kT = K_B * T  # J
print(f"k_B T at {T:.0f} K = {kT * 1e21:.3f} zJ = {kT * 1e12 * 1e9:.2f} pN nm\n")

# (label, number of Kuhn monomers N, Kuhn length b [nm])
ps, pe = POLYMERS["PS"], POLYMERS["PE"]
lambda_bp = 48502  # base pairs of lambda-phage DNA
chains = [
    ("PS, M = 100 kg/mol", ps.kuhn_segments(1.0e5), ps.kuhn_length),
    ("PS, M = 1000 kg/mol", ps.kuhn_segments(1.0e6), ps.kuhn_length),
    ("PE, M = 100 kg/mol", pe.kuhn_segments(1.0e5), pe.kuhn_length),
    ("lambda-DNA (48.5 kbp)", dna_contour_length(lambda_bp) / (2 * DNA_PERSISTENCE_LENGTH), 2 * DNA_PERSISTENCE_LENGTH),
]
print(f"{'chain':<24} {'N':>7} {'b [nm]':>7} {'R_0 [nm]':>9} {'R_max [nm]':>11} {'k [pN/nm]':>10} {'f(R_0) [pN]':>12}")
for name, N, b in chains:
    r0 = b * N**0.5  # root-mean-square end-to-end distance
    k = entropic_spring_constant(N, b, T)  # N/m
    f_r0 = gaussian_force(r0, N, b, T)  # force needed to hold the chain at its own rms size
    # 1 N/m = 1e12 pN / 1e9 nm = 1e3 pN/nm
    print(f"{name:<24} {N:>7.1f} {b:>7.1f} {r0:>9.1f} {N * b:>11.0f} {k * 1e3:>10.2e} {f_r0 * 1e12:>12.3f}")

print("\nEntropy change on stretching PS (100 kg/mol) from R = 0 to R = R_0:")
N, b = chains[0][1], chains[0][2]
for frac in (1.0, 2.0, 3.0):
    r = frac * b * N**0.5
    ds = -1.5 * r**2 / (N * b**2)  # Delta S / k_B = -3 R^2 / (2 N b^2)
    print(f"  R = {frac:.0f} R_0: Delta S = {ds:>6.1f} k_B, F = {-ds:>5.1f} k_B T = {-ds * kT * 1e21:.1f} zJ")

print("\nThe spring constants are 1e-5 to 1e-2 pN/nm - about 1e6-1e9 times softer than a covalent bond")
print("(~100 N/m = 1e5 pN/nm). k ~ 1/N: long chains are softer, and k ~ T: hotter chains are stiffer.")
print("Holding a chain at R_0 costs only 1.5 k_B T; the entropic force there is a fraction of a piconewton.")
