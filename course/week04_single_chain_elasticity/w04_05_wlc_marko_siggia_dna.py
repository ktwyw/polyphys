"""Elementary Polymer Physics - Week 4 - Example 5: stretching lambda-DNA - the worm-like chain and the Marko-Siggia formula.

Double-stranded DNA is stiff on the nanometre scale (persistence length l_p = 50 nm), so a freely
jointed chain with b = 2 l_p misses the bending energy stored at high force. Marko and Siggia (1995)
interpolated the worm-like chain: f l_p / k T = 1/(4 (1 - x/L)^2) - 1/4 + x/L. At low force it is a
Gaussian spring, x = 2 l_p L f / (3 k T); at high force x/L = 1 - sqrt(k T / (4 f l_p)), a 1/sqrt(f)
approach to full extension (slower than the FJC's 1/f).
Reading: R&C Section 2.6.3 (worm-like chain); Hiemenz & Lodge Section 7.6; Marko & Siggia, Macromolecules 28, 8759 (1995).
"""

from polyphys.ideal_chain import DNA_PERSISTENCE_LENGTH
from polyphys.single_chain import (
    fjc_extension,
    wlc_extension,
    wlc_force,
    wlc_high_force_extension,
    wlc_low_force_extension,
)

L = 16400.0  # contour length of lambda-DNA [nm] (48.5 kbp x 0.34 nm)
lp = DNA_PERSISTENCE_LENGTH  # 50 nm
T = 298.0  # K
f_lp = 4.11 / lp  # k T / l_p in pN (k T = 4.11 pN nm at 298 K)
print(f"lambda-DNA: L = {L / 1000:.1f} um, l_p = {lp:.0f} nm, k T / l_p = {f_lp:.3f} pN")
print(f"Low-force spring constant 3 k T / (2 l_p L) = {3 * 4.11 / (2 * lp * L):.2e} pN/nm\n")

print("Force needed to hold the molecule at a given fraction of its contour length")
print(f"{'x/L':>6} {'f [pN]':>9} {'f/(kT/l_p)':>11}")
for frac in (0.1, 0.5, 0.9, 0.95, 0.99):
    f = wlc_force(frac * L, L, lp, T)
    print(f"{frac:>6.2f} {f * 1e12:>9.3f} {f * 1e12 / f_lp:>11.1f}")

print("\nExtension versus force: Marko-Siggia and its two limits (and the FJC with b = 2 l_p)")
print(f"{'f [pN]':>7} {'x/L WLC':>8} {'low-force':>10} {'high-force':>11} {'FJC b=2l_p':>11}")
for f_pn in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0):
    f = f_pn * 1e-12
    x = wlc_extension(f, L, lp, T) / L
    lo = wlc_low_force_extension(f, L, lp, T) / L
    hi = wlc_high_force_extension(f, L, lp, T) / L
    fjc = fjc_extension(f, L / (2 * lp), 2 * lp, T) / L
    print(f"{f_pn:>7.2f} {x:>8.3f} {min(lo, 9.99):>10.3f} {max(hi, 0):>11.3f} {fjc:>11.3f}")

print("\nHalf extension needs only ~0.1 pN, 90 % needs ~2 pN, but 99 % needs ~200 pN: the WLC stiffens")
print("as 1/(1 - x/L)^2. Real DNA overstretches at ~65 pN, so the last few percent are never seen.")
print("The FJC with b = 2 l_p is right at low force but far too easy to extend above ~1 pN:")
print("bending stiffness, not segment alignment, controls the approach to full extension.")
