"""Example 10 - The Gaussian end-to-end distribution of an ideal chain.

For N >> 1 Kuhn segments the end-to-end vector R is Gaussian,
P(R) = (3/(2 pi N b^2))^(3/2) exp(-3 R^2 / (2 N b^2)), independent of the local model. The
radial distribution 4 pi R^2 P(R) peaks at R* = b sqrt(2N/3), while the rms value is
b sqrt(N) and the mean |R| is b sqrt(8N/3pi): the most probable, mean and rms sizes differ.
Compressing or stretching the chain away from these costs entropy: this is the origin of
rubber elasticity.
Optional plot: saves end_to_end_distribution.png if matplotlib is installed.

Reading: R&C Section 2.5-2.6.
"""

import math

from polyphys.ideal_chain import (
    IdealChain,
    mean_end_to_end,
    most_probable_end_to_end,
    probability_end_to_end_below,
)
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
M = 1.0e5  # g/mol
chain = IdealChain(ps.kuhn_segments(M), ps.kuhn_length)
N, b = chain.N, chain.b
print(f"Polystyrene, M = {M:,.0f} g/mol: N = {N:.1f} Kuhn segments of b = {b} nm")
print(f"  rms end-to-end      R_0  = b sqrt(N)        = {chain.end_to_end:.2f} nm")
print(f"  most probable |R|   R*   = b sqrt(2N/3)     = {most_probable_end_to_end(N, b):.2f} nm")
print(f"  mean |R|            <|R|> = b sqrt(8N/3pi) = {mean_end_to_end(N, b):.2f} nm")
print(f"  contour length      R_max = N b             = {chain.contour_length:.0f} nm\n")

print("Radial distribution 4 pi R^2 P(R) and cumulative probability:")
print(f"{'R [nm]':>7} {'R/R_0':>6} {'P(R) [1/nm3]':>13} {'4piR^2P [1/nm]':>15} {'Prob(|R|<R)':>12}")
for k in range(0, 13):
    r = 5.0 * k
    print(
        f"{r:>7.1f} {r / chain.end_to_end:>6.2f} {chain.pdf(r):>13.3e} {chain.radial_pdf(r):>15.4f} "
        f"{probability_end_to_end_below(r, N, b):>12.4f}"
    )

p_stretched = 1.0 - probability_end_to_end_below(2 * chain.end_to_end, N, b)
p_half = probability_end_to_end_below(0.5 * chain.end_to_end, N, b)
print(f"\nProbability that |R| > 2 R_0:   {p_stretched:.4f}")
print(f"Probability that |R| < R_0 / 2: {p_half:.4f}")
print(
    f"Probability that |R| > R_max/2 (= {chain.contour_length / 2:.0f} nm): {1 - probability_end_to_end_below(chain.contour_length / 2, N, b):.1e}"
)
print("The Gaussian tail extends beyond R_max, where the real chain cannot go; the error is negligible")
print("because such extensions are exponentially rare for an unstretched chain.")

# Normalisation check by the trapezoid rule
dr = 0.1
total = sum(chain.radial_pdf(i * dr) for i in range(1, 2000)) * dr
print(f"\nNormalisation: integral of 4 pi R^2 P(R) dR = {total:.4f} (should be 1)")
print(
    f"Second moment: <R^2> = {sum((i * dr) ** 2 * chain.radial_pdf(i * dr) for i in range(1, 2000)) * dr:.1f} nm^2 vs N b^2 = {N * b**2:.1f} nm^2"
)

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("\n(matplotlib not installed - skipping plot)")
else:
    rs = [i * 0.25 for i in range(0, 320)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(rs, [chain.pdf(r) for r in rs])
    axes[0].set(xlabel="|R| [nm]", ylabel=r"P(R) [1/nm$^3$]", title="Gaussian pdf of the vector R")
    axes[1].plot(rs, [chain.radial_pdf(r) for r in rs])
    for x, lab in ((most_probable_end_to_end(N, b), "R*"), (mean_end_to_end(N, b), "<|R|>"), (chain.end_to_end, "R_0")):
        axes[1].axvline(x, ls=":", color="grey")
        axes[1].text(x, 0.005, lab, rotation=90, va="bottom", fontsize=8)
    axes[1].set(xlabel="|R| [nm]", ylabel=r"4$\pi$R$^2$P(R) [1/nm]", title="radial distribution of |R|")
    for ax in axes:
        ax.grid(alpha=0.4)
    fig.suptitle(f"PS, M = {M:,.0f} g/mol: N = {N:.0f}, b = {b} nm, R_0 = {math.sqrt(N) * b:.1f} nm")
    fig.tight_layout()
    fig.savefig("end_to_end_distribution.png", dpi=130)
    print("\nSaved end_to_end_distribution.png")
