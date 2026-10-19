"""Elementary Polymer Physics - Week 4 - Example 7: single-molecule AFM - unfolding a modular protein.

Pulling a chain of identical protein domains (e.g. titin I27) with an AFM tip gives a sawtooth: the
unfolded part behaves as a worm-like chain (l_p ~ 0.4 nm), its force rises until one folded domain
pops open at ~200 pN, which adds ~28 nm of contour length and lets the force drop. We model each
stage with Marko-Siggia and compute the peak positions and the force drop at each unfolding event.
Reading: R&C Section 2.6.3; Rief et al., Science 276, 1109 (1997).
"""

from polyphys.single_chain import wlc_extension, wlc_force

T = 298.0  # K
lp = 0.4  # persistence length of an unfolded polypeptide [nm]
n_domains = 8
L_folded = 4.4  # contour-length contribution of a folded I27 domain (its size) [nm]
dL = 28.4  # contour length released per unfolding event [nm] (89 residues x 0.36 nm - 4.4 nm)
f_unfold = 200e-12  # typical unfolding force at this pulling speed [N]
L0 = n_domains * L_folded + 20.0  # 20 nm of linkers; contour length before any unfolding [nm]

print(
    f"{n_domains}-domain polyprotein, l_p = {lp} nm, L_0 = {L0:.1f} nm, Delta L = {dL} nm per event, f_unfold = {f_unfold * 1e12:.0f} pN\n"
)
print(f"{'event':>5} {'L [nm]':>7} {'x at peak [nm]':>15} {'peak spacing':>13} {'f after drop [pN]':>18}")
prev_peak = None
for k in range(n_domains + 1):
    L = L0 + k * dL  # contour length with k domains unfolded
    x_peak = wlc_extension(f_unfold, L, lp, T)  # extension where the force reaches f_unfold
    if k < n_domains:
        # right after the event the extension is unchanged but the contour length is L + dL
        f_after = wlc_force(x_peak, L + dL, lp, T) * 1e12
    else:
        f_after = float("nan")  # last domain: the chain detaches instead
    spacing = f"{x_peak - prev_peak:>13.1f}" if prev_peak is not None else f"{'-':>13}"
    print(f"{k:>5} {L:>7.1f} {x_peak:>15.1f} {spacing} {f_after:>18.1f}")
    prev_peak = x_peak

frac = wlc_extension(f_unfold, L0, lp, T) / L0
print(
    f"\nAt 200 pN the unfolded polypeptide is at {frac:.1%} of its contour length (f l_p / k T = {f_unfold * lp * 1e-9 / (1.38e-23 * T):.0f})."
)
print("Every peak is therefore ~ Delta L x (fraction) ~ 26 nm apart: the spacing measures the length of the")
print("hidden polypeptide, i.e. the number of residues per domain, with sub-nanometre precision.")
print("The force drop after each event is large early on (short chain, steep WLC) and smaller later.")
