"""Example 7 - Copolymer composition: Mayo-Lewis curves, azeotropes and composition drift.

The instantaneous copolymer composition F_1 depends on the feed f_1 and on the reactivity
ratios r_1 = k_11/k_12 and r_2 = k_22/k_21 (Mayo-Lewis equation). When r_1 r_2 ~ 1 the
copolymer is random, when r_1 r_2 -> 0 it alternates, and when both r > 1 it is blocky. If
F_1 != f_1 the feed drifts as the reaction proceeds, so a batch copolymer is itself a mixture
of compositions unless the feed is at an azeotrope (F_1 = f_1).
Optional plot: saves mayo_lewis.png if matplotlib is installed.

Reading: Hiemenz & Lodge Chapter 5 (Sections 5.2-5.5).
"""

from polyphys.polymerization import azeotrope, composition_drift, copolymer_type, mayo_lewis, mean_sequence_lengths

PAIRS = {  # representative reactivity ratios at 60 degC
    "styrene / methyl methacrylate": (0.52, 0.46),
    "styrene / maleic anhydride": (0.02, 0.0),
    "styrene / butadiene": (0.78, 1.39),
    "vinyl acetate / vinyl chloride": (0.23, 1.68),
}

print("Instantaneous copolymer composition F_1 for feed f_1 (monomer 1 named first)")
feeds = [0.1, 0.3, 0.5, 0.7, 0.9]
print(f"{'pair':<32} {'r1 r2':>6} {'type':<32} " + " ".join(f"{'f1=' + str(f):>6}" for f in feeds))
for name, (r1, r2) in PAIRS.items():
    row = " ".join(f"{mayo_lewis(f, r1, r2):>6.3f}" for f in feeds)
    print(f"{name:<32} {r1 * r2:>6.3f} {copolymer_type(r1, r2):<32} {row}")

print("\nAzeotropes (F_1 = f_1) and mean sequence lengths at f_1 = 0.5:")
for name, (r1, r2) in PAIRS.items():
    az = azeotrope(r1, r2)
    n1, n2 = mean_sequence_lengths(0.5, r1, r2)
    az_txt = f"f_1 = {az:.3f}" if az else "none"
    print(f"  {name:<32} azeotrope: {az_txt:<14} <n1> = {n1:.2f}, <n2> = {n2:.2f}")

# Composition drift in a batch reactor: vinyl acetate / vinyl chloride starting at f_1 = 0.5
name = "vinyl acetate / vinyl chloride"
r1, r2 = PAIRS[name]
drift = composition_drift(0.5, r1, r2, 0.95)
print(f"\nBatch drift for {name}, f_1(0) = 0.5:")
print(f"{'conversion':>10} {'feed f_1':>9} {'instant F_1':>12}")
for x_target in (0.0, 0.2, 0.4, 0.6, 0.8, 0.9, 0.95):
    conv, f1, big_f1 = min(drift, key=lambda row: abs(row[0] - x_target))
    print(f"{conv:>10.2f} {f1:>9.3f} {big_f1:>12.3f}")
print("Vinyl chloride (r_2 = 1.68) is consumed first; the late polymer is almost pure vinyl acetate.")
print("Remedy: semi-batch feeding of the more reactive monomer to hold the feed constant.")

try:
    import matplotlib.pyplot as plt
except ImportError:
    print("\n(matplotlib not installed - skipping plot)")
else:
    fig, ax = plt.subplots(figsize=(6, 5))
    fs = [i / 100 for i in range(1, 100)]  # open interval: F_1 is 0/0 at f_1 = 0 when r_2 = 0
    for name, (r1, r2) in PAIRS.items():
        ax.plot(fs, [mayo_lewis(f, r1, r2) for f in fs], label=f"{name} ({r1}, {r2})")
    ax.plot([0, 1], [0, 1], "k:", lw=1, label="F_1 = f_1")
    ax.set_xlabel("feed fraction f_1")
    ax.set_ylabel("copolymer composition F_1")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.4)
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig("mayo_lewis.png", dpi=130)
    print("\nSaved mayo_lewis.png")
