"""Elementary Polymer Physics - Week 9 - Example 10: diblock copolymer morphology map versus f and chi N.

Above the order-disorder line the morphology is set mainly by the composition f: the interface
curves towards the minority block so that the longer (majority) block can relax its stretching.
Going from symmetric to asymmetric: lamellae -> gyroid -> hexagonal cylinders -> BCC spheres.
The map here combines the mean-field spinodal (Leibler) with the strong-segregation composition windows
of polyphys.blends.morphology; the full self-consistent-field map (Matsen & Bates 1996) has curved
boundaries but the same sequence. Saves bcp_morphology_map.png.
Reading: R&C Section 4.7; Bates & Fredrickson, Physics Today 52(2), 32 (1999); Matsen & Bates, Macromolecules 1996.

# requires: numpy, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np

from polyphys.blends import leibler_spinodal, morphology

print("Predicted morphology (A-block fraction f) at three segregation strengths:")
fs = (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.65, 0.75, 0.85)
print(f"{'f':>5} {'(chiN)_s':>9}" + "".join(f"{f'chi N = {c}':>24}" for c in (15, 30, 80)))
for f in fs:
    row = "".join(f"{morphology(f, c):>24}" for c in (15, 30, 80))
    print(f"{f:>5.2f} {leibler_spinodal(f):>9.1f}{row}")
print("For f > 1/2 the roles of A and B swap: f = 0.75 forms cylinders of B in an A matrix.")
print("Examples: SBS thermoplastic elastomer (f_PS ~ 0.25-0.30) -> glassy PS cylinders or spheres")
print("that act as physical crosslinks in a rubbery PB matrix (Week 10 networks without chemistry).\n")

# --- map
names = ["disordered", "spheres (BCC)", "cylinders (hexagonal)", "gyroid", "lamellae"]
colors = ["#f0f0f0", "#56B4E9", "#009E73", "#E69F00", "#D55E00"]
f_grid = np.linspace(0.05, 0.95, 181)
chin_grid = np.linspace(0.0, 80.0, 161)
spinodal = np.array([leibler_spinodal(f) for f in f_grid])
index = np.zeros((chin_grid.size, f_grid.size))
for j, f in enumerate(f_grid):
    m = names.index(morphology(f))
    index[:, j] = np.where(chin_grid >= spinodal[j], m, 0)

fig, ax = plt.subplots(figsize=(6.5, 5.2))
cmap = plt.matplotlib.colors.ListedColormap(colors)
ax.pcolormesh(f_grid, chin_grid, index, cmap=cmap, vmin=-0.5, vmax=4.5, shading="auto")
ax.plot(f_grid, spinodal, color="black", lw=1.2, label="mean-field ODT / spinodal (Leibler)")
for name, color in zip(names, colors):
    ax.fill_between([], [], color=color, label=name)
ax.set(xlabel="volume fraction of A block, f", ylabel=r"$\chi N$", xlim=(0.05, 0.95), ylim=(0, 80))
ax.set_title("Diblock copolymer morphology map (schematic, mean field)")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), fontsize=7, ncol=3, frameon=False)
fig.tight_layout()
fig.savefig("bcp_morphology_map.png", dpi=150, bbox_inches="tight")
print("Saved bcp_morphology_map.png")
print("Read the map vertically: cooling (chi N up) a disordered f = 0.3 melt orders at chi N ~ 14.6, while")
print("an f = 0.1 melt needs chi N ~ 74 - strongly asymmetric diblocks are hard to order at all.")
