"""Advanced 4: Leibler's random-phase approximation for diblock copolymer melts approaching the ODT.

In a disordered A-B diblock melt, composition fluctuations cannot grow at q = 0 (the blocks are tied
together), so the scattering function peaks at a finite q*. Leibler (Macromolecules 13, 1602 (1980)) showed
S(q)/N = 1 / [F(x, f) - 2 chi N] with x = q^2 R_g^2; the peak diverges at the spinodal (chi N)_s = 10.495 and
q* R_g = 1.946 for f = 1/2. We re-implement F(x, f) with numpy (vectorised over q), cross-check it against
polyphys.blends, map (chi N)_s and q* R_g over f, verify the mean-field law N / S(q*) = 2[(chi N)_s - chi N]
used to analyse SAXS data, and list Fredrickson-Helfand fluctuation corrections. Saves leibler_rpa.pdf/.png.

# requires: numpy, matplotlib
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402

from polyphys import blends, viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
t_start = time.perf_counter()


def g1(f, x):
    """Debye-type function g(f, x) = 2 [f x + exp(-f x) - 1] / x^2 (array version)."""
    x = np.asarray(x, dtype=float)
    return 2.0 * (f * x + np.expm1(-f * x)) / x**2


def F(x, f):
    """Leibler's F(x, f) = g(1) / [g(f) g(1-f) - (g(1) - g(f) - g(1-f))^2 / 4]."""
    g, ga, gb = g1(1.0, x), g1(f, x), g1(1.0 - f, x)
    return g / (ga * gb - 0.25 * (g - ga - gb) ** 2)


def spinodal_numpy(f, x_grid):
    """(chi N)_s and x* = (q* R_g)^2 from a dense grid plus parabolic refinement of the minimum of F."""
    vals = F(x_grid, f)
    i = int(np.argmin(vals))
    x0, x1, x2 = x_grid[i - 1 : i + 2]
    y0, y1, y2 = vals[i - 1 : i + 2]
    denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
    b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
    xs = -b / (2 * a)
    return 0.5 * float(F(np.array([xs]), f)[0]), xs


x_grid = np.linspace(0.3, 60.0, 20001 if QUICK else 200001)
fs = np.linspace(0.1, 0.9, 17 if QUICK else 81)
spin = np.array([spinodal_numpy(f, x_grid) for f in fs])  # columns (chi N)_s, x*

print("Mean-field spinodal of a diblock melt, numpy re-implementation vs polyphys.blends.leibler_spinodal")
print(f"{'f':>5} {'(chiN)_s numpy':>15} {'library':>9} {'q* R_g numpy':>13} {'library':>9}")
max_diff = 0.0
for f in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
    cn, xs = spinodal_numpy(f, x_grid)
    cn_lib, xs_lib = blends.leibler_spinodal(f), blends.leibler_peak_position(f)
    max_diff = max(max_diff, abs(cn - cn_lib) / cn_lib)
    print(f"{f:>5.2f} {cn:>15.3f} {cn_lib:>9.3f} {np.sqrt(xs):>13.4f} {np.sqrt(xs_lib):>9.4f}")

# Mean-field structure factor of a symmetric diblock with N = 200 Kuhn segments of b = 0.6 nm (illustrative).
N, b, f = 200, 0.6, 0.5
Rg = b * np.sqrt(N / 6)
chi_ns = [0.0, 5.0, 8.0, 9.5, 10.2]
q = np.linspace(0.005, 5.0 / Rg, 600)
S = {cn: np.array([blends.diblock_structure_factor(qq, f, N, cn / N, b) for qq in q]) for cn in chi_ns}
cn_s, xs = spinodal_numpy(0.5, x_grid)
# "SAXS analysis": the inverse peak intensity is linear in chi N and extrapolates to zero at the spinodal.
chi_scan = np.linspace(2.0, 10.3, 12)
inv_peak = np.array([1.0 / (N * blends.diblock_structure_factor(np.sqrt(xs) / Rg, f, N, c / N, b)) for c in chi_scan])
slope, icpt = np.polyfit(chi_scan, inv_peak * N, 1)
# limiting forms: S -> 0 as q -> 0 (incompressibility), S/N -> 2 f (1-f) / x for q R_g >> 1
x_big = 1.0e4
large_q = (1.0 / F(np.array([x_big]), f)[0]) * x_big / (2 * f * (1 - f))
sym = max(abs(a - c) for a, c in zip(spin[:, 0], spin[::-1, 0]))

print()
print(f"{'check':<44} {'computed':>11} {'reference':>10}")
print(f"{'(chi N)_s at f = 1/2':<44} {cn_s:>11.3f} {10.495:>10.3f}")
print(f"{'q* R_g at f = 1/2':<44} {np.sqrt(xs):>11.4f} {1.946:>10.3f}")
print(f"{'max rel. difference numpy vs library':<44} {max_diff:>11.1e} {0.0:>10.1f}")
print(f"{'symmetry |(chiN)_s(f) - (chiN)_s(1-f)|':<44} {sym:>11.1e} {0.0:>10.1f}")
print(f"{'N/S(q*) vs chi N: slope':<44} {slope:>11.3f} {-2.0:>10.3f}")
print(f"{'N/S(q*) vs chi N: zero crossing':<44} {-icpt / slope:>11.3f} {10.495:>10.3f}")
print(f"{'S(q -> 0) / N':<44} {S[8.0][0]:>11.1e} {0.0:>10.1f}")
print(f"{'large-q limit S x / [2 N f(1-f)]':<44} {large_q:>11.4f} {1.0:>10.3f}")
print(f"{'period at the spinodal 2 pi / q* [nm]':<44} {2 * np.pi * Rg / np.sqrt(xs):>11.2f} {'':>10}")
print()
print("Fluctuations (Fredrickson & Helfand 1987) shift the f = 1/2 transition to a first-order ODT at")
print("(chi N)_ODT = 10.495 + 41.0 Nbar^(-1/3), Nbar = N b^6 / v^2 the invariant degree of polymerisation:")
for nbar in (1e2, 1e3, 1e4, 1e6):
    print(f"   Nbar = {nbar:>8.0e}:  (chi N)_ODT = {10.495 + 41.0 * nbar ** (-1 / 3):6.2f}")
print("Mean-field theory is exact only for infinitely long chains; real ODTs of typical diblocks lie at chi N ~ 12-20.")

with viz.style("paper"):
    fig, (ax1, ax2, ax3) = viz.figure("double", aspect=0.33, ncols=3)
    cmap = matplotlib.colormaps["viridis"]
    for i, cn in enumerate(chi_ns):
        ax1.semilogy(q * Rg, S[cn], color=cmap(i / (len(chi_ns) - 1) * 0.9), label=rf"$\chi N$ = {cn:g}")
    ax1.axvline(np.sqrt(xs), color="0.5", lw=0.6, ls=":")
    ax1.text(np.sqrt(xs) * 1.05, 2e-3, r"$q^*R_g$ = 1.946", fontsize="x-small", color="0.3")
    ax1.set(xlabel=r"$q R_g$", ylabel=r"$S(q) / N$", ylim=(1e-3, 5), xlim=(0, 5))
    ax1.legend(loc="upper right", fontsize="xx-small")
    ax2.plot(fs, spin[:, 0], color=viz.COLORS["blue"])
    ax2.plot(0.5, cn_s, "o", color=viz.COLORS["blue"], ms=4)
    ax2.set(xlabel="A-block fraction $f$", ylabel=r"$(\chi N)_s$", ylim=(0, 60))
    ax2.text(0.5, 14, "disordered", ha="center", fontsize="x-small")
    ax2.text(0.5, 45, "microphase\nseparated", ha="center", fontsize="x-small")
    twin = ax2.twinx()
    twin.plot(fs, np.sqrt(spin[:, 1]), "--", color=viz.COLORS["vermillion"])
    twin.set_ylabel(r"$q^* R_g$ (dashed)", color=viz.COLORS["vermillion"])
    twin.set_ylim(1.5, 2.5)
    ax3.plot(chi_scan, inv_peak * N, "o", color=viz.COLORS["vermillion"], ms=4, label="RPA peak intensity")
    cc = np.linspace(0, 11, 20)
    ax3.plot(cc, slope * cc + icpt, "k-", lw=0.8, label=r"$2[(\chi N)_s - \chi N]$")
    ax3.set(xlabel=r"$\chi N$", ylabel=r"$N / S(q^*)$", xlim=(0, 11), ylim=(0, None))
    ax3.legend(loc="upper right", fontsize="x-small")
    viz.label_panels([ax1, ax2, ax3], y=1.03)
    files = viz.savefig(fig, "leibler_rpa")
print("Saved", ", ".join(str(f) for f in files))
print(f"Run time {time.perf_counter() - t_start:.1f} s")
