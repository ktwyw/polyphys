"""Example 3 - Flory (most probable) versus Poisson molar-mass distributions.

Step-growth polymerisation at extent of reaction p gives the Flory distribution
n_x = (1 - p) p^(x-1), with X_n = 1/(1-p) and dispersity D = 1 + p -> 2. A living
polymerisation in which all chains start at once and grow at the same rate gives a Poisson
distribution with D = 1 + nu/(nu+1)^2 ~ 1 + 1/X_n, i.e. almost uniform chains. The two
distributions are compared at the same number-average degree of polymerisation.
Optional plot: saves distributions.png if matplotlib is installed.

Reading: R&C Section 1.6.2-1.6.3; Hiemenz & Lodge Sections 2.4 and 4.5.
"""

from polyphys.molar_mass import flory, flory_averages, poisson, poisson_dispersity

M0 = 104.15  # g/mol, styrene repeat unit
X_N = 100.0  # target number-average degree of polymerisation

p = 1.0 - 1.0 / X_N  # Carothers: X_n = 1/(1 - p)
fl = flory(p, M0)
po = poisson(X_N - 1.0, M0)  # Poisson mean nu = X_n - 1

print(f"Same X_n = {X_N:.0f} (M_n = {X_N * M0:,.0f} g/mol) from two mechanisms\n")
print(f"{'distribution':<22} {'Mn [g/mol]':>11} {'Mw [g/mol]':>11} {'Mz [g/mol]':>11} {'D':>6}")
print(f"{'Flory (p = ' + f'{p:.2f})':<22} {fl.Mn:>11,.0f} {fl.Mw:>11,.0f} {fl.Mz:>11,.0f} {fl.dispersity:>6.3f}")
print(f"{'Poisson (living)':<22} {po.Mn:>11,.0f} {po.Mw:>11,.0f} {po.Mz:>11,.0f} {po.dispersity:>6.3f}")
mn_exact, mw_exact, d_exact = flory_averages(p, M0)
print(f"\nExact Flory averages: Mn = {mn_exact:,.0f}, Mw = {mw_exact:,.0f}, D = {d_exact:.3f}")
print(f"Exact Poisson dispersity: {poisson_dispersity(X_N - 1.0):.4f}")

print("\nWeight fraction in molar-mass windows:")
print(f"{'window':<22} {'Flory':>8} {'Poisson':>8}")
edges = [0, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0]  # in units of M_n
for lo, hi in zip(edges[:-1], edges[1:]):
    w_fl = fl.cumulative_weight_fraction(hi * fl.Mn) - fl.cumulative_weight_fraction(lo * fl.Mn)
    w_po = po.cumulative_weight_fraction(hi * po.Mn) - po.cumulative_weight_fraction(lo * po.Mn)
    print(f"{f'{lo:.1f} - {hi:.1f} Mn':<22} {w_fl:>8.3f} {w_po:>8.3f}")
print("\nThe Flory sample has a long tail of chains above 2 Mn (and many unreacted dimers);")
print("the living sample is essentially monodisperse - which is why living polymers make good standards.")

try:
    import matplotlib.pyplot as plt

    from polyphys.viz import distribution_chart
except ImportError:
    print("\n(matplotlib not installed - skipping plot)")
else:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    distribution_chart(ax, fl, label=f"Flory, p = {p:.2f}")
    distribution_chart(ax, po, label=f"Poisson, nu = {X_N - 1:.0f}")
    ax.set_xlim(1e3, 1e6)
    ax.set_title(f"Weight distributions at the same Mn = {X_N * M0:,.0f} g/mol")
    ax.grid(alpha=0.4)
    fig.tight_layout()
    fig.savefig("distributions.png", dpi=130)
    print("\nSaved distributions.png")
