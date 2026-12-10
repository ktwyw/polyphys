"""Publication figure 3: linear viscoelasticity of an entangled polystyrene melt and time-temperature superposition.

(a) Master curve of G'(omega) and G''(omega) at T_ref = 160 degC for a monodisperse PS melt, M = 200 kg/mol
(Z = M / M_e = 15 entanglements). The relaxation spectrum is a generalised Maxwell model built from the
Doi-Edwards reptation modes (G_N 8 / pi^2 p^2 at tau_rep / p^2, p odd) plus Rouse modes inside the tube
(nu k T each at tau_R / 2 p^2, p >= Z); the plateau modulus is (4/5) rho R T / M_e from the polymer database.
Markers are illustrative isotherms (0.1-100 rad/s, 120-220 degC) shifted by a_T: they fall on the master curve.
(b) The WLF shift factors used in (a) (universal constants converted from T_g = 100 degC to T_ref), with the
Arrhenius line of the same slope at T_ref to show why polymer melts are not Arrhenius near T_g.
The monomer time tau_0 = 1e-7 s at 160 degC is an illustrative choice (gives eta_0 of order 1e5 Pa s).

Demonstrates: a colour-mapped series with a colour bar, slope triangles on log-log axes, a reference
line with a label, matching marker colours across panels, and vector/raster export. Saves fig_master_curve.*

# requires: matplotlib, numpy
"""

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from polyphys import R_GAS, get_polymer, viz  # noqa: E402
from polyphys.dynamics import plateau_modulus  # noqa: E402
from polyphys.glass_transition import wlf_reference_shift  # noqa: E402
from polyphys.viscoelasticity import GeneralizedMaxwell, arrhenius_shift, wlf_shift  # noqa: E402

ps = get_polymer("PS")
M, T_REF, TAU_0 = 2.0e5, 433.15, 1e-7  # g/mol, K, s (tau_0 illustrative)
N_K = ps.kuhn_segments(M)
N_E = ps.entanglement_segments
Z = M / ps.entanglement_mass
G_N = plateau_modulus(ps.density, ps.entanglement_mass, T_REF)
tau_rep = 3 * TAU_0 * N_K**3 / N_E
tau_r = TAU_0 * N_K**2

moduli, times = [], []
for p in range(1, 200, 2):  # reptation (Doi-Edwards)
    moduli.append(G_N * 8 / (np.pi**2 * p**2))
    times.append(tau_rep / p**2)
g_chain = ps.density * 1e3 * R_GAS * T_REF / (M * 1e-3)
for p in range(int(round(Z)), int(N_K) + 1):  # Rouse modes shorter than one entanglement strand
    moduli.append(g_chain)
    times.append(tau_r / (2 * p**2))
melt = GeneralizedMaxwell(moduli, times)

C1, C2 = wlf_reference_shift(17.44, 51.6, ps.Tg, T_REF)
E_A = math.log(10.0) * R_GAS * C1 * T_REF**2 / C2  # Arrhenius energy with the same slope at T_ref [J/mol]
iso_temps = np.arange(120.0, 221.0, 20.0) + 273.15
window = np.logspace(-1, 2, 10)
cmap = plt.get_cmap("viridis")
colour = {t: cmap((t - iso_temps[0]) / (iso_temps[-1] - iso_temps[0])) for t in iso_temps}

with viz.style("paper"):
    fig, (ax1, ax2) = viz.figure("double", aspect=0.40, ncols=2, gridspec_kw={"width_ratios": [1.35, 1]})

    # (a) master curve
    w = np.logspace(-4, 8, 400)
    g1 = np.array([melt.storage_modulus(x) for x in w])
    g2 = np.array([melt.loss_modulus(x) for x in w])
    ax1.loglog(w, g1, color="k", label=r"$G'$")
    ax1.loglog(w, g2, "--", color="k", label=r"$G''$")
    for t in iso_temps:
        a_t = wlf_shift(t, T_REF, C1, C2)
        ws = window * a_t
        ax1.loglog(ws, [melt.storage_modulus(x) for x in ws], "o", ms=2.8, color=colour[t], zorder=4)
        ax1.loglog(ws, [melt.loss_modulus(x) for x in ws], "o", ms=2.8, mfc="white", color=colour[t], zorder=4)
    ax1.axhline(G_N, ls=":", color="0.4", lw=0.8)
    ax1.text(
        2e-4,
        G_N * 1.25,
        rf"$G_N^0 = \frac{{4}}{{5}}\rho RT/M_e$ = {G_N / 1e6:.2f} MPa",
        fontsize="x-small",
        color="0.25",
    )
    # terminal behaviour of the model itself: G' ~ omega^2, G'' ~ omega
    ax1.text(1.5e-1, melt.storage_modulus(1.5e-1) * 0.12, r"$G' \propto \omega^2$", fontsize="x-small", ha="left")
    ax1.text(1e-3, melt.loss_modulus(1e-3) * 4, r"$G'' \propto \omega$", fontsize="x-small", ha="right")
    w_x = melt.crossover_frequency()
    ax1.annotate(
        r"$\omega_c \approx 1/\tau_{rep}$" + f"\n= {w_x:.2g} rad/s",
        (w_x, melt.storage_modulus(w_x)),
        xytext=(40, 1.2e3),
        fontsize="x-small",
        arrowprops={"arrowstyle": "->", "lw": 0.5, "color": "0.3"},
    )
    ax1.text(3e5, 4e6, "Rouse modes", fontsize="x-small", color="0.25", ha="center")
    ax1.set(
        xlabel=rf"$\omega\,a_T$ [rad/s]  ($T_{{ref}}$ = {T_REF - 273.15:.0f} °C)",
        ylabel=r"$G'$, $G''$ [Pa]",
        xlim=(1e-4, 1e7),
        ylim=(1e1, 3e7),
    )
    ax1.legend(loc="upper left", ncols=2)
    ax1.set_title(f"PS melt, M = {M / 1e3:.0f} kg/mol, Z = {Z:.0f}  (filled G', open G'')", fontsize="small")

    # (b) shift factors
    ts = np.linspace(ps.Tg + 5, 500, 200)
    ax2.plot(ts - 273.15, [np.log10(wlf_shift(t, T_REF, C1, C2)) for t in ts], color="k", label="WLF")
    ax2.plot(
        ts - 273.15,
        [np.log10(arrhenius_shift(t, T_REF, E_A)) for t in ts],
        ":",
        color=viz.COLORS["vermillion"],
        label=rf"Arrhenius, $E_a$ = {E_A / 1e3:.0f} kJ/mol",
    )
    for t in iso_temps:
        ax2.plot(t - 273.15, np.log10(wlf_shift(t, T_REF, C1, C2)), "o", ms=4, color=colour[t], mec="k", mew=0.4)
    ax2.text(
        0.97,
        0.97,
        rf"$C_1$ = {C1:.2f}, $C_2$ = {C2:.1f} K"
        + "\n"
        + rf"at $T_{{ref}}$ = {T_REF - 273.15:.0f} °C"
        + "\n"
        + rf"($T_g$ = {ps.Tg - 273.15:.0f} °C)",
        transform=ax2.transAxes,
        ha="right",
        va="top",
        fontsize="x-small",
    )
    ax2.set(xlabel="temperature [°C]", ylabel=r"$\log_{10} a_T$", xlim=(100, 225), ylim=(-6, 7.5))
    ax2.legend(loc="lower left")
    sm = plt.cm.ScalarMappable(
        cmap=cmap,
        norm=plt.Normalize(iso_temps[0] - 273.15, iso_temps[-1] - 273.15),
    )
    cb = fig.colorbar(sm, ax=ax2, pad=0.02, fraction=0.06)
    cb.set_label("isotherm temperature [°C]", fontsize="small")

    viz.label_panels([ax1, ax2], x=-0.12, y=1.02)
    files = viz.savefig(fig, "fig_master_curve", ("pdf", "png", "svg"))

print(f"{'quantity':<28} {'value':>12}")
for name, val, unit in (
    ("Kuhn monomers N", N_K, ""),
    ("entanglements Z", Z, ""),
    ("plateau modulus G_N0", G_N / 1e6, "MPa"),
    ("reptation time tau_rep", tau_rep, "s"),
    ("1 / crossover frequency", 1 / w_x, "s"),
    ("zero-shear viscosity", melt.zero_shear_viscosity, "Pa s"),
    ("WLF C1, C2 at 160 degC", C1, f"/ {C2:.1f} K"),
):
    print(f"{name:<28} {val:12.4g} {unit}")
print("The G'-G'' crossover sits near 1/tau_rep; between omega_c and 1/tau_e the melt is a rubber (plateau G_N0).")
print("Saved", ", ".join(str(f) for f in files))
