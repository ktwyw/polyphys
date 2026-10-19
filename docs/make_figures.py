"""Regenerate the PNG figures used in the README gallery.

Usage:  python docs/make_figures.py   (requires matplotlib)

Writes phase_diagram.png, force_extension.png, rubber_stress_strain.png,
viscosity_vs_molar_mass.png and master_curve.png into docs/images/.
"""

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from polyphys import POLYMERS, GeneralizedMaxwell, dynamics, rubber, single_chain, solutions  # noqa: E402
from polyphys.glass_transition import wlf_reference_shift  # noqa: E402
from polyphys.polymers import CHI_PARAMETERS  # noqa: E402
from polyphys.viscoelasticity import vertical_shift, wlf_shift  # noqa: E402
from polyphys.viz import COLORS  # noqa: E402

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
PALETTE = [COLORS[c] for c in ("blue", "vermillion", "green", "orange", "purple")]


def _save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print(f"Saved docs/images/{name}")


def phase_diagram() -> None:
    """Flory-Huggins binodals and spinodals of polystyrene in cyclohexane for four molar masses."""
    chi_model = CHI_PARAMETERS[("PS", "cyclohexane")]
    v_site = 108.0  # molar volume of cyclohexane [cm3/mol] = lattice site
    rho_ps = 1.05  # g/cm3 near room temperature
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for color, m in zip(PALETTE, (4e4, 1e5, 4e5, 2e6)):
        n = m / (rho_ps * v_site)  # lattice sites per chain
        phi_c, chi_c = solutions.critical_point(n)
        chi_max = chi_model.chi(273.15 - 32.0)  # down to -32 degC
        chis = [chi_c + (chi_max - chi_c) * (i / 60) ** 2 for i in range(1, 61)]
        rows = []
        for chi in chis:
            b = solutions.binodal(n, chi)
            s = solutions.spinodal_compositions(n, chi)
            t = chi_model.B / (chi - chi_model.A) - 273.15
            rows.append((t, b[0], b[1], s[0], s[1]))
        tc = chi_model.B / (chi_c - chi_model.A) - 273.15
        ts = [r[0] for r in rows]
        ax.plot(
            [r[1] for r in rows][::-1] + [phi_c] + [r[2] for r in rows],
            ts[::-1] + [tc] + ts,
            color=color,
            lw=1.8,
            label=f"M = {m / 1e3:,.0f} kg/mol",
        )
        ax.plot(
            [r[3] for r in rows][::-1] + [phi_c] + [r[4] for r in rows],
            ts[::-1] + [tc] + ts,
            "--",
            color=color,
            lw=1,
        )
        ax.plot(phi_c, tc, "o", color=color, ms=4)
    theta = chi_model.theta_temperature - 273.15
    ax.axhline(theta, color="grey", lw=0.8, ls=":")
    ax.text(0.215, theta + 0.8, rf"$\Theta$ = {theta:.1f} °C", color="grey", fontsize=9)
    ax.plot([], [], "k-", lw=1.5, label="binodal")
    ax.plot([], [], "k--", lw=1, label="spinodal")
    ax.set(
        xlim=(0, 0.3),
        ylim=(-30, 40),
        xlabel=r"polymer volume fraction $\phi$",
        ylabel="temperature [°C]",
        title="Polystyrene in cyclohexane (Flory–Huggins)",
    )
    ax.legend(loc="center right", fontsize=8)
    ax.grid(alpha=0.3)
    _save(fig, "phase_diagram.png")


def force_extension() -> None:
    """Force-extension of Gaussian, freely jointed and worm-like chains with the same Kuhn length."""
    n, b, temp = 100, 1.0, 298.0
    fig, ax = plt.subplots(figsize=(6, 4.5))
    xs = [i / 400 for i in range(1, 400)]
    gauss = [single_chain.gaussian_force(x * n * b, n, b, temp) * 1e12 for x in xs]
    fjc = [single_chain.fjc_force(x * n * b, n, b, temp) * 1e12 for x in xs]
    wlc = [single_chain.wlc_force(x * n * b, n * b, b / 2, temp) * 1e12 for x in xs]
    ax.semilogy(xs, gauss, color=PALETTE[0], lw=1.8, label="Gaussian spring")
    ax.semilogy(xs, fjc, color=PALETTE[1], lw=1.8, label="freely jointed (Langevin)")
    ax.semilogy(xs, wlc, color=PALETTE[2], lw=1.8, label="worm-like (Marko–Siggia)")
    kt_b = single_chain.thermal_force_scale(b, temp) * 1e12
    ax.axhline(kt_b, color="grey", lw=0.8, ls=":")
    ax.text(0.02, kt_b * 1.25, r"$k_BT/b$", color="grey", fontsize=9)
    ax.set(
        xlim=(0, 1),
        ylim=(0.01, 1000),
        xlabel=r"relative extension $x/R_{max}$",
        ylabel="force [pN]",
        title=f"Stretching a chain: N = {n}, b = {b:g} nm, T = {temp:.0f} K",
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, which="both")
    _save(fig, "force_extension.png")


def rubber_stress_strain() -> None:
    """Uniaxial engineering stress of a network: affine, phantom, Mooney-Rivlin and finite extensibility."""
    g = 0.5e6  # affine shear modulus [Pa]
    lams = [1 + 0.02 * i for i in range(0, 226)]
    n_kuhn = 30  # Kuhn monomers per strand: lambda_max = sqrt(30) = 5.5
    c2 = 0.1e6
    c1 = g / 2 - c2  # same small-strain modulus G = 2 (C1 + C2)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(lams, [rubber.uniaxial_stress(x, g) / 1e6 for x in lams], color=PALETTE[0], lw=1.8, label="affine")
    ax.plot(
        lams,
        [rubber.uniaxial_stress(x, g / 2) / 1e6 for x in lams],
        color=PALETTE[2],
        lw=1.8,
        label="phantom (f = 4)",
    )
    ax.plot(
        lams,
        [rubber.mooney_rivlin_stress(x, c1, c2) / 1e6 for x in lams],
        color=PALETTE[3],
        lw=1.8,
        label=rf"Mooney–Rivlin ($C_2$ = {c2 / 1e6:.1f} MPa)",
    )
    lam_fe = [x for x in lams if x < 0.985 * math.sqrt(n_kuhn)]
    ax.plot(
        lam_fe,
        [rubber.finite_extensibility_stress(x, g, n_kuhn) / 1e6 for x in lam_fe],
        color=PALETTE[1],
        lw=1.8,
        label=f"finite extensibility (N = {n_kuhn})",
    )
    ax.axvline(math.sqrt(n_kuhn), color="grey", lw=0.8, ls=":")
    ax.text(math.sqrt(n_kuhn) - 0.08, 0.3, r"$\lambda_{max} = \sqrt{N}$", color="grey", ha="right", fontsize=9)
    ax.set(
        xlim=(1, 5.5),
        ylim=(0, 6),
        xlabel=r"stretch ratio $\lambda$",
        ylabel="engineering stress [MPa]",
        title="Rubber elasticity, G = 0.5 MPa",
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    _save(fig, "rubber_stress_strain.png")


def viscosity_vs_molar_mass() -> None:
    """Zero-shear melt viscosity: Rouse (M^1) below M_c and reptation (M^3.4 observed, M^3 pure) above."""
    ps = POLYMERS["PS"]
    mc = 2.0 * ps.entanglement_mass  # critical molar mass ~ 2 M_e
    eta_c = 200.0  # illustrative viscosity at M_c for PS near 180 degC [Pa s]
    ms = [10 ** (3.5 + 0.02 * i) for i in range(151)]
    eta = [dynamics.viscosity_molar_mass_scaling(m, mc, eta_c) for m in ms]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.loglog(ms, eta, color=PALETTE[0], lw=2, label=r"empirical: $\eta \propto M$, then $M^{3.4}$")
    rep = [m for m in ms if m >= mc]
    ax.loglog(
        rep,
        [dynamics.viscosity_molar_mass_scaling(m, mc, eta_c, exponent=3.0) for m in rep],
        "--",
        color=PALETTE[1],
        lw=1.5,
        label=r"pure reptation: $\eta \propto M^{3}$",
    )
    ax.axvline(mc, color="grey", lw=0.8, ls=":")
    ax.text(mc * 1.1, 15, rf"$M_c \approx 2M_e$ = {mc / 1e3:.0f} kg/mol", color="grey", fontsize=9)
    ax.text(4e3, 150, "Rouse\nslope 1", fontsize=9, color=PALETTE[0])
    ax.text(1.1e5, 1e7, "entangled\nslope 3.4", fontsize=9, color=PALETTE[0])
    ax.set(
        xlabel="molar mass M [g/mol]",
        ylabel=r"zero-shear viscosity $\eta_0$ [Pa s]",
        title="Melt viscosity of polystyrene (illustrative scale)",
    )
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3, which="both")
    _save(fig, "viscosity_vs_molar_mass.png")


def _melt_model(t_ref: float) -> GeneralizedMaxwell:
    """Prony series for an entangled PS melt at T_ref: Doi-Edwards terminal modes plus fast Rouse modes."""
    ps = POLYMERS["PS"]
    m = 2.0e5
    z = m / ps.entanglement_mass
    n = ps.kuhn_segments(m)
    g_n = dynamics.plateau_modulus(ps.density, ps.entanglement_mass, t_ref)
    tau_d = 1.0  # terminal time at T_ref [s]
    tau_r = tau_d / (3.0 * z)
    moduli, times = [], []
    for p in range(1, 60, 2):  # Doi-Edwards reptation modes
        moduli.append(g_n * 8.0 / (math.pi**2 * p**2))
        times.append(tau_d / p**2)
    g_chain = ps.density * 1e3 * 8.314462618 * t_ref / (m * 1e-3)
    for p in range(int(z) + 1, int(n) + 1):  # Rouse modes faster than the entanglement time
        moduli.append(g_chain)
        times.append(tau_r / (2.0 * p**2))
    return GeneralizedMaxwell(moduli, times)


def master_curve() -> None:
    """Time-temperature superposition: frequency sweeps at nine temperatures collapse with WLF shift factors."""
    t_g, t_ref = 373.15, 433.15
    c1, c2 = wlf_reference_shift(17.44, 51.6, t_g, t_ref)
    model = _melt_model(t_ref)
    temps = [393.15 + 10 * k for k in range(9)]
    omegas = [10 ** (-1 + 0.25 * k) for k in range(13)]  # 0.1-100 rad/s, as measured on a rheometer
    cmap = plt.get_cmap("coolwarm")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for k, t in enumerate(temps):
        a_t = wlf_shift(t, t_ref, c1, c2)
        b_t = vertical_shift(t, t_ref, 1.0, 1.0)  # constant density: b_T = T_ref / T
        # what the rheometer would measure at T, then shifted back onto the reference curve
        gp = [model.storage_modulus(w * a_t) / b_t for w in omegas]
        gpp = [model.loss_modulus(w * a_t) / b_t for w in omegas]
        c = cmap(k / (len(temps) - 1))
        ax.loglog([w * a_t for w in omegas], [g * b_t for g in gp], "o", ms=4, color=c, label=f"{t - 273.15:.0f} °C")
        ax.loglog([w * a_t for w in omegas], [g * b_t for g in gpp], "s", ms=3.5, mfc="none", color=c)
    wm = [10 ** (-4 + 0.05 * i) for i in range(181)]
    ax.loglog(wm, [model.storage_modulus(w) for w in wm], "k-", lw=0.8)
    ax.loglog(wm, [model.loss_modulus(w) for w in wm], "k--", lw=0.8)
    ax.set(
        xlim=(1e-4, 1e5),
        ylim=(1e1, 3e6),
        xlabel=rf"reduced frequency $\omega a_T$ [rad/s]  (T$_{{ref}}$ = {t_ref - 273.15:.0f} °C)",
        ylabel=r"$b_T G'$ (filled), $b_T G''$ (open) [Pa]",
        title="Time–temperature superposition, PS 200 kg/mol",
    )
    ax.legend(loc="upper left", fontsize=7, ncol=3, title="WLF-shifted isotherms", title_fontsize=7)
    ax.grid(alpha=0.3, which="both")
    inset = ax.inset_axes([0.64, 0.15, 0.32, 0.28])
    tt = [t_g + 15 + i for i in range(111)]
    inset.plot([t - 273.15 for t in tt], [math.log10(wlf_shift(t, t_ref, c1, c2)) for t in tt], color=PALETTE[0])
    inset.plot([t - 273.15 for t in temps], [math.log10(wlf_shift(t, t_ref, c1, c2)) for t in temps], "k.", ms=4)
    inset.set_xlabel("T [°C]", fontsize=7)
    inset.set_ylabel(r"log$_{10}a_T$", fontsize=7)
    inset.tick_params(labelsize=6)
    inset.grid(alpha=0.3)
    _save(fig, "master_curve.png")


if __name__ == "__main__":
    phase_diagram()
    force_extension()
    rubber_stress_strain()
    viscosity_vs_molar_mass()
    master_curve()
