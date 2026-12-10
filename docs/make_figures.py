"""Regenerate the standalone publication overview figures in docs/images/ using polyphys.plotting (Josey 2024).

Usage:
    python docs/make_figures.py
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from polyphys import POLYMERS, R_GAS, GeneralizedMaxwell, dynamics, rubber, single_chain, solutions  # noqa: E402
from polyphys.glass_transition import wlf_reference_shift  # noqa: E402
from polyphys.plotting import COLORS, figure, palette, panel_label, slope_triangle, use_style  # noqa: E402
from polyphys.polymers import CHI_PARAMETERS  # noqa: E402
from polyphys.viscoelasticity import fit_prony, vertical_shift, wlf_shift  # noqa: E402

OUT = Path(__file__).resolve().parent / "images"
OUT.mkdir(exist_ok=True)
use_style()


def _save(fig, name: str) -> None:
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)
    print(f"Saved docs/images/{name}")


def checks_overview() -> None:
    """Two-panel verification overview figure for README 'What the checks show'."""
    fig, axes = figure(1, 2)

    # Panel (a): 1D Brownian tube survival Monte Carlo vs Doi-Edwards analytical odd-mode series
    rng = np.random.default_rng(20261210)
    n_chains, n_steps = 5000, 1600
    t_max = 2.5  # in units of tau_rep; D_curv = L^2 / (pi^2 tau_rep), take L = 1 -> D = 1 / pi^2
    dt = t_max / n_steps
    d_curv = 1.0 / (math.pi**2)
    pos = np.linspace(0.5 / n_chains, 1.0 - 0.5 / n_chains, n_chains)
    alive = np.ones(n_chains, dtype=bool)
    sample_idx = np.linspace(0, n_steps, 18, dtype=int)
    sample_set = set(sample_idx.tolist())
    t_mc, psi_mc = [], []
    step_sigma = math.sqrt(2.0 * d_curv * dt)
    for step in range(n_steps + 1):
        if step in sample_set:
            t_mc.append(step * dt)
            psi_mc.append(float(alive.mean()))
        if step < n_steps:
            idx_alive = np.flatnonzero(alive)
            pos[idx_alive] += step_sigma * rng.normal(size=idx_alive.size)
            escaped = (pos[idx_alive] <= 0.0) | (pos[idx_alive] >= 1.0)
            alive[idx_alive[escaped]] = False

    t_grid = np.linspace(0.0, t_max, 250)
    psi_de = np.array([dynamics.reptation_modulus(float(t), 1.0, 1.0, n_modes=400) for t in t_grid])
    axes[0].semilogy(t_grid, psi_de, "-", color=COLORS["cobalt"], lw=1.8, label="Doi–Edwards odd-mode series")
    axes[0].semilogy(
        t_mc,
        psi_mc,
        "o",
        color=COLORS["crimson"],
        mfc="white",
        mew=1.3,
        ms=4.8,
        label="1D tube-escape MC ($M = 5000$)",
    )
    axes[0].set(
        xlabel=r"normalized time $t / \tau_{\mathrm{rep}}$",
        ylabel=r"surviving tube fraction $\psi(t)$",
        xlim=(0.0, 2.5),
        ylim=(4e-2, 1.25),
    )
    axes[0].legend(loc="upper right", fontsize=7.5)
    panel_label(axes[0], "(a)", x=0.04, y=0.20)

    # Panel (b): Active-set Lawson-Hanson NNLS Prony fit vs unconstrained normal equations on KWW decay
    t_data = np.geomspace(1e-4, 1e2, 41)
    g_true = 1.0e6 * np.exp(-((t_data / 0.1) ** 0.45))
    taus = [10.0**k for k in range(-5, 3)]
    gm_nnls = fit_prony(t_data.tolist(), g_true.tolist(), taus)
    A = np.exp(-t_data[:, None] / np.asarray(taus)[None, :])
    g_ols, *_ = np.linalg.lstsq(A, g_true, rcond=None)

    x_idx = np.arange(len(taus))
    axes[1].axhline(0.0, color="#666666", ls=":", lw=0.9)
    axes[1].bar(
        x_idx - 0.16,
        np.asarray(gm_nnls.moduli) / 1e3,
        width=0.30,
        color=COLORS["cobalt"],
        label=r"passive NNLS ($G_k \geq 0$)",
    )
    axes[1].plot(
        x_idx + 0.16,
        np.clip(g_ols / 1e3, -180.0, 520.0),
        "s",
        color=COLORS["crimson"],
        mfc="white",
        mew=1.3,
        ms=5.0,
        label="unconstrained OLS (clipped axis)",
    )
    axes[1].set(
        xticks=x_idx[::2],
        xticklabels=[r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$"],
        xlabel=r"Prony mode time $\tau_k$ (s)",
        ylabel=r"mode weight $G_k$ (kPa)",
        ylim=(-220.0, 575.0),
    )
    axes[1].legend(loc="lower right", fontsize=7.2)
    panel_label(axes[1], "(b)", x=0.04, y=0.94)

    _save(fig, "checks_overview.png")


def phase_diagram() -> None:
    """Flory-Huggins binodals and spinodals of polystyrene in cyclohexane (v_site = 108.7 cm3/mol)."""
    chi_model = CHI_PARAMETERS[("PS", "cyclohexane")]
    v_site = 108.7
    rho_ps = 1.05
    cols = palette(4)
    fig, ax = figure(1, 1, width=4.8, height=3.3)
    for color, m in zip(cols, (4e4, 1e5, 4e5, 2e6)):
        n = m / (rho_ps * v_site)
        phi_c, chi_c = solutions.critical_point(n)
        chi_max = chi_model.chi(273.15 - 32.0)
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
            lw=1.7,
            label=f"$M = {int(m / 1e3)}$ kg/mol",
        )
        ax.plot(
            [r[3] for r in rows][::-1] + [phi_c] + [r[4] for r in rows],
            ts[::-1] + [tc] + ts,
            "--",
            color=color,
            lw=1.1,
        )
        ax.plot(phi_c, tc, "o", color=color, mfc="white", mew=1.3, ms=4.6)
    theta = chi_model.theta_temperature - 273.15
    ax.axhline(theta, color="#666666", lw=0.9, ls=":")
    ax.text(0.205, theta + 1.0, rf"$\Theta = {theta:.1f}\ ^\circ$C", color="#555555", fontsize=8.5)
    ax.plot([], [], "-", color="#333333", lw=1.6, label="binodal")
    ax.plot([], [], "--", color="#333333", lw=1.1, label="spinodal")
    ax.set(
        xlim=(0.0, 0.30),
        ylim=(-30.0, 40.0),
        xlabel=r"polymer volume fraction $\phi$",
        ylabel=r"temperature ($^\circ$C)",
    )
    ax.legend(loc="center right", fontsize=7.5)
    _save(fig, "phase_diagram.png")


def force_extension() -> None:
    """Force-extension of Gaussian, freely jointed, and worm-like chains."""
    n, b, temp = 100, 1.0, 298.0
    fig, ax = figure(1, 1, width=4.8, height=3.3)
    xs = [i / 400 for i in range(1, 396)]
    gauss = [single_chain.gaussian_force(x * n * b, n, b, temp) * 1e12 for x in xs]
    fjc = [single_chain.fjc_force(x * n * b, n, b, temp) * 1e12 for x in xs]
    wlc = [single_chain.wlc_force(x * n * b, n * b, b / 2, temp) * 1e12 for x in xs]
    ax.semilogy(xs, gauss, ":", color="#555555", lw=1.6, label="Gaussian entropic spring")
    ax.semilogy(xs, fjc, "--", color=COLORS["cobalt"], lw=1.7, label="freely jointed (Langevin)")
    ax.semilogy(xs, wlc, "-", color=COLORS["crimson"], lw=1.8, label="worm-like (Marko–Siggia)")
    kt_b = single_chain.thermal_force_scale(b, temp) * 1e12
    ax.axhline(kt_b, color="#666666", lw=0.9, ls=":")
    ax.text(0.03, kt_b * 1.28, r"$k_B T / b = 4.11$ pN", color="#555555", fontsize=8.2)
    ax.set(
        xlim=(0.0, 1.0),
        ylim=(0.01, 1000.0),
        xlabel=r"fractional extension $x / R_{\mathrm{max}}$",
        ylabel="tensile force $f$ (pN)",
    )
    ax.legend(loc="upper left", fontsize=7.8)
    _save(fig, "force_extension.png")


def rubber_stress_strain() -> None:
    """Uniaxial engineering stress of affine, phantom, Mooney-Rivlin, and finite-extensibility networks."""
    g = 0.5e6
    lams = [1.0 + 0.02 * i for i in range(0, 226)]
    n_kuhn = 30
    c2 = 0.1e6
    c1 = g / 2.0 - c2
    fig, ax = figure(1, 1, width=4.8, height=3.3)
    ax.plot(lams, [rubber.uniaxial_stress(x, g) / 1e6 for x in lams], "--", color=COLORS["cobalt"], lw=1.7, label="affine neo-Hookean")
    ax.plot(
        lams,
        [rubber.mooney_rivlin_stress(x, c1, c2) / 1e6 for x in lams],
        "-.",
        color=COLORS["plum"],
        lw=1.6,
        label=rf"Mooney–Rivlin ($C_2 = {c2 / 1e6:.1f}$ MPa)",
    )
    ax.plot(
        lams,
        [rubber.uniaxial_stress(x, g / 2.0) / 1e6 for x in lams],
        ":",
        color=COLORS["cerulean"],
        lw=1.7,
        label="phantom ($f = 4$)",
    )
    lam_fe = [x for x in lams if x < 0.985 * math.sqrt(n_kuhn)]
    ax.plot(
        lam_fe,
        [rubber.finite_extensibility_stress(x, g, n_kuhn) / 1e6 for x in lam_fe],
        "-",
        color=COLORS["crimson"],
        lw=1.8,
        label=f"3-chain Langevin ($N = {n_kuhn}$)",
    )
    ax.axvline(math.sqrt(n_kuhn), color=COLORS["carmine"], lw=0.9, ls=":")
    ax.text(math.sqrt(n_kuhn) - 0.10, 0.35, r"$\lambda_{\mathrm{max}} = \sqrt{N}$", color=COLORS["carmine"], ha="right", fontsize=8.3)
    ax.set(
        xlim=(1.0, 5.55),
        ylim=(0.0, 6.0),
        xlabel=r"uniaxial stretch ratio $\lambda$",
        ylabel=r"engineering stress $\sigma_{\mathrm{eng}}$ (MPa)",
    )
    ax.legend(loc="upper left", fontsize=7.6)
    _save(fig, "rubber_stress_strain.png")


def viscosity_vs_molar_mass() -> None:
    """Zero-shear melt viscosity: Rouse M^1 below M_c and M^3 vs M^3.4 above M_c."""
    ps = POLYMERS["PS"]
    mc = 2.0 * ps.entanglement_mass
    eta_c = 200.0
    ms = [10.0 ** (3.5 + 0.02 * i) for i in range(151)]
    eta = [dynamics.viscosity_molar_mass_scaling(m, mc, eta_c) for m in ms]
    fig, ax = figure(1, 1, width=4.8, height=3.3)
    ax.loglog(ms, eta, "-", color=COLORS["cobalt"], lw=1.9, label=r"empirical ($M^{1} \to M^{3.4}$)")
    rep = [m for m in ms if m >= mc]
    ax.loglog(
        rep,
        [dynamics.viscosity_molar_mass_scaling(m, mc, eta_c, exponent=3.0) for m in rep],
        "--",
        color=COLORS["crimson"],
        lw=1.6,
        label=r"pure Doi–Edwards reptation ($M^{3}$)",
    )
    ax.axvline(mc, color="#666666", lw=0.9, ls=":")
    ax.text(mc * 1.12, 18.0, rf"$M_c \approx 2 M_e = {mc / 1e3:.1f}$ kg/mol", color="#555555", fontsize=8.0)
    slope_triangle(ax, 5.0e3, 35.0, 1.0, width_decades=0.42, label=r"$M^1$")
    slope_triangle(ax, 2.2e5, 8.0e5, 3.4, width_decades=0.35, above=True, label=r"$M^{3.4}$")
    ax.set(
        xlabel=r"molar mass $M$ (g/mol)",
        ylabel=r"zero-shear viscosity $\eta_0$ (Pa s)",
    )
    ax.legend(loc="upper left", fontsize=7.6)
    _save(fig, "viscosity_vs_molar_mass.png")


def _melt_model(t_ref: float) -> GeneralizedMaxwell:
    ps = POLYMERS["PS"]
    m = 2.0e5
    z = m / ps.entanglement_mass
    n = ps.kuhn_segments(m)
    g_n = dynamics.plateau_modulus(ps.density, ps.entanglement_mass, t_ref)
    tau_d = 1.0
    tau_r = tau_d / (3.0 * z)
    moduli, times = [], []
    for p in range(1, 60, 2):
        moduli.append(g_n * 8.0 / (math.pi**2 * p**2))
        times.append(tau_d / p**2)
    g_chain = ps.density * 1e3 * R_GAS * t_ref / (m * 1e-3)
    for p in range(int(z) + 1, int(n) + 1):
        moduli.append(g_chain)
        times.append(tau_r / (2.0 * p**2))
    return GeneralizedMaxwell(moduli, times)


def master_curve() -> None:
    """Time-temperature superposition master curve using high-contrast Josey (2024) colors."""
    t_g, t_ref = 373.15, 433.15
    c1, c2 = wlf_reference_shift(17.44, 51.6, t_g, t_ref)
    model = _melt_model(t_ref)
    temps = [393.15 + 15.0 * k for k in range(6)]
    cols = palette(len(temps))
    omegas = [10.0 ** (-1.0 + 0.30 * k) for k in range(11)]
    fig, axes = figure(1, 2)
    wm = [10.0 ** (-4.0 + 0.05 * i) for i in range(181)]
    axes[0].loglog(wm, [model.storage_modulus(w) for w in wm], "-", color="#222222", lw=1.2, label=r"$G'$ master")
    axes[0].loglog(wm, [model.loss_modulus(w) for w in wm], "--", color="#555555", lw=1.1, label=r"$G''$ master")
    for col, t in zip(cols, temps):
        a_t = wlf_shift(t, t_ref, c1, c2)
        b_t = vertical_shift(t, t_ref, 1.0, 1.0)
        gp = [model.storage_modulus(w * a_t) / b_t for w in omegas]
        gpp = [model.loss_modulus(w * a_t) / b_t for w in omegas]
        axes[0].loglog([w * a_t for w in omegas], [g * b_t for g in gp], "o", ms=3.8, color=col)
        axes[0].loglog([w * a_t for w in omegas], [g * b_t for g in gpp], "s", ms=3.4, mfc="white", mew=1.0, color=col)
    axes[0].set(
        xlim=(1e-4, 1e5),
        ylim=(1e1, 3e6),
        xlabel=r"reduced frequency $a_T \omega$ (rad/s)",
        ylabel=r"shifted moduli $b_T G',\ b_T G''$ (Pa)",
    )
    axes[0].legend(loc="upper left", fontsize=7.3)
    panel_label(axes[0], "(a)", x=0.86, y=0.20)

    tt = np.linspace(t_g + 12.0, 485.0, 160)
    axes[1].plot(tt - 273.15, [math.log10(wlf_shift(float(t), t_ref, c1, c2)) for t in tt], "-", color=COLORS["cobalt"], lw=1.7, label="WLF law")
    for col, t in zip(cols, temps):
        axes[1].plot(
            t - 273.15,
            math.log10(wlf_shift(t, t_ref, c1, c2)),
            "o",
            color=col,
            mec="#222222",
            mew=0.8,
            ms=5.2,
            label=f"{t - 273.15:.0f} $^\\circ$C",
        )
    axes[1].axhline(0.0, color="#777777", ls=":", lw=0.9)
    axes[1].set(
        xlabel=r"temperature $T$ ($^\circ$C)",
        ylabel=r"horizontal shift $\log_{10} a_T$",
        xlim=(112.0, 212.0),
        ylim=(-3.0, 5.4),
    )
    axes[1].legend(loc="upper right", fontsize=6.7, ncol=2)
    panel_label(axes[1], "(b)", x=0.04, y=0.20)
    _save(fig, "master_curve.png")


def random_walk_vs_saw() -> None:
    """Two-panel cubic-lattice random walk vs pivot self-avoiding walk scaling and projected conformations."""
    from polyphys import simulation

    steps_3d = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)
    rot_ops = []
    for perm in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    mat = np.zeros((3, 3), dtype=np.int64)
                    mat[0, perm[0]], mat[1, perm[1]], mat[2, perm[2]] = sx, sy, sz
                    if not np.all(mat == np.eye(3, dtype=np.int64)):
                        rot_ops.append(mat)
    rot_ops = np.asarray(rot_ops)
    rng = np.random.default_rng(7)

    def pivot_saw(n_steps: int, moves: int):
        conf = np.zeros((n_steps + 1, 3), dtype=np.int64)
        conf[:, 0] = np.arange(n_steps + 1)
        for _ in range(moves):
            k = int(rng.integers(1, n_steps))
            op = rot_ops[int(rng.integers(len(rot_ops)))]
            cand = conf.copy()
            cand[k + 1 :] = conf[k] + (conf[k + 1 :] - conf[k]) @ op.T
            packed = (cand[:, 0] + 4096) * (8192**2) + (cand[:, 1] + 4096) * 8192 + (cand[:, 2] + 4096)
            if np.unique(packed).size == n_steps + 1:
                conf = cand
        return conf

    ns = np.array([16, 32, 64, 128, 256, 512, 1024], dtype=float)
    rw_rms = np.sqrt(ns)
    saw_rms = []
    saw_sample, rw_sample = None, None
    for n_int in ns.astype(int):
        conf = pivot_saw(n_int, max(1500, 5 * n_int))
        r2_samples = []
        for _ in range(120):
            conf = pivot_saw_step(conf, n_int, 40, rng, rot_ops)
            d = conf[-1] - conf[0]
            r2_samples.append(float(d @ d))
        saw_rms.append(math.sqrt(sum(r2_samples) / len(r2_samples)))
        if n_int == 1024:
            saw_sample = conf.astype(float)
            rw_sample = np.vstack([np.zeros((1, 3)), np.cumsum(steps_3d[rng.integers(6, size=n_int)], axis=0)]).astype(float)
    saw_rms_arr = np.asarray(saw_rms)
    nu_fit, amp_fit = simulation.fit_exponent(ns[2:].tolist(), saw_rms_arr[2:].tolist())

    fig, axes = figure(1, 2)
    n_fine = np.geomspace(16.0, 1024.0, 100)
    axes[0].loglog(n_fine, np.sqrt(n_fine), "--", color=COLORS["cobalt"], lw=1.6, label=r"ideal RW ($N^{0.500}$)")
    axes[0].loglog(ns, rw_rms, "o", color=COLORS["cobalt"], mfc="white", mew=1.3, ms=4.8)
    axes[0].loglog(n_fine, amp_fit * (n_fine**nu_fit), "-", color=COLORS["crimson"], lw=1.7, label=rf"pivot SAW ($\hat{{\nu}} = {nu_fit:.3f}$)")
    axes[0].loglog(ns, saw_rms_arr, "s", color=COLORS["crimson"], ms=4.6)
    axes[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    slope_triangle(axes[0], 140.0, 9.5, 0.50, width_decades=0.45, label=r"$N^{1/2}$")
    slope_triangle(axes[0], 200.0, 38.0, 0.588, width_decades=0.38, above=True, label=r"$N^{0.588}$")
    axes[0].set(xlabel=r"step count $N$", ylabel=r"RMS end-to-end size $\langle R^2\rangle^{1/2} / b$", ylim=(3.4, 92.0))
    axes[0].legend(loc="upper left", fontsize=7.4)
    panel_label(axes[0], "(a)", x=0.86, y=0.20)

    saw_xy = saw_sample[:, :2] - saw_sample[:, :2].mean(axis=0)
    rw_xy = rw_sample[:, :2] - rw_sample[:, :2].mean(axis=0)
    axes[1].plot(saw_xy[:, 0], saw_xy[:, 1], "-", color=COLORS["crimson"], lw=0.85, label="SAW ($N = 1024$)")
    axes[1].plot(rw_xy[:, 0], rw_xy[:, 1], "-", color=COLORS["cobalt"], lw=0.85, alpha=0.92, label="ideal RW ($N = 1024$)")
    y_lo = min(float(saw_xy[:, 1].min()), float(rw_xy[:, 1].min()))
    y_hi = max(float(saw_xy[:, 1].max()), float(rw_xy[:, 1].max()))
    span = max(10.0, y_hi - y_lo)
    axes[1].set(xlabel=r"projected $x / b$", ylabel=r"projected $y / b$", ylim=(y_lo - 0.08 * span, y_hi + 0.30 * span))
    axes[1].legend(loc="upper right", fontsize=7.3)
    panel_label(axes[1], "(b)", x=0.04, y=0.94)
    _save(fig, "random_walk_vs_saw.png")


def pivot_saw_step(conf, n_steps: int, moves: int, rng, rot_ops):
    for _ in range(moves):
        k = int(rng.integers(1, n_steps))
        op = rot_ops[int(rng.integers(len(rot_ops)))]
        cand = conf.copy()
        cand[k + 1 :] = conf[k] + (conf[k + 1 :] - conf[k]) @ op.T
        packed = (cand[:, 0] + 4096) * (8192**2) + (cand[:, 1] + 4096) * 8192 + (cand[:, 2] + 4096)
        if np.unique(packed).size == n_steps + 1:
            conf = cand
    return conf


if __name__ == "__main__":
    checks_overview()
    phase_diagram()
    force_extension()
    rubber_stress_strain()
    viscosity_vs_molar_mass()
    master_curve()
    random_walk_vs_saw()
