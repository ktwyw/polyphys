"""PolyPhys Studio - an interactive polymer-physics calculator in your web browser.

Run it with:
    pip install -e ".[apps]"        (or: pip install streamlit matplotlib numpy)
    streamlit run showcase/apps/polyphys_studio.py

Six calculators built on the tested polyphys library, each with live metrics and a chart: chain dimensions,
molar-mass distributions, Flory-Huggins phase behaviour, single-molecule force-extension, linear
viscoelastic models and time-temperature superposition. Move a slider and everything is recomputed;
impossible inputs produce a message instead of a crash. Units: nm, g/mol, K (or degC where stated), Pa.

# requires: streamlit, matplotlib, numpy
"""

import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from polyphys import molar_mass, viz  # noqa: E402
from polyphys.glass_transition import fragility, wlf_log_shift  # noqa: E402
from polyphys.ideal_chain import DNA_PERSISTENCE_LENGTH, dna_contour_length  # noqa: E402
from polyphys.polymers import POLYMERS  # noqa: E402
from polyphys.real_chain import polymer_chain_size, solvent_quality  # noqa: E402
from polyphys.single_chain import (  # noqa: E402
    fjc_extension,
    force_extension_curve,
    gaussian_extension,
    wlc_extension,
)
from polyphys.solutions import (  # noqa: E402
    FloryHuggins,
    binodal,
    critical_point,
    free_energy_of_mixing,
    spinodal_compositions,
)
from polyphys.viscoelasticity import GeneralizedMaxwell, KelvinVoigt, StandardLinearSolid  # noqa: E402

st.set_page_config(page_title="PolyPhys Studio", page_icon="🧶", layout="wide")

PAGES = [
    "Chain dimensions",
    "Molar-mass distribution",
    "Flory–Huggins",
    "Force–extension",
    "Viscoelastic models",
    "Time–temperature superposition",
]
page = st.sidebar.radio("Calculator", PAGES, key="page")
st.sidebar.markdown("---")
st.sidebar.caption("Built with the **polyphys** Python library. Lengths in nm, molar masses in g/mol.")


def show(fig) -> None:
    st.pyplot(fig, clear_figure=True)
    plt.close(fig)


# ---------------------------------------------------------------------------- chain dimensions
if page == "Chain dimensions":
    st.title("How big is a polymer coil?")
    left, right = st.columns([1, 2])
    with left:
        abbr = st.selectbox("Polymer", sorted(POLYMERS), index=sorted(POLYMERS).index("PS"), key="chain_poly")
        poly = POLYMERS[abbr]
        M = st.number_input("Molar mass M [g/mol]", 0.0, 1e8, 1e5, step=1e4, key="chain_M")
        chi = st.slider("Flory parameter chi (solvent quality)", 0.0, 1.0, 0.45, step=0.01, key="chain_chi")
    if M < poly.kuhn_mass:
        st.error(f"M must exceed one Kuhn monomer of {poly.name} ({poly.kuhn_mass:.0f} g/mol) for a chain to exist.")
    else:
        real = polymer_chain_size(poly, M, chi)
        with right:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Kuhn monomers N", f"{poly.kuhn_segments(M):,.0f}")
            c2.metric("Ideal R0", f"{poly.end_to_end_distance(M):.1f} nm", f"Rg = {poly.radius_of_gyration(M):.1f} nm")
            c3.metric("Real-chain size", f"{real.size:.1f} nm", real.regime, delta_color="off")
            c4.metric("Contour length", f"{poly.contour_length(M):,.0f} nm")
            Ms = np.logspace(math.log10(poly.kuhn_mass), 7, 120)
            with viz.style("slides"):
                fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
                ax.loglog(Ms, [poly.end_to_end_distance(m) for m in Ms], color="k", label=r"ideal ($\Theta$)")
                ax.loglog(
                    Ms,
                    [polymer_chain_size(poly, m, chi).size for m in Ms],
                    color=viz.COLORS["vermillion"],
                    label=f"chi = {chi:.2f} ({solvent_quality(chi)})",
                )
                ax.plot(M, real.size, "*", ms=18, color=viz.COLORS["blue"], zorder=5)
                ax.set(xlabel="M [g/mol]", ylabel="end-to-end size R [nm]")
                ax.legend(loc="upper left")
                show(fig)
            st.caption(
                f"{poly.name}: b = {poly.kuhn_length} nm, M_K = {poly.kuhn_mass:.0f} g/mol, C_inf = "
                f"{poly.characteristic_ratio}. Thermal blob: {real.thermal_blob_monomers:.3g} Kuhn monomers."
            )

# ---------------------------------------------------------------------------- molar-mass distribution
elif page == "Molar-mass distribution":
    st.title("Molar-mass distributions and averages")
    left, right = st.columns([1, 2])
    with left:
        kind = st.selectbox(
            "Distribution",
            ["Flory (step growth)", "Poisson (living)", "Schulz-Zimm", "Log-normal"],
            key="mmd_kind",
        )
        m0 = st.number_input("Repeat-unit mass [g/mol]", 1.0, 10000.0, 104.15, key="mmd_m0")
        try:
            if kind.startswith("Flory"):
                p = st.slider("Extent of reaction p", 0.5, 1.0, 0.99, step=0.001, format="%.3f", key="mmd_p")
                dist = molar_mass.flory(p, m0)
            elif kind.startswith("Poisson"):
                nu = st.slider("Monomers per initiator", 1, 2000, 200, key="mmd_nu")
                dist = molar_mass.poisson(nu, m0)
            elif kind == "Schulz-Zimm":
                mn = st.number_input("Mn [g/mol]", 0.0, 1e7, 5e4, key="mmd_mn")
                k = st.slider("Shape k (D = 1 + 1/k)", 0.0, 20.0, 2.0, key="mmd_k")
                dist = molar_mass.schulz_zimm(mn, k)
            else:
                mw = st.number_input("Mw [g/mol]", 0.0, 1e7, 1e5, key="mmd_mw")
                d = st.slider("Dispersity D", 1.0, 5.0, 2.0, key="mmd_d")
                dist = molar_mass.log_normal(mw, d)
        except ValueError as exc:
            dist = None
            st.error(f"Invalid input: {exc}")
    if dist is not None:
        with right:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Mn", f"{dist.Mn:,.0f} g/mol")
            c2.metric("Mw", f"{dist.Mw:,.0f} g/mol")
            c3.metric("Mz", f"{dist.Mz:,.0f} g/mol")
            c4.metric("Dispersity Mw/Mn", f"{dist.dispersity:.3f}")
            with viz.style("slides"):
                fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
                if len(dist.molar_masses) > 1:
                    viz.distribution_chart(ax, dist)
                    for val, name in ((dist.Mn, "$M_n$"), (dist.Mw, "$M_w$")):
                        ax.axvline(val, ls=":", color="0.4")
                        ax.text(val, ax.get_ylim()[1] * 0.95, " " + name, va="top")
                else:
                    ax.text(0.5, 0.5, "monodisperse", ha="center", transform=ax.transAxes)
                show(fig)
            st.caption("Step growth gives D -> 2; living polymerisation gives D = 1 + 1/X_n, nearly monodisperse.")

# ---------------------------------------------------------------------------- Flory-Huggins
elif page == "Flory–Huggins":
    st.title("Flory–Huggins solution: will it phase separate?")
    left, right = st.columns([1, 2])
    with left:
        N = st.number_input("Chain length N (lattice sites per chain)", 1.0, 1e5, 100.0, key="fh_N")
        chi = st.slider("Interaction parameter chi", 0.0, 1.5, 0.65, step=0.005, format="%.3f", key="fh_chi")
        phi = st.slider("Overall polymer volume fraction phi", 0.0, 1.0, 0.1, step=0.005, format="%.3f", key="fh_phi")
    try:  # the dilute branch underflows double precision for very long chains far above chi_c
        b = binodal(N, chi)
        _ = binodal(N, max(1.6 * critical_point(N)[1], 1.1 * chi))  # top of the phase-diagram chart
        solvable = True
    except (ValueError, RuntimeError):
        b, solvable = None, False
    if not 0.0 < phi < 1.0:
        st.error("phi must lie strictly between 0 and 1 (pure components do not mix with anything).")
    elif not solvable:
        st.error(
            "The dilute coexisting phase is below 1e-300: practically pure solvent, beyond the numerical range. "
            "Reduce N or chi."
        )
    else:
        fh = FloryHuggins(N, chi)
        phi_c, chi_c = critical_point(N)
        two_phase = b is not None and b[0] < phi < b[1]
        with right:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Critical chi_c", f"{chi_c:.4f}")
            c2.metric("Critical phi_c", f"{phi_c:.4f}")
            c3.metric("State", "two phases" if two_phase else "one phase")
            if two_phase:
                lo, hi, w_lo, w_hi = fh.phase_fractions(phi)
                c4.metric("Coexisting phases", f"{lo:.3g} / {hi:.3f}", f"{w_hi:.0%} concentrated", delta_color="off")
            else:
                c4.metric("Free energy", f"{free_energy_of_mixing(phi, N, chi):.4f} kT/site")
            phis = np.linspace(1e-4, 0.999, 500)
            with viz.style("slides"):
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
                f = np.array([free_energy_of_mixing(p, N, chi) for p in phis])
                if b:  # subtract the common tangent so the double well is visible
                    slope = (free_energy_of_mixing(b[1], N, chi) - free_energy_of_mixing(b[0], N, chi)) / (b[1] - b[0])
                    base = free_energy_of_mixing(b[0], N, chi) + slope * (phis - b[0])
                    ax1.plot(phis, f - base, color=viz.COLORS["blue"])
                    ax1.axhline(0, ls=":", color=viz.COLORS["vermillion"])
                    ax1.plot(b, [0, 0], "o", color=viz.COLORS["vermillion"])
                    ax1.set_ylabel(r"$\Delta F_{mix}$ − common tangent [kT]")
                else:
                    ax1.plot(phis, f, color=viz.COLORS["blue"])
                    ax1.set_ylabel(r"$\Delta F_{mix}/kT$ per site")
                ax1.axvline(phi, color="0.5", lw=0.8)
                ax1.set(xlabel=r"$\phi$", xlim=(0, 1))
                viz.phase_diagram_chart(ax2, N=N, chi_max=max(1.6 * chi_c, chi * 1.1))
                ax2.plot(phi, chi, "*", ms=16, color="k", zorder=6)
                show(fig)
            sp = spinodal_compositions(N, chi)
            st.caption(
                f"Spinodal: {sp[0]:.3g} - {sp[1]:.3f}. Inside the spinodal the solution separates spontaneously."
                if sp
                else "chi is below chi_c: the solution is stable at every composition."
            )

# ---------------------------------------------------------------------------- force-extension
elif page == "Force–extension":
    st.title("Pulling on a single molecule")
    left, right = st.columns([1, 2])
    with left:
        L = st.number_input("Contour length L [nm]", 0.0, 1e6, float(round(dna_contour_length(48502))), key="fe_L")
        lp = st.number_input("Persistence length l_p [nm]", 0.0, 1e4, DNA_PERSISTENCE_LENGTH, key="fe_lp")
        T = st.slider("Temperature [K]", 250, 400, 298, key="fe_T")
        f_pn = st.slider("Applied force [pN]", 0.0, 80.0, 1.0, step=0.01, key="fe_f")
        st.caption("Defaults: lambda-phage DNA, 48.5 kbp.")
    if L <= 0 or lp <= 0:
        st.error("The contour length and persistence length must both be positive.")
    else:
        b, n_k = 2 * lp, L / (2 * lp)
        f = f_pn * 1e-12
        x_wlc = wlc_extension(f, L, lp, T) / L
        x_fjc = fjc_extension(f, n_k, b, T) / L if f > 0 else 0.0
        x_gauss = gaussian_extension(f, n_k, b, T) / L
        with right:
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("WLC x/L", f"{x_wlc:.3f}", f"{x_wlc * L / 1e3:.2f} µm", delta_color="off")
            c2.metric("FJC x/L", f"{x_fjc:.3f}")
            c3.metric("Gaussian x/L", f"{x_gauss:.3f}" if x_gauss <= 1 else "> 1 (unphysical)")
            c4.metric("kT / l_p", f"{1.380649e-23 * T / (lp * 1e-9) * 1e12:.3f} pN")
            with viz.style("slides"):
                fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
                for model, args, ls, name in (
                    ("gaussian", (n_k, b), "-.", "Gaussian"),
                    ("fjc", (n_k, b), "--", "freely jointed"),
                    ("wlc", (L, lp), "-", "worm-like"),
                ):
                    xs, fs = zip(*force_extension_curve(model, *args, T, n_points=200))
                    ax.semilogy(xs, fs, ls, label=name)
                if f_pn > 0:
                    ax.plot(x_wlc, f_pn, "*", ms=18, color="k", zorder=5)
                ax.set(xlabel="x / L", ylabel="force [pN]", xlim=(0, 1), ylim=(1e-3, 120))
                ax.legend(loc="upper left")
                show(fig)
            if f_pn > 60 and lp > 40:
                st.warning("Real double-stranded DNA overstretches near 65 pN; the WLC no longer applies.")

# ---------------------------------------------------------------------------- viscoelastic models
elif page == "Viscoelastic models":
    st.title("Linear viscoelastic models")
    left, right = st.columns([1, 2])
    with left:
        kind = st.selectbox(
            "Model", ["Maxwell", "Two-mode Maxwell", "Kelvin–Voigt", "Standard linear solid"], key="ve_kind"
        )
        G = st.number_input("Modulus G [Pa]", 0.0, 1e10, 1e5, key="ve_G")
        tau = st.number_input("Time constant tau [s]", 0.0, 1e6, 1.0, key="ve_tau")
        if kind == "Two-mode Maxwell":
            g2 = st.slider("Second mode: G2 / G", 0.0, 2.0, 0.2, key="ve_g2")
            t2 = st.slider("Second mode: tau2 / tau", 0.001, 1000.0, 100.0, key="ve_t2")
        if kind == "Standard linear solid":
            ge = st.slider("Equilibrium modulus G_e / G", 0.0, 2.0, 0.1, key="ve_ge")
    if G <= 0 or tau <= 0:
        st.error("The modulus and the time constant must both be positive.")
    else:
        if kind == "Maxwell":
            model = GeneralizedMaxwell([G], [tau])
        elif kind == "Two-mode Maxwell":
            model = GeneralizedMaxwell([G, g2 * G], [tau, t2 * tau])
        elif kind == "Kelvin–Voigt":
            model = KelvinVoigt(G, G * tau)
        else:
            model = StandardLinearSolid(ge * G, G, tau)
        ws = np.logspace(-3, 3, 200) / tau
        with right:
            c1, c2, c3 = st.columns(3)
            if isinstance(model, GeneralizedMaxwell):
                wc = model.crossover_frequency()
                c1.metric("Zero-shear viscosity", f"{model.zero_shear_viscosity:.3g} Pa s")
                c2.metric("G' = G'' at", f"{wc:.3g} rad/s" if wc else "no crossover")
                c3.metric("Terminal time", f"{model.terminal_time:.3g} s")
            elif isinstance(model, KelvinVoigt):
                c1.metric("Viscosity", f"{model.eta:.3g} Pa s")
                c2.metric("Retardation time", f"{model.retardation_time:.3g} s")
                c3.metric("Equilibrium compliance", f"{1 / G:.3g} 1/Pa")
            else:
                c1.metric("Relaxed modulus", f"{model.G_e:.3g} Pa")
                c2.metric("Unrelaxed modulus", f"{model.G_e + model.G_1:.3g} Pa")
                ret_txt = (
                    "∞ (Maxwell limit)" if math.isinf(model.retardation_time) else f"{model.retardation_time:.3g} s"
                )
                c3.metric("Retardation time", ret_txt)
            with viz.style("slides"):
                fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.2), constrained_layout=True)
                viz.dynamic_moduli_chart(ax1, model, list(ws))
                ts = np.logspace(-3, 3, 200) * tau
                if isinstance(model, KelvinVoigt):
                    ax2.semilogx(ts, [model.creep_compliance(t) * G for t in ts], color=viz.COLORS["green"])
                    ax2.set(xlabel="t [s]", ylabel=r"creep compliance $J(t)\,G$")
                else:
                    ax2.loglog(ts, [max(model.relaxation_modulus(t), 1e-6 * G) for t in ts], color=viz.COLORS["green"])
                    ax2.set(xlabel="t [s]", ylabel="G(t) [Pa]", ylim=(1e-3 * G, None))
                show(fig)

# ---------------------------------------------------------------------------- time-temperature superposition
elif page == "Time–temperature superposition":
    st.title("Time–temperature superposition (WLF)")
    left, right = st.columns([1, 2])
    with left:
        tg = st.number_input("Glass transition T_g [°C]", -150.0, 400.0, 100.0, key="tts_Tg")
        c1_g = st.number_input("C1 (at T_g)", 1.0, 50.0, 17.44, key="tts_C1")
        c2_g = st.number_input("C2 (at T_g) [K]", 1.0, 300.0, 51.6, key="tts_C2")
        t_c = st.slider("Temperature T [°C]", -150.0, 400.0, 140.0, key="tts_T")
        tau_g = st.number_input("Relaxation time at T_g [s]", 1e-3, 1e6, 100.0, key="tts_tau")
    t_inf = tg - c2_g
    if t_c <= t_inf:
        st.error(
            f"T = {t_c:.0f} °C is at or below the WLF divergence T_g - C2 = {t_inf:.0f} °C: "
            "the WLF equation does not apply there (the material is a glass)."
        )
    else:
        log_a = wlf_log_shift(t_c + 273.15, tg + 273.15, c1_g, c2_g)
        with right:
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("log10 a_T", f"{log_a:.2f}")
            m2.metric("Relaxation time at T", f"{tau_g * 10**log_a:.3g} s")
            m3.metric("Fragility m", f"{fragility(tg + 273.15, c1_g, c2_g):.0f}")
            m4.metric("T - T_g", f"{t_c - tg:.0f} K")
            if t_c < tg:
                st.warning("Below T_g the material falls out of equilibrium; WLF shifts are extrapolations.")
            temps = np.linspace(min(t_c, max(t_inf + 5, tg - 20)), max(t_c, tg + 150), 200)
            with viz.style("slides"):
                fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
                ax.plot(temps, [wlf_log_shift(t + 273.15, tg + 273.15, c1_g, c2_g) for t in temps])
                ax.plot(t_c, log_a, "*", ms=18, color=viz.COLORS["vermillion"], zorder=5)
                ax.axvline(tg, ls=":", color="0.5")
                ax.set(xlabel="T [°C]", ylabel=r"$\log_{10} a_T$ (ref. $T_g$)")
                show(fig)
            st.caption(
                "Every 10 K above T_g speeds relaxation by orders of magnitude; far above T_g it becomes Arrhenius-like."
            )
