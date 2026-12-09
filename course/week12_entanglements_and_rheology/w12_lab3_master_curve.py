"""Elementary Polymer Physics - Week 12 - Lab Assignment #3: time-temperature superposition of DMA frequency sweeps.

A polystyrene melt (M_w ~ 210 kg/mol, M_w/M_n ~ 1.1) was measured in a parallel-plate rheometer (strain 1 %)
from 0.1 to 100 rad/s at seven temperatures between 130 and 190 degC. The data below are *illustrative*
(tube-model spectrum + 2 % noise). Your tasks, reproduced by this script:
  1. reduce the moduli vertically with b_T = rho_ref T_ref / (rho T);
  2. find the horizontal shift factors a_T by overlapping neighbouring isotherms (G' and G'' together);
  3. fit the WLF equation to log a_T(T) and compare C_1, C_2 with literature values for PS;
  4. build the master curve at T_ref = 160 degC and read off w_c, G_N^0, M_e and eta_0.
Saves lab3_master_curve.png. Replace the generated data with your own measurements (same layout).
Reading: R&C Sections 7.8 and 8.6; Ferry "Viscoelastic Properties of Polymers" Ch. 11; Dealy & Plazek, Rheol. Bull. 78, 16 (2009).

# requires: numpy, matplotlib
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from polyphys import viz
from polyphys.constants import N_A, R_GAS, kT
from polyphys.dynamics import EntangledMelt, entanglement_mass_from_plateau
from polyphys.glass_transition import fit_wlf, wlf_log_shift, wlf_reference_shift
from polyphys.polymers import POLYMERS
from polyphys.solvers import minimize_scalar
from polyphys.viscoelasticity import GeneralizedMaxwell, vertical_shift

ps = POLYMERS["PS"]
T_REF = 433.15  # 160 degC
TEMPS = [403.15, 413.15, 423.15, 433.15, 443.15, 453.15, 463.15]  # 130 ... 190 degC
OMEGA = np.logspace(-1, 2, 13)  # rad/s, 4 points per decade


def density(T: float) -> float:
    return ps.density * (1 - 6e-4 * (T - 413.15))  # g/cm^3, melt thermal expansion


# ------------------------------------------------------------------ illustrative "measurements"
def spectrum_at_tref() -> GeneralizedMaxwell:
    """Tube-model spectrum (reptation + Rouse modes inside the tube) of a 3-component PS blend at T_ref."""
    c1_true, c2_true = wlf_reference_shift(13.7, 50.0, ps.Tg, 413.15)  # PS constants, moved to 140 degC
    zeta = 1e-6 * 10 ** wlf_log_shift(T_REF, 413.15, c1_true, c2_true)  # Kuhn friction at 160 degC [kg/s]
    moduli, times = [], []
    for M, w in [(1.3e5, 0.3), (2.0e5, 0.4), (3.0e5, 0.3)]:
        m = EntangledMelt(ps, M, T_REF, zeta)
        nu_kt = density(T_REF) * 1e3 * N_A / (M * 1e-3) * kT(T_REF)
        for p in range(1, 100, 2):  # Doi-Edwards reptation modes
            if m.tau_rep / p**2 < m.tau_e:
                break
            moduli.append(w * m.plateau_modulus * 8 / (math.pi**2 * p**2))
            times.append(m.tau_rep / p**2)
        for p in range(max(1, round(m.Z)), int(m.N) + 1):  # Rouse modes faster than tau_e
            moduli.append(w * nu_kt)
            times.append(m.tau_R / (2 * p**2))
    return GeneralizedMaxwell(moduli, times)


def make_data(rng) -> dict[float, tuple[np.ndarray, np.ndarray]]:
    c1, c2 = wlf_reference_shift(13.7, 50.0, ps.Tg, T_REF)
    model = spectrum_at_tref()
    data = {}
    for T in TEMPS:
        a_t = 10 ** wlf_log_shift(T, T_REF, c1, c2)
        b_t = vertical_shift(T, T_REF, density(T), density(T_REF))
        gp = np.array([model.storage_modulus(w * a_t) for w in OMEGA]) / b_t
        gpp = np.array([model.loss_modulus(w * a_t) for w in OMEGA]) / b_t
        data[T] = (
            gp * (1 + 0.02 * rng.standard_normal(len(OMEGA))),
            gpp * (1 + 0.02 * rng.standard_normal(len(OMEGA))),
        )
    return data


data = make_data(np.random.default_rng(2026))
print(f"Lab 3 - PS frequency sweeps, {len(TEMPS)} isotherms x {len(OMEGA)} frequencies (illustrative data)")
header = ("T [degC]", "G' at 0.1 [Pa]", "G'' at 0.1 [Pa]", "G' at 100 [Pa]", "G'' at 100 [Pa]")
print(f"{header[0]:>9} {header[1]:>15} {header[2]:>16} {header[3]:>15} {header[4]:>16}")
for T in TEMPS:
    gp, gpp = data[T]
    print(f"{T - 273.15:>9.0f} {gp[0]:>15.4g} {gpp[0]:>16.4g} {gp[-1]:>15.4g} {gpp[-1]:>16.4g}")

# ------------------------------------------------------------------ 1. vertical reduction
reduced = {}
for T in TEMPS:
    b_t = vertical_shift(T, T_REF, density(T), density(T_REF))
    reduced[T] = (np.log10(OMEGA), np.log10(data[T][0] * b_t), np.log10(data[T][1] * b_t))


# ------------------------------------------------------------------ 2. horizontal shifts by overlap
def mismatch(log_a: float, moving, fixed, log_a_fixed: float) -> float:
    """Mean squared distance (log G' and log G'') between a shifted isotherm and its already-shifted neighbour."""
    x_m, gp_m, gpp_m = moving
    x_f, gp_f, gpp_f = fixed
    x = x_m + log_a
    xf = x_f + log_a_fixed
    inside = (x >= xf.min()) & (x <= xf.max())
    if inside.sum() < 3:
        return 1e3  # not enough overlap
    d1 = gp_m[inside] - np.interp(x[inside], xf, gp_f)
    d2 = gpp_m[inside] - np.interp(x[inside], xf, gpp_f)
    return float(np.mean(d1**2 + d2**2))


log_a = {T_REF: 0.0}
order = sorted(TEMPS, key=lambda t: abs(t - T_REF))
for T in order[1:]:
    neighbour = min(log_a, key=lambda t: abs(t - T))  # closest isotherm already on the master curve
    f = lambda s, T=T, nb=neighbour: mismatch(s, reduced[T], reduced[nb], log_a[nb])  # noqa: E731
    grid = np.arange(-6.0, 6.0, 0.02)
    s0 = grid[np.argmin([f(s) for s in grid])]
    log_a[T] = minimize_scalar(f, s0 - 0.05, s0 + 0.05)

c1_lit, c2_lit = wlf_reference_shift(13.7, 50.0, ps.Tg, T_REF)
temps = sorted(log_a)
C1, C2 = fit_wlf(temps, [log_a[t] for t in temps], T_REF)
print(f"\nShift factors at T_ref = {T_REF - 273.15:.0f} degC:")
print(f"{'T [degC]':>9} {'b_T':>6} {'log a_T (overlap)':>18} {'log a_T (WLF fit)':>18} {'log a_T (PS lit.)':>18}")
for T in temps:
    print(
        f"{T - 273.15:>9.0f} {vertical_shift(T, T_REF, density(T), density(T_REF)):>6.3f} {log_a[T]:>18.3f}"
        f" {wlf_log_shift(T, T_REF, C1, C2):>18.3f} {wlf_log_shift(T, T_REF, c1_lit, c2_lit):>18.3f}"
    )
print(
    f"WLF fit: C_1 = {C1:.2f}, C_2 = {C2:.1f} K   (PS literature at 160 degC: C_1 = {c1_lit:.2f}, C_2 = {c2_lit:.1f} K)"
)
print(
    f"Vogel temperature T_inf = T_ref - C_2 = {T_REF - C2 - 273.15:.0f} degC; T_g ~ T_inf + 50 K = {T_REF - C2 + 50 - 273.15:.0f} degC (PS: 100 degC)"
)
e_a = math.log(10) * R_GAS * C1 * T_REF**2 / C2 / 1e3  # from d(log a_T)/d(1/T) at T = T_ref
print(f"Apparent activation energy at T_ref: E_a = 2.303 R C_1 T_ref^2 / C_2 = {e_a:.0f} kJ/mol")

# ------------------------------------------------------------------ 4. master-curve analysis
x_all = np.concatenate([reduced[T][0] + log_a[T] for T in temps])
order_x = np.argsort(x_all)
w_master = 10 ** x_all[order_x]
gp_master = 10 ** np.concatenate([reduced[T][1] for T in temps])[order_x]
gpp_master = 10 ** np.concatenate([reduced[T][2] for T in temps])[order_x]
tan_d = gpp_master / gp_master
sign = np.sign(gp_master - gpp_master)
crossings = np.flatnonzero((sign[:-1] <= 0) & (sign[1:] > 0))
i_c = int(crossings[0]) + 1 if len(crossings) else int(np.argmax(sign > 0))  # first crossing where G' > G''
w_c = 10 ** np.interp(
    0.0, [math.log10(tan_d[i_c]), math.log10(tan_d[i_c - 1])], [x_all[order_x][i_c], x_all[order_x][i_c - 1]]
)
i_min = int(np.argmin(tan_d))
G_N = gp_master[i_min]
eta0 = float(np.mean((gpp_master / w_master)[:4]))
Me = entanglement_mass_from_plateau(density(T_REF), G_N, T_REF)
print(
    f"\nMaster curve at {T_REF - 273.15:.0f} degC spans w a_T = {w_master[0]:.1e} ... {w_master[-1]:.1e} rad/s ({math.log10(w_master[-1] / w_master[0]):.1f} decades)"
)
print(f"  terminal crossover          w_c = {w_c:.2f} rad/s  (longest relaxation time ~ 1/w_c = {1 / w_c:.1f} s)")
print(
    f"  plateau modulus (min tan d) G_N^0 = {G_N / 1e6:.3f} MPa at w a_T = {w_master[i_min]:.0f} rad/s (tan d = {tan_d[i_min]:.2f})"
)
print(
    f"  entanglement molar mass     M_e = (4/5) rho R T / G_N^0 = {Me:,.0f} g/mol  (database {ps.entanglement_mass:,.0f}; see w12_01 for the 4/5)"
)
print(f"  zero-shear viscosity        eta_0 ~ G''/w at the lowest frequencies = {eta0:.3g} Pa s")
print("\nDiscussion points: Why must b_T be applied before shifting? Why does the plateau make horizontal shifting")
print("ambiguous if only G' is used? Where would time-temperature superposition fail (near T_g, for blends with two")
print("components of different T_g, for semicrystalline polymers)?")

# ------------------------------------------------------------------ figure
with viz.style("paper"):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6))
    cmap = plt.get_cmap("viridis")
    for T in TEMPS:
        c = cmap((T - TEMPS[0]) / (TEMPS[-1] - TEMPS[0]))
        axes[0].loglog(OMEGA, data[T][0], "o-", ms=2, color=c, label=f"{T - 273.15:.0f}")
        axes[0].loglog(OMEGA, data[T][1], "s--", ms=2, color=c)
    axes[0].set(xlabel=r"$\omega$ [rad/s]", ylabel=r"$G'$ (o), $G''$ (s) [Pa]", title="raw isotherms")
    axes[0].legend(title="T [degC]", fontsize=5, title_fontsize=5, ncol=2)
    isotherms_gp = [(T, list(OMEGA), list(10 ** reduced[T][1])) for T in temps]
    viz.master_curve_chart(
        axes[1], isotherms_gp, [10 ** log_a[T] for T in temps], T_REF, ylabel=r"$b_T G'$, $b_T G''$ [Pa]"
    )
    for T in temps:
        axes[1].loglog(OMEGA * 10 ** log_a[T], 10 ** reduced[T][2], "s", ms=1.5, color="grey", alpha=0.6)
    axes[1].axvline(w_c, color="k", lw=0.5, ls=":")
    axes[1].axhline(G_N, color="k", lw=0.5, ls=":")
    axes[1].set_title("master curve (G'' grey)")
    axes[1].legend(fontsize=4, ncol=2)
    tt = np.linspace(TEMPS[0] - 5, TEMPS[-1] + 5, 100)
    axes[2].plot([t - 273.15 for t in temps], [log_a[t] for t in temps], "o", label="overlap")
    axes[2].plot(
        tt - 273.15, [wlf_log_shift(t, T_REF, C1, C2) for t in tt], "-", label=f"WLF $C_1$={C1:.2f}, $C_2$={C2:.0f} K"
    )
    axes[2].set(xlabel="T [degC]", ylabel=r"$\log_{10} a_T$", title="shift factors")
    axes[2].legend(fontsize=5)
    viz.label_panels(axes, x=-0.2)
    fig.tight_layout()
    fig.savefig("lab3_master_curve.png", dpi=150)
print("Saved lab3_master_curve.png")
