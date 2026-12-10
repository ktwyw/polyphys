# %% [markdown]
# # 06 · Worked Solutions: Dilute and Semidilute Solutions
#
# **Companion lesson:** [06_dilute_semidilute_characterization.ipynb](../../notebooks/part2_solutions_blends/06_dilute_semidilute_characterization.ipynb)
#
# ## 1. Verify: Ubbelohde Huggins–Kraemer double extrapolation and $k_H + k_K = 1/2$
#
# **Mathematical Strategy:** From $\eta_r(c) = 1 + [\eta]c + k_H [\eta]^2 c^2 + O(c^3)$, expanding $\ln\eta_r / c = [\eta] + (k_H - \frac{1}{2})[\eta]^2 c + O(c^2)$ shows that exact Kraemer slope $-k_K [\eta]^2$ satisfies $k_K = \frac{1}{2} - k_H$, so $k_H + k_K = \frac{1}{2}$ in the dilute limit $c[\eta] \to 0$. Because higher-order $O(c^2)$ terms in $\eta_{\mathrm{sp}}/c$ and $\ln\eta_r / c$ have opposite signs near $k_H \approx 0.36$, averaging the Huggins and Kraemer ordinate intercepts via `intrinsic_viscosity_double_extrapolation` cancels leading finite-concentration curvature.

# %%
import math
from polyphys import characterization, scattering
from polyphys.polymers import MARK_HOUWINK

mh_ps = MARK_HOUWINK[("PS", "toluene")]
M_visc = 1.80e5
eta_true = mh_ps.intrinsic_viscosity(M_visc)  # mL/g
kH_true = 0.36

c_visc = np.linspace(0.5e-3, 4.0e-3, 6)  # g/mL
u_visc = eta_true * c_visc
assert float(np.max(u_visc)) < 0.30
eta_r_series = 1.0 + u_visc + kH_true * (u_visc**2) + (u_visc**3) / 6.0

eta_h, kH_fit = characterization.fit_huggins(c_visc.tolist(), eta_r_series.tolist())
eta_k, kK_fit = characterization.fit_kraemer(c_visc.tolist(), eta_r_series.tolist())
eta_avg = characterization.intrinsic_viscosity_double_extrapolation(c_visc.tolist(), eta_r_series.tolist())

# Verify tighter dilute window c in [0.1, 0.8] mg/mL converges k_H + k_K -> 0.500
c_dil = np.linspace(0.1e-3, 0.8e-3, 6)
u_dil = eta_true * c_dil
eta_r_dil = 1.0 + u_dil + kH_true * (u_dil**2) + (u_dil**3) / 6.0
_, kH_dil = characterization.fit_huggins(c_dil.tolist(), eta_r_dil.tolist())
_, kK_dil = characterization.fit_kraemer(c_dil.tolist(), eta_r_dil.tolist())

assert abs(eta_avg / eta_true - 1.0) < 3.0e-3
assert abs((kH_fit + kK_fit) - 0.5) < 0.03
assert abs((kH_dil + kK_dil) - 0.5) < 3.0e-3
print(
    f"True [eta] = {eta_true:.2f} mL/g | Huggins = {eta_h:.2f}, Kraemer = {eta_k:.2f}, double-extrap = {eta_avg:.2f} mL/g | "
    f"k_H + k_K (standard window) = {kH_fit + kK_fit:.4f}, (ultra-dilute window) = {kH_dil + kK_dil:.4f}"
)

# %% [markdown]
# ## 2. Diagnose: Small-$q$ Debye cancellation and high-$q R_g$ Zimm curvature bias
#
# **Mathematical Strategy:** At $x = q^2 R_g^2 = 10^{-10}$, `np.exp(-x) - 1.0 + x` evaluates to `0.0` in IEEE-754 arithmetic because $x^2 / 2 = 5 \times 10^{-21} \ll \epsilon_{\mathrm{mach}}$, returning $0$ instead of $1$. At the opposite extreme of large coils with $R_g = 95\ \mathrm{nm}$, $P_{\mathrm{Debye}}(x)^{-1} = 1 + x/3 + x^2/36 + \cdots$ bends upward across $q R_g \in [0.55, 2.55]$, causing ordinary linear $q^2$ Zimm fitting over $25^{\circ}\text{--}130^{\circ}$ to overestimate $R_g$ by more than $20\%$, whereas restricting angles to $10^{\circ}\text{--}25^{\circ}$ where $q R_g < 0.60$ restores $R_g$ within $2.0\%$.

# %%
x_tiny = 1.0e-10
debye_naive = 2.0 * (math.exp(-x_tiny) - 1.0 + x_tiny) / (x_tiny**2)
debye_safe = scattering.debye(x_tiny)
assert abs(debye_naive - 1.0) > 0.99
assert np.isclose(debye_safe, 1.0 - x_tiny / 3.0, rtol=1.0e-13)

lam_nm, n_tol = 632.8, 1.496
Mw_big, Rg_big, A2_big = 1.8e6, 95.0, 3.0e-4
c_z = [0.3e-3, 0.6e-3, 0.9e-3, 1.2e-3]
ang_wide = [25.0, 40.0, 55.0, 70.0, 85.0, 100.0, 115.0, 130.0]
ang_low = [10.0, 13.0, 16.0, 19.0, 22.0, 25.0]


def make_clean_zimm(angles_list):
    rows = []
    for cv in c_z:
        row = []
        for av in angles_list:
            qv = characterization.scattering_vector(av, lam_nm, n_tol)
            row.append(1.0 / (Mw_big * scattering.debye((qv * Rg_big) ** 2)) + 2.0 * A2_big * cv)
        rows.append(row)
    return rows


_, rg_wide, _ = characterization.fit_zimm(c_z, ang_wide, make_clean_zimm(ang_wide), lam_nm, n_tol)
_, rg_low, _ = characterization.fit_zimm(c_z, ang_low, make_clean_zimm(ang_low), lam_nm, n_tol)
bias_wide = rg_wide / Rg_big - 1.0
bias_low = rg_low / Rg_big - 1.0
assert bias_wide > 0.08
assert abs(bias_low) < 0.020
print(
    f"Debye(1e-10): naive = {debye_naive:.3f} vs series-guarded = {debye_safe:.12f} | "
    f"Zimm Rg recovery (true 95.0 nm): wide angles 25-130 deg = {rg_wide:.2f} nm ({100.0 * bias_wide:+.1f}%), "
    f"low angles 10-25 deg = {rg_low:.2f} nm ({100.0 * bias_low:+.2f}%)"
)

# %% [markdown]
# ## 3. Extend: Architectural fingerprinting via Kratky plots $(q R_g)^2 P(q)$
#
# **Mathematical Strategy:** Matching $R_g = 20.0\ \mathrm{nm}$ across a Gaussian coil, a thin rod of length $L = \sqrt{12} R_g$, and a homogeneous sphere of radius $R = \sqrt{5/3} R_g$ enforces identical low-$q$ Guinier expansion $P(q) = 1 - \frac{1}{3}(q R_g)^2 + O(q^4)$, so all three Kratky curves start as $(q R_g)^2 [1 - \frac{1}{3}(q R_g)^2]$. For $q R_g \gg 1$, however, fractal dimension separates the three architectures: the Gaussian coil with $P \sim 2/(q R_g)^2$ plateaus at $(q R_g)^2 P(q) \to 2$, the 1D rigid rod with $P \sim \pi / (q L)$ rises linearly as $(\pi / \sqrt{12}) q R_g$, and the compact 3D sphere with $P \propto q^{-4}$ Porod envelope peaks near $q R_g \approx \sqrt{3}$ before decaying with damped $(q R_g)^{-2}$ oscillations.

# %%
Rg_arch = 20.0
L_rod = math.sqrt(12.0) * Rg_arch
R_sph = math.sqrt(5.0 / 3.0) * Rg_arch
assert np.isclose(scattering.rod_radius_of_gyration(L_rod), Rg_arch, rtol=1.0e-12)
assert np.isclose(scattering.sphere_radius_of_gyration(R_sph), Rg_arch, rtol=1.0e-12)

u_qrg = np.linspace(0.05, 10.0, 260)
q_arch = u_qrg / Rg_arch

kratky_coil = np.array([scattering.kratky(float(qv), Rg_arch) for qv in q_arch])
kratky_rod = np.array([(float(uv) ** 2) * scattering.rod_form_factor(float(qv), L_rod) for uv, qv in zip(u_qrg, q_arch)])
kratky_sph = np.array(
    [(float(uv) ** 2) * scattering.sphere_form_factor(float(qv), R_sph) for uv, qv in zip(u_qrg, q_arch)]
)

# Verify universal Guinier overlap at q R_g = 0.05 and distinct high-q asymptotic regimes
guinier_0 = (0.05**2) * (1.0 - (0.05**2) / 3.0)
assert np.allclose([kratky_coil[0], kratky_rod[0], kratky_sph[0]], guinier_0, rtol=5.0e-4)
assert 1.96 < kratky_coil[-1] < 2.0
assert kratky_rod[-1] > 8.0 and kratky_sph[-1] < 0.25
print(
    f"At q Rg = 0.05: Kratky [coil, rod, sphere] = [{kratky_coil[0]:.6f}, {kratky_rod[0]:.6f}, {kratky_sph[0]:.6f}] | "
    f"At q Rg = 10.0: Kratky [coil, rod, sphere] = [{kratky_coil[-1]:.3f}, {kratky_rod[-1]:.3f}, {kratky_sph[-1]:.3f}]"
)

c_line = np.linspace(0.0, 4.3e-3, 60)
fig, axes = figure(1, 2)

axes[0].plot(1.0e3 * c_visc, (eta_r_series - 1.0) / c_visc, "o", color=COLORS["cobalt"], ms=4.8, label=r"Huggins $\eta_{\mathrm{sp}} / c$")
axes[0].plot(1.0e3 * c_line, eta_h + kH_fit * (eta_h**2) * c_line, "-", color=COLORS["cobalt"], lw=1.6)
axes[0].plot(1.0e3 * c_visc, np.log(eta_r_series) / c_visc, "s", color=COLORS["crimson"], ms=4.6, label=r"Kraemer $(\ln\eta_r) / c$")
axes[0].plot(1.0e3 * c_line, eta_k - kK_fit * (eta_k**2) * c_line, "--", color=COLORS["crimson"], lw=1.6)
axes[0].plot(0.0, eta_avg, "D", color=COLORS["indigo"], ms=5.2, zorder=5, label=rf"$[\eta] = {eta_avg:.1f}$ mL/g")
axes[0].set(
    xlabel=r"concentration $c\ (\mathrm{mg\ mL^{-1}})$",
    ylabel=r"$\eta_{\mathrm{sp}}/c,\ (\ln\eta_r)/c\ (\mathrm{mL\ g^{-1}})$",
    xlim=(-0.18, 4.4),
)
axes[0].legend(loc="upper left", fontsize=7.5)
panel_label(axes[0], "(a)", x=0.84, y=0.22)

axes[1].axhline(2.0, color="#888888", ls=":", lw=0.9)
axes[1].text(5.8, 2.22, "Debye plateau = 2", fontsize=7.5, color="#555555")
axes[1].plot(u_qrg, kratky_rod, "-.", color=COLORS["crimson"], lw=1.7, label="thin rigid rod")
axes[1].plot(u_qrg, kratky_coil, "-", color=COLORS["cobalt"], lw=1.8, label="Gaussian coil")
axes[1].plot(u_qrg, kratky_sph, "--", color=COLORS["plum"], lw=1.6, label="homogeneous sphere")
axes[1].set(
    xlabel=r"dimensionless wavevector $q R_g$",
    ylabel=r"Kratky function $(q R_g)^2 P(q)$",
    xlim=(0.0, 10.0),
    ylim=(0.0, 9.2),
)
axes[1].legend(loc="upper left", fontsize=7.6)
panel_label(axes[1], "(b)", x=0.86, y=0.52)

show_figure(fig, "sol06_viscometry_and_kratky")

# %% [markdown]
# **Figure S6.1.** (a) Ubbelohde dilute-solution viscometry double extrapolation for $180\ \mathrm{kg\ mol^{-1}}$ polystyrene in toluene at $298.15\ \mathrm{K}$, showing Huggins reduced viscosity $\eta_{\mathrm{sp}}/c$ (solid cobalt) and Kraemer inherent viscosity $(\ln\eta_r)/c$ (dashed crimson) regressions converging to $[\eta] = 70.9\ \mathrm{mL\ g^{-1}}$ with $k_H + k_K \approx 0.52$. (b) Dimensionless Kratky scattering fingerprint $(q R_g)^2 P(q)$ versus $q R_g$ at matched $R_g = 20\ \mathrm{nm}$, contrasting the horizontal Gaussian-coil plateau at $2$, the linear rise of a rigid rod, and the damped Porod oscillations of a compact sphere.
