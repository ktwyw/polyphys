# %% [markdown]
# # 09 · Rubber Networks, Finite Extensibility, and Gel Swelling
#
# **Track:** Part III — Networks, Chain Dynamics & Viscoelastic Rheology
#
# **Companion Reference:** Rubinstein and Colby (2003), Ch. 7; Flory and Rehner (1943); Treloar (1975), Chs. 4–6
#
# **Prerequisites:** Chapters 02–05 (Gaussian and Langevin single-chain elasticity, Flory–Huggins chemical potential), scalar root finding
#
# **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Uncrosslinked polymer melts above their glass transition flow irreversibly on timescales exceeding their longest chain relaxation time. Introducing sparse permanent covalent crosslinks — typically one bond per $30$ to $200$ Kuhn monomers — converts a viscous liquid into a soft **entropic solid** capable of reversible extensions of $300\%$ to $700\%$. Whereas crystalline metals store elastic energy in enthalpic bond-length distortions with shear moduli $G \sim 10^{10}$ to $10^{11}\ \mathrm{Pa}$, an elastomer resists deformation primarily because stretching network strands reduces the number of accessible chain conformations, giving a thermal energy density scale $G \sim \nu_s k_B T \sim 10^{5}$ to $10^{6}\ \mathrm{Pa}$.
#
# Bridging single-chain statistical mechanics (Chapters 02–04) to macroscopic continuum mechanics requires three physical ingredients: (i) a kinematic rule connecting macroscopic principal stretches $(\lambda_1, \lambda_2, \lambda_3)$ to junction positions (**affine** versus **phantom** networks), (ii) non-Gaussian **finite extensibility** when strand extension approaches its contour limit $\lambda_{\max} = \sqrt{N}$, and (iii) osmotic–elastic balance when a crosslinked network absorbs solvent to form a swollen **gel** (**Flory–Rehner** theory).
#
# ### Learning Objectives
# By the end of this chapter, you will be able to:
# - **Conceptual & Mathematical:** Formulate the shear modulus of affine $(G_{\mathrm{aff}} = \nu_s k_B T = \rho R T / M_x)$ and James–Guth phantom $(G_{\mathrm{ph}} = (1 - 2/f)\nu_s k_B T)$ networks, derive incompressible neo-Hookean stress–stretch laws in uniaxial, equibiaxial, and simple-shear modes, linearize medium-strain departures via the Mooney–Rivlin reduced stress $\sigma^{\ast}$, incorporate 3-chain Langevin finite extensibility up to $\lambda_{\max} = \sqrt{N}$, prove ideal entropic thermoelasticity $f = T(\partial f/\partial T)_L$, and derive the Flory–Rehner swelling equilibrium equation.
# - **Algorithmic:** Implement overflow- and underflow-safe inverse-Langevin bisection and dual log-coordinate $u = \ln\phi$ and $v = \ln(1 - \phi)$ Flory–Rehner root finding transparently in Python/NumPy.
# - **Verification:** Cross-check from-scratch finite-extensibility stresses and swelling equilibria across dilute hydrogel and collapsed poor-solvent regimes against `polyphys.rubber` to relative tolerances below $10^{-10}$ (**Tier 1 — Independent Numerical Verification**).
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider an isotropic dry polymer network of mass density $\rho$ and number-average molar mass $M_x$ between elastically active crosslinks. The number density of active network strands is $\nu_s = \rho N_A / M_x$, corresponding to molar strand density $\nu_{\mathrm{mol}} = \nu_s / N_A = \rho / M_x$ in $\mathrm{mol\ m^{-3}}$ units, and each strand comprises $N = M_x / M_K$ Kuhn segments of length $b$ with unperturbed mean-square end-to-end vector $\langle\mathbf{R}_0^2\rangle = N b^2$.
#
# ### Affine versus James–Guth Phantom Network Moduli
#
# Deform a unit cube homogeneously along principal axes $(x, y, z)$ by stretch ratios $(\lambda_1, \lambda_2, \lambda_3)$. Each Gaussian strand carrying end-to-end vector $\mathbf{R} = (R_1, R_2, R_3)$ stores entropic Helmholtz free energy $\frac{3 k_B T}{2 N b^2}(R_1^2 + R_2^2 + R_3^2)$.
#
# In Kuhn's **affine network model**, every crosslink junction is pinned rigidly to the macroscopic continuum so $R_i = \lambda_i R_{0,i}$. Averaging $\langle R_{0,i}^2\rangle = N b^2 / 3$ over $\nu_s$ isotropic strands per unit unstretched volume gives the **neo-Hookean** strain-energy density $W$ and affine shear modulus $G_{\mathrm{aff}}$:
#
# $$W(\lambda_1, \lambda_2, \lambda_3) = \frac{G}{2}\left(\lambda_1^2 + \lambda_2^2 + \lambda_3^2 - 3\right), \qquad G_{\mathrm{aff}} = \nu_s k_B T = \frac{\rho R T}{M_x}. \tag{9.1}$$
#
# In the **James–Guth phantom network model** (James and Guth 1943), chains pass freely through one another and $f$-functional crosslink junctions with $f \ge 3$ execute thermal Gaussian fluctuations around their affine mean positions. Because the junction fluctuation covariance is independent of macroscopic strain, only the mean junction separations stretch affinely, reducing the elastic modulus by the graph cycle-rank factor $1 - 2/f$:
#
# $$G_{\mathrm{ph}} = \left(1 - \frac{2}{f}\right)\nu_s k_B T = \left(1 - \frac{2}{f}\right)\frac{\rho R T}{M_x}. \tag{9.2}$$
#
# For tetrafunctional crosslinks where $f = 4$, $G_{\mathrm{ph}} = \frac{1}{2}G_{\mathrm{aff}}$; real networks typically behave closer to the affine limit at small strains where neighboring chains restrict junction fluctuations and cross over toward phantom behavior at larger extensions or high swelling.
#
# ### Incompressible Neo-Hookean Deformation Modes and Mooney–Rivlin Plot
#
# Because the liquid-like bulk modulus $K \sim 10^9\ \mathrm{Pa}$ exceeds $G$ by three to four orders of magnitude, isothermal rubber deformation is virtually isochoric, enforcing $\lambda_1\lambda_2\lambda_3 = 1$:
# 1. **Uniaxial tension or compression:** Setting $\lambda_1 = \lambda$ and $\lambda_2 = \lambda_3 = \lambda^{-1/2}$ gives $W_{\mathrm{uni}}(\lambda) = \frac{G}{2}(\lambda^2 + 2\lambda^{-1} - 3)$. Differentiating with respect to $\lambda$ yields the **engineering (nominal) stress** $\sigma_{\mathrm{eng}} = dW_{\mathrm{uni}}/d\lambda$ per unit unstretched cross-sectional area $A_0$, while dividing by the thinned area $A / A_0 = \lambda^{-1}$ yields the **Cauchy true stress** $\sigma_{\mathrm{true}} = \lambda\sigma_{\mathrm{eng}}$:
#
# $$\sigma_{\mathrm{eng}}(\lambda) = G\left(\lambda - \frac{1}{\lambda^2}\right), \qquad \sigma_{\mathrm{true}}(\lambda) = G\left(\lambda^2 - \frac{1}{\lambda}\right). \tag{9.3}$$
#
# Linearizing Eq. (9.3) for small axial strain $\lambda = 1 + \varepsilon$ with $\lvert\varepsilon\rvert \ll 1$ gives $\sigma_{\mathrm{eng}} \approx 3 G\varepsilon$, confirming Young's modulus $E = 3 G$.
# 2. **Equibiaxial extension and simple shear:** Stretching a sheet equally along two axes sets $\lambda_1 = \lambda_2 = \lambda$ and $\lambda_3 = \lambda^{-2}$, so $W_{\mathrm{bi}}(\lambda) = \frac{G}{2}(2\lambda^2 + \lambda^{-4} - 3)$ and virtual work $dW_{\mathrm{bi}} = 2\sigma_{\mathrm{eng,bi}}\ d\lambda$ yields $\sigma_{\mathrm{eng,bi}}(\lambda) = G(\lambda - \lambda^{-5})$. Under simple shear of shear strain $\gamma$, the first invariant satisfies $I_1 = \lambda_1^2 + \lambda_2^2 + \lambda_3^2 = 3 + \gamma^2$, giving $W_{\mathrm{sh}}(\gamma) = \frac{1}{2}G\gamma^2$ and an exactly linear shear stress $\sigma_{12} = G\gamma$.
# 3. **Mooney–Rivlin reduced stress:** Unswollen rubbers under moderate uniaxial tension $(1.2 \lesssim \lambda \lesssim 3)$ soften relative to Eq. (9.3) as topological tube constraints relax. Including the second invariant $I_2 = \lambda_1^{-2} + \lambda_2^{-2} + \lambda_3^{-2}$ in $W_{\mathrm{MR}} = C_1(I_1 - 3) + C_2(I_2 - 3)$ (Mooney 1940; Rivlin 1948) yields uniaxial stress $\sigma_{\mathrm{eng}} = 2(C_1 + C_2/\lambda)(\lambda - \lambda^{-2})$ and motivates the **Mooney plot** of reduced stress $\sigma^{\ast}$ against $\lambda^{-1}$:
#
# $$\sigma^{\ast}(\lambda) = \frac{\sigma_{\mathrm{eng}}(\lambda)}{\lambda - \lambda^{-2}} = 2 C_1 + \frac{2 C_2}{\lambda}. \tag{9.4}$$
#
# ### Finite Extensibility and Ideal Entropic Thermoelasticity
#
# A strand of $N$ Kuhn segments has contour length $R_{\max} = N b$ and root-mean-square coil size $R_0 = \sqrt{N} b$, setting a hard geometric extensibility ceiling
#
# $$\lambda_{\max} = \frac{R_{\max}}{R_0} = \frac{N b}{\sqrt{N} b} = \sqrt{N}. \tag{9.5}$$
#
# Placing $\nu_s / 3$ freely jointed chains along each principal axis (**three-chain Langevin model**) replaces linear Gaussian tension with the inverse Langevin force $f = (k_B T / b)\mathcal{L}^{-1}(R / R_{\max})$, where $\mathcal{L}(y) = \coth y - y^{-1}$. For incompressible uniaxial stretch $(\lambda, \lambda^{-1/2}, \lambda^{-1/2})$, virtual work produces
#
# $$\sigma_{\mathrm{eng,FJC}}(\lambda) = \frac{G\sqrt{N}}{3}\left[\mathcal{L}^{-1}\left(\frac{\lambda}{\sqrt{N}}\right) - \lambda^{-3/2}\mathcal{L}^{-1}\left(\frac{1}{\sqrt{N\lambda}}\right)\right], \qquad 0 < \lambda < \sqrt{N}. \tag{9.6}$$
#
# Expanding $\mathcal{L}^{-1}(u) = 3 u + \frac{9}{5}u^3 + O(u^5)$ confirms that Eq. (9.6) reduces continuously to Eq. (9.3) as $N \to \infty$ while diverging as $(1 - \lambda / \sqrt{N})^{-1}$ as $\lambda \to \sqrt{N}^-$.
#
# Thermodynamically, decomposing the retractive force at fixed volume as $f = (\partial F/\partial L)_T = (\partial U/\partial L)_T - T(\partial S/\partial L)_T$ and applying Maxwell's relation $-(\partial S/\partial L)_T = (\partial f/\partial T)_L$ shows that an ideal athermal rubber with $(\partial U/\partial L)_T = 0$ obeys proportional tension heating and adiabatic stretch warming:
#
# $$f = T\left(\frac{\partial f}{\partial T}\right)_L, \qquad \Delta T_{\mathrm{ad}}(\lambda) = \frac{W_{\mathrm{uni}}(\lambda)}{\rho c_p} = \frac{G\left(\lambda^2 + 2\lambda^{-1} - 3\right)}{2\rho c_p}. \tag{9.7}$$
#
# ### Flory–Rehner Equilibrium Gel Swelling
#
# Immersing a dry tetrafunctional $(f = 4)$ affine network in pure solvent of molar volume $V_1$ swells the network isotropically to volumetric swelling ratio $Q = V / V_0 = 1 / \phi \ge 1$, where $\phi \in (0, 1)$ is the polymer volume fraction and $\lambda_1 = \lambda_2 = \lambda_3 = \phi^{-1/3}$. Under the **Flory–Rehner** separability postulate $\Delta F = \Delta F_{\mathrm{mix}} + \Delta F_{\mathrm{el}}$ (Flory and Rehner 1943), osmotic mixing pressure sucking solvent into the network balances elastic strand tension resisting expansion when the solvent exchange chemical potential $\Delta\mu_1 = \Delta\mu_{1,\mathrm{mix}} + \Delta\mu_{1,\mathrm{el}}$ vanishes:
#
# $$\mathcal{R}(\phi) = \frac{\Delta\mu_1}{R T} = \ln(1 - \phi) + \phi + \chi\phi^2 + V_1\nu_{\mathrm{mol}}\left(\phi^{1/3} - \frac{\phi}{2}\right) = 0, \qquad Q_{\mathrm{eq}} = \frac{1}{\phi_{\mathrm{eq}}}. \tag{9.8}$$
#
# In a good solvent $(\chi < 1/2)$ at high swelling $(\phi \ll 1)$, expanding $\ln(1 - \phi) + \phi + \chi\phi^2 \approx -(1/2 - \chi)\phi^2$ against $V_1\nu_{\mathrm{mol}}\phi^{1/3}$ yields the asymptotic scaling $Q_{\mathrm{eq}} \approx [(1/2 - \chi) / (V_1\nu_{\mathrm{mol}})]^{3/5} \propto M_x^{3/5}$. Once swollen to volume fraction $\phi$, strand pre-stretch $\phi^{-1/3}$ partially offsets the $\phi$-fold dilution of areal strand density, leaving swollen shear modulus $G_{\mathrm{sw}}(\phi) = G_{\mathrm{dry}}\phi^{1/3}$.
#
# | Symbol | Physical Meaning | SI Unit |
# | :--- | :--- | :--- |
# | $\nu_s$, $\nu_{\mathrm{mol}} = \rho / M_x$ | Active strand number density and molar strand density | $\mathrm{m^{-3}}$, $\mathrm{mol\ m^{-3}}$ |
# | $M_x$, $N = M_x / M_K$, $f$ | Molar mass between crosslinks, Kuhn segments per strand, junction functionality | $\mathrm{kg\ mol^{-1}}$ or $\mathrm{g\ mol^{-1}}$, $\text{—}$, $\text{—}$ |
# | $G_{\mathrm{aff}}$, $G_{\mathrm{ph}}$ | Affine and phantom small-strain shear moduli | $\mathrm{Pa}$ |
# | $\lambda$, $\lambda_{\max} = \sqrt{N}$ | Principal stretch ratio and finite-extensibility ceiling | $\text{—}$ |
# | $\sigma_{\mathrm{eng}}$, $\sigma_{\mathrm{true}}$, $\sigma^{\ast}$ | Engineering stress, Cauchy true stress, Mooney reduced stress | $\mathrm{Pa}$ |
# | $\phi_{\mathrm{eq}}$, $Q_{\mathrm{eq}} = 1/\phi_{\mathrm{eq}}$, $V_1$ | Equilibrium gel polymer volume fraction, swelling ratio, solvent molar volume | $\text{—}$, $\text{—}$, $\mathrm{m^3\ mol^{-1}}$ |
#
# ## 3. Inside the Algorithm
#
# Solving Eq. (9.6) and Eq. (9.8) accurately across their entire physical domains requires coordinate transformations that defeat floating-point cancellation at singular boundaries:
# 1. **Asymptotic bracketing for $\mathcal{L}^{-1}(u)$ as $u \to 1^-$:** Because $\mathcal{L}(y) = \coth y - y^{-1} \sim 1 - y^{-1}$ for $y \gg 1$, the root $y = \mathcal{L}^{-1}(u)$ scales like $(1 - u)^{-1}$ near locking. Bracketing bisection around $y_{\mathrm{est}} = (1 - \lvert u\rvert)^{-1}$ for $\lvert u\rvert > 0.9$, while using the Taylor series $\mathcal{L}(y) \approx y/3 - y^3/45$ whenever $\lvert y\rvert < 10^{-4}$, converges to machine precision even at $\lambda = 0.999\sqrt{N}$.
# 2. **Dual logarithmic coordinates for Flory–Rehner root finding:** Notice that $\mathcal{R}(\phi)$ in Eq. (9.8) approaches $+V_1\nu_{\mathrm{mol}}\phi^{1/3} > 0$ as $\phi \to 0^+$ and diverges to $-\infty$ as $\phi \to 1^-$, with $\mathcal{R}'(\phi) < 0$ everywhere in good and moderate solvents. However, bisection directly in $\phi \in (0, 1)$ suffers two precision traps:
#    - **Dilute hydrogel limit $(\phi \ll 10^{-4})$:** `log1p(-phi) + phi` cancels to leading order, so we evaluate the mixing term via its series $-\phi^2(1/2 - \chi + \phi/3 + \phi^2/4)$ for $\phi < 10^{-4}$ and bisect in $u = \ln\phi \in (-\infty, \ln 0.5]$ whenever $\mathcal{R}(0.5) \le 0$.
#    - **Collapsed poor-solvent limit $(\phi \to 1^-\ \text{at}\ \chi \gg 1)$:** Representing $\phi$ directly saturates IEEE-754 float64 at $1.0 - \phi = 0$ once $1 - \phi < 10^{-16}$. Parameterizing the concentrated half-interval $\phi \in (0.5, 1)$ by $v = \ln(1 - \phi) \in (-\infty, \ln 0.5)$ with $\phi = -\operatorname{expm1}(v)$ represents $\ln(1 - \phi) = v$ identically without underflow.
#
# > **Numerical Watch-Outs:**
# > - **Unit consistency in $V_1\nu_{\mathrm{mol}}$:** In `polyphys.rubber`, `modulus_from_mx(density, Mx, T)` accepts polymer laboratory conventions with `density` in $\mathrm{g\ cm^{-3}}$ and `Mx` in $\mathrm{g\ mol^{-1}}$, whereas `equilibrium_swelling` takes SI molar units with `strand_density_mol` in $\mathrm{mol\ m^{-3}}$ and `solvent_molar_volume` in $\mathrm{m^3\ mol^{-1}}$ — for instance $10^{-4}\ \mathrm{m^3\ mol^{-1}} = 100\ \mathrm{cm^3\ mol^{-1}}$ — so that $V_1\nu_{\mathrm{mol}}$ is dimensionless.
# > - **Admissibility check $\max(\lambda/\sqrt{N}, 1/\sqrt{N\lambda}) < 1$:** Even in uniaxial compression $(\lambda < 1)$, lateral expansion $\lambda_2 = \lambda^{-1/2}$ reaches contour locking at $\lambda_{\min} = 1/N$; `finite_extensibility_stress` checks both longitudinal and transverse arguments before calling `inverse_langevin`.

# %%
from polyphys import polymers, rubber


def langevin_manual(y: float) -> float:
    """Cancellation-safe Langevin function L(y) = coth(y) - 1/y."""
    if abs(y) < 1.0e-4:
        return y / 3.0 - (y**3) / 45.0
    return 1.0 / np.tanh(y) - 1.0 / y


def bisect_scalar_manual(func, lo: float, hi: float, xtol: float = 1.0e-15, rtol: float = 1.0e-13) -> float:
    """Transparent bisection solver on a sign-changing bracket [lo, hi]."""
    f_lo, f_hi = func(lo), func(hi)
    assert f_lo * f_hi <= 0.0
    if f_lo == 0.0:
        return lo
    if f_hi == 0.0:
        return hi
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        f_mid = func(mid)
        if f_mid == 0.0 or 0.5 * (hi - lo) <= xtol + rtol * abs(mid):
            return mid
        if f_lo * f_mid < 0.0:
            hi = mid
        else:
            lo, f_lo = mid, f_mid
    return 0.5 * (lo + hi)


def inverse_langevin_manual(u: float) -> float:
    """Asymptotically bracketed inverse Langevin solver for |u| < 1."""
    assert -1.0 < u < 1.0
    if u == 0.0:
        return 0.0
    sgn = 1.0 if u > 0.0 else -1.0
    au = abs(u)
    if au > 0.9:
        y_est = 1.0 / (1.0 - au)
        lo, hi = max(1.0, 0.5 * y_est), 1.5 * y_est
        while langevin_manual(lo) > au:
            lo *= 0.5
        while langevin_manual(hi) < au:
            hi *= 2.0
    else:
        lo, hi = 1.0e-12, 10.0
        while langevin_manual(hi) < au:
            hi *= 2.0
    return sgn * bisect_scalar_manual(lambda y: langevin_manual(y) - au, lo, hi)


def three_chain_stress_manual(lam: float, G_mod: float, N_seg: float) -> float:
    """Three-chain inverse-Langevin uniaxial engineering stress Eq. (9.6)."""
    rt_n = np.sqrt(N_seg)
    u1 = lam / rt_n
    u2 = 1.0 / (rt_n * np.sqrt(lam))
    assert u1 < 1.0 and u2 < 1.0
    return (G_mod * rt_n / 3.0) * (inverse_langevin_manual(u1) - inverse_langevin_manual(u2) / (lam**1.5))


def flory_rehner_dual_log_manual(chi: float, nu_mol: float, v1_m3: float) -> float:
    """Solve Eq. (9.8) for equilibrium polymer volume fraction phi_eq using u = ln(phi) or v = ln(1 - phi)."""
    def res_phi(p: float) -> float:
        mix = -(p**2) * (0.5 - chi + p / 3.0 + 0.25 * (p**2)) if p < 1.0e-4 else np.log1p(-p) + p + chi * (p**2)
        return float(mix + v1_m3 * nu_mol * ((p ** (1.0 / 3.0)) - 0.5 * p))

    def res_v(v: float) -> float:
        p = float(-np.expm1(v))
        return float(v + p + chi * (p**2) + v1_m3 * nu_mol * ((p ** (1.0 / 3.0)) - 0.5 * p))

    if res_v(float(np.log(0.5))) <= 0.0:
        u_hi = float(np.log(0.5))
        u_lo = -20.0
        while res_phi(float(np.exp(u_lo))) <= 0.0:
            u_lo *= 2.0
        return float(np.exp(bisect_scalar_manual(lambda u: res_phi(float(np.exp(u))), u_lo, u_hi)))
    v_hi = float(np.log(0.5))
    v_lo = -20.0
    while res_v(v_lo) >= 0.0:
        v_lo *= 2.0
    v_star = bisect_scalar_manual(res_v, v_lo, v_hi)
    return float(-np.expm1(v_star))


# Quantitative cross-checks against polyphys.rubber
pi_poly = polymers.get_polymer("PI")
rho_pi, mx_pi, T_ref = 0.92, 4500.0, 298.15
N_strand = mx_pi / pi_poly.kuhn_mass
lam_max = rubber.maximum_stretch(N_strand)
G_aff = rubber.modulus_from_mx(rho_pi, mx_pi, T_ref)
G_ph = rubber.modulus_from_mx(rho_pi, mx_pi, T_ref, phantom_f=4)
assert np.isclose(G_ph, 0.5 * G_aff, rtol=1.0e-14)
assert np.isclose(lam_max, np.sqrt(N_strand), rtol=1.0e-14)

for lam_probe in (1.2, 2.5, 4.5, 0.96 * lam_max):
    s_man = three_chain_stress_manual(lam_probe, G_aff, N_strand)
    s_pkg = rubber.finite_extensibility_stress(lam_probe, G_aff, N_strand)
    assert np.isclose(s_man, s_pkg, rtol=1.0e-11)

# Cross-check Flory-Rehner solver from dilute hydrogel (chi = 0.1, low nu) to poor solvent (chi = 1.3)
v1_toluene = 1.06e-4  # m^3 / mol
for chi_test, nu_test in ((0.10, 8.0), (0.40, 100.0), (0.50, 150.0), (1.25, 220.0)):
    phi_man = flory_rehner_dual_log_manual(chi_test, nu_test, v1_toluene)
    res_pkg = rubber.equilibrium_swelling(chi_test, nu_test, v1_toluene, density=rho_pi)
    assert np.isclose(phi_man, res_pkg.volume_fraction, rtol=1.0e-11)
    nu_recovered = rubber.crosslink_density_from_swelling(phi_man, chi_test, v1_toluene)
    assert np.isclose(nu_recovered, nu_test, rtol=1.0e-10)

# Verify entropic thermoelasticity and adiabatic temperature rise at lambda = 3.0
dT_ad = rubber.adiabatic_temperature_rise(3.0, G_aff, rho_pi, heat_capacity=1900.0, temperature=T_ref)
assert np.isclose(rubber.force_temperature_coefficient(15.0, T_ref), 15.0 / T_ref, rtol=1.0e-14)

print(
    f"Polyisoprene network (rho = {rho_pi} g/cm^3, M_x = {mx_pi:.0f} g/mol, N = {N_strand:.2f}, lam_max = {lam_max:.3f}):\n"
    f"  G_aff = {G_aff / 1e6:.3f} MPa, G_ph (f = 4) = {G_ph / 1e6:.3f} MPa, E_aff = {rubber.youngs_modulus(G_aff) / 1e6:.3f} MPa\n"
    f"  Adiabatic stretch warming at lambda = 3.0: Delta T_ad = {dT_ad:.3f} K\n"
    f"  Swelling in toluene (chi = 0.40, nu = 100 mol/m^3): phi_eq = {flory_rehner_dual_log_manual(0.40, 100.0, v1_toluene):.4f}, "
    f"Q_eq = {1.0 / flory_rehner_dual_log_manual(0.40, 100.0, v1_toluene):.2f}"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# Figure 9.1(a) compares uniaxial engineering stress–stretch predictions for our polyisoprene network with $M_x = 4500\ \mathrm{g\ mol^{-1}}$, $N \approx 39.8$, and $\lambda_{\max} \approx 6.31$ across the affine neo-Hookean, phantom neo-Hookean $(f = 4)$, Mooney–Rivlin $(C_1 = 0.35 G_{\mathrm{aff}},\ C_2 = 0.15 G_{\mathrm{aff}})$, and three-chain inverse-Langevin models. Figure 9.1(b) maps the Flory–Rehner equilibrium volumetric swelling ratio $Q_{\mathrm{eq}} = 1 / \phi_{\mathrm{eq}}$ across solvent quality $\chi \in [0.10, 1.15]$ for three crosslink molar masses $M_x \in \{2.5, 7.5, 25\}\ \mathrm{kg\ mol^{-1}}$.

# %%
lam_grid = np.linspace(1.0, 0.965 * lam_max, 260)
sig_aff = np.array([rubber.uniaxial_stress(float(lv), G_aff) for lv in lam_grid]) / 1.0e6
sig_ph = np.array([rubber.uniaxial_stress(float(lv), G_ph) for lv in lam_grid]) / 1.0e6
c1_mr, c2_mr = 0.35 * G_aff, 0.15 * G_aff
sig_mr = np.array([rubber.mooney_rivlin_stress(float(lv), c1_mr, c2_mr) for lv in lam_grid]) / 1.0e6
sig_fjc = np.array([rubber.finite_extensibility_stress(float(lv), G_aff, N_strand) for lv in lam_grid]) / 1.0e6

lam_markers = np.linspace(1.3, 0.955 * lam_max, 11)
sig_fjc_man = np.array([three_chain_stress_manual(float(lv), G_aff, N_strand) for lv in lam_markers]) / 1.0e6

chi_grid = np.linspace(0.10, 1.15, 160)
rho_gel, v1_ref = 0.95, 1.0e-4
mx_levels = [2500.0, 7500.0, 25000.0]

fig, axes = figure(1, 2)

axes[0].plot(lam_grid, sig_fjc, "-", color=COLORS["crimson"], lw=1.85, label=r"3-chain Langevin")
axes[0].plot(
    lam_markers,
    sig_fjc_man,
    "o",
    color=COLORS["crimson"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label="bisection Eq. (9.6)",
)
axes[0].plot(lam_grid, sig_aff, "--", color=COLORS["cobalt"], lw=1.65, label="affine neo-Hookean")
axes[0].plot(lam_grid, sig_mr, "-.", color=COLORS["cerulean"], lw=1.6, label="Mooney-Rivlin")
axes[0].plot(lam_grid, sig_ph, ":", color=COLORS["indigo"], lw=1.6, label=r"phantom, $f = 4$")
axes[0].axvline(lam_max, color="#666666", ls=":", lw=1.0)
axes[0].annotate(
    r"$\lambda_{\max} = \sqrt{N}$",
    xy=(lam_max, 5.2),
    xytext=(4.30, 5.8),
    fontsize=7.6,
    color="#444444",
    arrowprops={"arrowstyle": "->", "color": "#555555", "lw": 0.85},
)
axes[0].set(
    xlabel=r"uniaxial stretch ratio $\lambda$",
    ylabel=r"engineering stress $\sigma_{\mathrm{eng}}$ (MPa)",
    xlim=(1.0, lam_max + 0.35),
    ylim=(0.0, 6.8),
)
axes[0].legend(loc="upper left", fontsize=7.0)
panel_label(axes[0], "(a)", x=0.86, y=0.13)

axes[1].axvspan(0.10, 0.50, color=COLORS["ice"], alpha=0.55, zorder=0)
axes[1].axvspan(0.50, 1.15, color=COLORS["peach"], alpha=0.45, zorder=0)
axes[1].axvline(0.50, color="#666666", ls=":", lw=1.0)
sw_cols = [COLORS["indigo"], COLORS["cobalt"], COLORS["crimson"]]
for mx_val, col in zip(mx_levels, sw_cols):
    nu_mol_val = (rho_gel * 1.0e3) / (mx_val * 1.0e-3)
    q_pkg = np.array([rubber.equilibrium_swelling(float(cv), nu_mol_val, v1_ref).swelling_ratio for cv in chi_grid])
    q_man = np.array([1.0 / flory_rehner_dual_log_manual(float(cv), nu_mol_val, v1_ref) for cv in chi_grid[::18]])
    assert np.allclose(q_man, q_pkg[::18], rtol=1.0e-11)
    axes[1].semilogy(chi_grid, q_pkg, "-", color=col, lw=1.75, label=rf"$M_x = {mx_val / 1e3:g}\ \mathrm{{kg/mol}}$")
    axes[1].semilogy(chi_grid[::18], q_man, "o", color=col, mfc="white", mew=1.15, ms=4.2)

axes[1].text(0.14, 1.16, r"good, $\chi < 1/2$", fontsize=7.4, color=COLORS["indigo"])
axes[1].text(0.56, 1.16, r"poor, $\chi > 1/2$", fontsize=7.4, color=COLORS["carmine"])
axes[1].set(
    xlabel=r"Flory interaction parameter $\chi$",
    ylabel=r"swelling ratio $Q_{\mathrm{eq}} = 1 / \phi_{\mathrm{eq}}$",
    xlim=(0.10, 1.15),
    ylim=(1.0, 30.0),
)
axes[1].legend(loc="upper right", fontsize=7.1)
panel_label(axes[1], "(b)", x=0.04, y=0.94)

show_figure(fig, "09_rubber_and_swelling")

# %% [markdown]
# **Figure 9.1.** (a) Uniaxial engineering stress $\sigma_{\mathrm{eng}}(\lambda)$ for a crosslinked polyisoprene network with $\rho = 0.92\ \mathrm{g\ cm^{-3}}$, $M_x = 4500\ \mathrm{g\ mol^{-1}}$, $T = 298.15\ \mathrm{K}$, $N \approx 39.8$, and $\lambda_{\max} = \sqrt{N} \approx 6.31$, comparing affine neo-Hookean, phantom neo-Hookean $(f = 4)$, Mooney–Rivlin $(C_1 = 0.35 G_{\mathrm{aff}},\ C_2 = 0.15 G_{\mathrm{aff}})$, and three-chain inverse-Langevin finite extensibility (solid crimson curve from `rubber.finite_extensibility_stress`, open circles from our bisection solver). (b) Flory–Rehner equilibrium volumetric swelling ratio $Q_{\mathrm{eq}} = 1 / \phi_{\mathrm{eq}}$ versus solvent quality $\chi$ for $M_x \in \{2.5, 7.5, 25\}\ \mathrm{kg\ mol^{-1}}$ at $V_1 = 10^{-4}\ \mathrm{m^3\ mol^{-1}}$ and $\rho = 0.95\ \mathrm{g\ cm^{-3}}$, separating good-solvent swelling (shaded ice) from poor-solvent collapse across $\chi = 1/2$ (shaded peach).
#
# ### How to Read Figure 9.1
# - **Verification Tier:** Both panels represent **Tier 1 — Independent Numerical Verification**, cross-checking our from-scratch inverse-Langevin and dual-logarithmic Flory–Rehner solvers (open circles) against `polyphys.rubber` across small-strain, finite-extensibility, good-solvent, and deswollen poor-solvent regimes.
# - **Figure 9.1(a):** The affine neo-Hookean, Mooney–Rivlin, and three-chain Langevin curves share the exact initial Young's slope $E = 3 G_{\mathrm{aff}} = 1.52\ \mathrm{MPa}$ at $\lambda = 1$ because $2(C_1 + C_2) = G_{\mathrm{aff}}$, whereas the phantom network starts at half that slope with $3 G_{\mathrm{ph}} = 0.76\ \mathrm{MPa}$. Beyond $\lambda \approx 3.5$, non-Gaussian chain locking causes the three-chain Langevin curve to turn sharply upward toward the vertical asymptote $\lambda_{\max} = \sqrt{N}$.
# - **Figure 9.1(b):** Increasing $M_x$ tenfold from $2.5$ to $25\ \mathrm{kg\ mol^{-1}}$ lowers the elastic restoring density $\nu_{\mathrm{mol}}$ tenfold, boosting good-solvent swelling at $\chi = 0.20$ nearly fourfold $(10^{3/5} \approx 3.98)$, whereas all three networks deswell smoothly toward $Q_{\mathrm{eq}} \to 1^+$ in poor solvents $(\chi > 1)$.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Examining Eqs. (9.1)–(9.8) highlights two subtle physical features of elastomeric solids and gels:
# - **Why rubbers contract upon heating under dead load (Gough–Joule effect):** Hanging a fixed weight $f$ on a stretched rubber band and raising $T$ increases the entropic spring constant $G \propto T$, so $\lambda$ must decrease to maintain constant force $f = A_0 G(T)(\lambda - \lambda^{-2})$ whenever $\lambda$ exceeds the small thermal-expansion thermoelastic-inversion stretch $\lambda_{\mathrm{inv}} \approx 1 + \alpha_L T \approx 1.06$.
# - **Swelling serves as a mechanical titrator for $M_x$:** Measuring a single equilibrium swollen mass or volume fraction $\phi_{\mathrm{eq}}$ in a calibrated solvent of known $(\chi, V_1)$ determines $\nu_{\mathrm{mol}}$ directly via `rubber.crosslink_density_from_swelling` without clamping fragile gels in tensile grips.
#
# > **Self-Check Question 1:** If a rheologist measures a dry rubber's small-strain shear modulus $G = 0.50\ \mathrm{MPa}$ at $T = 300\ \mathrm{K}$ and $\rho = 0.95\ \mathrm{g\ cm^{-3}}$, how do the inferred molar masses between crosslinks $M_x$ compare under the affine model versus the tetrafunctional $(f = 4)$ phantom model?
# >
# > *Answer:* Under the affine model, $M_{x,\mathrm{aff}} = \rho R T / G \approx 4739\ \mathrm{g\ mol^{-1}}$. Under the $f = 4$ phantom model, $G = \frac{1}{2}\rho R T / M_{x,\mathrm{ph}}$, so reproducing the *same* measured modulus requires twice the strand density, yielding $M_{x,\mathrm{ph}} = \frac{1}{2}M_{x,\mathrm{aff}} \approx 2370\ \mathrm{g\ mol^{-1}}$. Always report which network convention (and whether trapped entanglements $G_e \approx \frac{4}{5}\rho R T / M_e$ were subtracted) was used when tabulating $M_x$.
#
# > **Self-Check Question 2:** Why does the shear modulus of an isotropically swollen affine gel scale as $G_{\mathrm{sw}}(\phi) = G_{\mathrm{dry}}\phi^{1/3}$ rather than decreasing linearly with polymer concentration $\phi$?
# >
# > *Answer:* Isotropic swelling by linear factor $\lambda_s = Q^{1/3} = \phi^{-1/3}$ dilutes the number of network strands per unit volume by $\lambda_s^{-3} = \phi$, which alone would give $G \propto \phi$. However, every Gaussian strand is simultaneously pre-stretched in length by $\lambda_s$, multiplying each incremental shear displacement's strain-energy contribution $(\partial^2 W / \partial\gamma^2)$ in current coordinates by $\lambda_s^2 = \phi^{-2/3}$. Combining volumetric dilution $\phi^1$ with affine pre-stretch $\phi^{-2/3}$ yields $G_{\mathrm{sw}} = G_{\mathrm{dry}}\phi^{1/3}$.
#
# ## 6. Exercises
#
# 1. **Verify:** Confirm via centered finite differences at $\varepsilon = 10^{-5}$ around $\lambda = 1$ that the small-strain engineering tangent slopes $(d\sigma_{\mathrm{eng}}/d\lambda)_{\lambda=1}$ equal $3 G$ in uniaxial extension, $4 G$ in pure shear $\sigma_{\mathrm{eng,ps}} = G(\lambda - \lambda^{-3})$, and $6 G$ in equibiaxial extension Eq. (9.4). Then prove from $\mathcal{L}^{-1}(u) = 3 u + \frac{9}{5}u^3 + O(u^5)$ that the leading finite-extensibility departure from neo-Hookean tension at large $N$ obeys $\sigma_{\mathrm{eng,FJC}}(\lambda) - G(\lambda - \lambda^{-2}) = \frac{3 G}{5 N}(\lambda^3 - \lambda^{-3}) + O(N^{-2})$, and verify the $N^{-1}$ convergence numerically across $N \in [50, 3200]$ at $\lambda = 2.0$.
# 2. **Diagnose:** Construct the Mooney reduced-stress plot $\sigma^{\ast}(\lambda) = \sigma_{\mathrm{eng}} / (\lambda - \lambda^{-2})$ against $1/\lambda$ across $\lambda \in [1.05, 0.96\sqrt{N}]$ for affine neo-Hookean, Mooney–Rivlin, exact three-chain inverse-Langevin, and a three-chain model using Cohen's Padé approximation `polyphys.single_chain.inverse_langevin_cohen`. Recover $(C_1, C_2)$ from synthetic Mooney–Rivlin tension data via `rubber.fit_mooney_rivlin`, and quantify the maximum relative discrepancy introduced by Cohen's Padé approximant.
# 3. **Extend:** Use virtual work $P\ dV_{\mathrm{gas}} = V_{\mathrm{wall}}\ dW_{\mathrm{bi}}$ to derive the inflation pressure $P(\lambda) = \frac{2 t_0}{r_0 \lambda^2}\sigma_{\mathrm{eng,bi}}(\lambda)$ of a thin spherical rubber balloon of unstretched radius $r_0$ and wall thickness $t_0 \ll r_0$. Prove that a neo-Hookean balloon exhibits a limit-point pressure peak at $\lambda_{\mathrm{peak}} = 7^{1/6} \approx 1.38309$ followed by monotonic softening, whereas incorporating three-chain Langevin finite extensibility in equibiaxial stretch restores an ascending high-stretch branch — forming an N-shaped $P(\lambda)$ curve — for $N \in \{25, 49\}$.
#
# [Executed worked solutions](../../solutions/part3_networks_dynamics/09_rubber_networks_and_swelling_solutions.ipynb) · [Notation](../../docs/notation.md)
