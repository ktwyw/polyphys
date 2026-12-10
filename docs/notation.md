# Notation, Units, and Conventions

This dictionary records the mathematical symbols, unit conventions, and thermodynamic sign definitions shared across the 16 book chapters, the 16 worked-solution notebooks, and the `polyphys` package.

## Default Package & Textbook Unit Conventions

To match polymer laboratory practice while preventing hidden dimensional errors, `polyphys` adopts a consistent default unit system documented in every function docstring and convertible via `polyphys.units.convert`:

| Physical Quantity | Symbol(s) | `polyphys` Default Unit | Base SI Equivalent |
|---|---|---|---|
| Chain & correlation lengths | $b, l, l_p, R_0, R_g, R_h, \xi, w, d$ | $\mathrm{nm}$ | $10^{-9}\ \mathrm{m}$ |
| Molar mass & entanglement mass | $M, M_0, M_n, M_w, M_z, M_v, M_e, M_x$ | $\mathrm{g\ mol^{-1}}$ | $10^{-3}\ \mathrm{kg\ mol^{-1}}$ |
| Bulk polymer density | $\rho, \rho_a, \rho_c$ | $\mathrm{g\ cm^{-3}}$ | $10^{3}\ \mathrm{kg\ m^{-3}}$ |
| Solution mass concentration | $c, c^{\ast}$ | $\mathrm{kg\ m^{-3}}$, equal to $\mathrm{g\ L^{-1}}$ | $\mathrm{kg\ m^{-3}}$ |
| Dilute-viscometry concentration & $[\eta]$ | $c_{\mathrm{visc}}, [\eta]$ | $\mathrm{g\ mL^{-1}}$ and $\mathrm{mL\ g^{-1}}$ | $10^{3}\ \mathrm{kg\ m^{-3}}$ and $10^{-3}\ \mathrm{m^3\ kg^{-1}}$ |
| Absolute temperature | $T, T_g, T_m, T_m^0, T_0, \Theta$ | $\mathrm{K}$ | $\mathrm{K}$ |
| Single-chain force | $f$ | $\mathrm{N}$, often displayed in $\mathrm{pN} = 10^{-12}\ \mathrm{N}$ | $\mathrm{N}$ |
| Stress, modulus & osmotic pressure | $\sigma, G, G', G'', G_N^0, \Pi$ | $\mathrm{Pa}$ | $\mathrm{Pa}$ |
| Dynamic viscosity | $\eta, \eta_0, \eta_s, \lvert\eta^{\ast}\rvert$ | $\mathrm{Pa\ s}$ | $\mathrm{Pa\ s}$ |
| Scattering wavevector | $q$ | $\mathrm{nm^{-1}}$ | $10^{9}\ \mathrm{m^{-1}}$ |
| Monomer friction coefficient | $\zeta$ | $\mathrm{kg\ s^{-1}}$, equal to $\mathrm{N\ s\ m^{-1}}$ | $\mathrm{kg\ s^{-1}}$ |
| Diffusivity | $D, D_R, D_Z, D_{\mathrm{rep}}$ | $\mathrm{m^2\ s^{-1}}$ | $\mathrm{m^2\ s^{-1}}$ |
| Thermal & activation energies | $k_B T, E_a, \Delta H_u$ | $\mathrm{J}$ and $\mathrm{J\ mol^{-1}}$ | $\mathrm{J}$ and $\mathrm{J\ mol^{-1}}$ |
| Ionic strength & fixed-charge molarity | $I, c_s, c_p$ | $\mathrm{mol\ L^{-1}}$, or $\mathrm{M}$ | $10^{3}\ \mathrm{mol\ m^{-3}}$ |

## Principal Mathematical Symbols

| Symbol | Physical Meaning | Chapter(s) |
|---|---|---|
| $n_i, w_i, \mathcal{D}$ | Number fraction, weight fraction, and molar-mass dispersity $M_w / M_n \ge 1$ (IUPAC symbol Đ) | 00, 01, 15 |
| $p, r, p_c, f$ | Functional-group conversion, stoichiometric imbalance $N_A/N_B \le 1$, critical gel conversion, and monomer functionality | 01, 09 |
| $r_1, r_2, f_1, F_1$ | Copolymerization reactivity ratios, monomer feed mole fraction, and instantaneous copolymer mole fraction | 01 |
| $n, l, \theta, C_\infty$ | Backbone bond count, bond length, bond-angle supplement, and Flory characteristic ratio $\lim_{n\to\infty} \langle R^2\rangle / (n l^2)$ | 02 |
| $N, b, R_{\max}$ | Equivalent Kuhn segment count, Kuhn segment length, and contour length $R_{\max} = N b$ | 02–11 |
| $l_p, L$ | Worm-like chain bending persistence length, where $b = 2 l_p$, and filament contour length | 02, 04, 15 |
| $v, \chi, z, \alpha, \nu$ | Excluded-volume parameter, Flory–Huggins interaction parameter, two-parameter swelling variable, expansion factor $R/R_0$, and scaling exponent | 03, 05–08 |
| $g_T, \xi_T$ | Monomers per thermal blob and thermal-blob spatial diameter | 03 |
| $\mathcal{L}(y), \mathcal{L}^{-1}(u)$ | Langevin function $\coth y - 1/y$ and exact bracketed inverse Langevin function on $(-1, 1)$ | 04, 09 |
| $\phi, \Delta\bar{F}_{\mathrm{mix}}, \phi_c, \chi_c$ | Polymer volume fraction, mixing free energy per lattice site in units of $k_B T$, and critical composition/interaction | 05, 07 |
| $A_2, c^{\ast}, \xi$ | Osmotic second virial coefficient, coil overlap concentration, and semidilute correlation blob size | 06 |
| $P(q), S(q)$ | Single-particle/chain intramolecular scattering form factor with $P(0) = 1$ and total collective structure factor | 06–08 |
| $w_\infty, \gamma_\infty, \Lambda_m$ | Helfand–Tagami interfacial width, interfacial tension, and fastest-growing Cahn–Hilliard spinodal wavelength $2\pi/q_m$ | 07 |
| $f, (\chi N)_s, q^{\ast}$ | Diblock A-block volume fraction, Leibler RPA spinodal product, equal to $10.495$ at $f = 1/2$, and correlation-hole peak wavenumber | 08 |
| $\lambda, \sigma_{\mathrm{eng}}, \sigma_{\mathrm{true}}, Q$ | Uniaxial stretch ratio $L/L_0$, engineering stress $F/A_0$, Cauchy true stress $\lambda\sigma_{\mathrm{eng}}$, and gel volumetric swelling ratio $1/\phi_{\mathrm{eq}}$ | 09 |
| $\tau_0, \tau_e, \tau_R, \tau_{\mathrm{rep}}, Z$ | Monomer time, entanglement strand Rouse time, chain Rouse time, Doi–Edwards tube disengagement time, and entanglement count $M/M_e$ | 10, 11, 15 |
| $G(t), J(t), G'(\omega), G''(\omega)$ | Shear stress relaxation modulus, creep compliance, SAOS storage modulus, and SAOS loss modulus | 11, 12 |
| $a_T, b_T, C_1, C_2, m$ | Horizontal WLF/Arrhenius time–temperature shift, vertical entropic density–temperature shift, WLF constants, and Angell fragility index | 12, 13, 15 |
| $X_c, k, n, \sigma_e, K_g$ | Crystallinity fraction, Avrami rate constant, Avrami exponent, fold-surface free energy, and Lauritzen–Hoffman secondary nucleation constant | 14 |
| $l_B, \kappa^{-1}, \xi_{\mathrm{M}}, l_{\mathrm{OSF}}$ | Bjerrum length, Debye screening length, Manning linear charge parameter $l_B / A$, and Odijk–Skolnick–Fixman electrostatic persistence length | 15 |

## Key Convention Alerts

1. **Plateau modulus prefactor, $4/5$ versus $1$:** Following Fetters et al. (1994) and Rubinstein and Colby (2003, Eq. 9.18), `dynamics.plateau_modulus` defaults to $G_N^0 = \frac{4}{5}\frac{\rho R T}{M_e}$ (`factor=0.8`), which incorporates the initial $1/5$ longitudinal tube-equilibration relaxation; Ferry's classical convention $G_N^0 = \frac{\rho R T}{M_e}$ is obtained by passing `factor=1.0`.
2. **Leibler RPA spinodal versus asymmetric ODT:** In `blends.leibler_spinodal(f)`, $(\chi N)_s(f) = \frac{1}{2}\min_x F(x, f)$ is the mean-field stability limit where $S(q^{\ast})$ diverges. At symmetric composition $f = 1/2$, $(\chi N)_{\mathrm{ODT}} = (\chi N)_s = 10.495$ exactly; away from $f = 1/2$, a third-order vertex drives a weak first-order transition to BCC spheres slightly below $(\chi N)_s(f)$, so `blends.order_disorder_chi_n` enforces $f = 0.5$ unless `spinodal_proxy=True` is passed explicitly.
3. **Thermodynamically passive Prony spectra:** `viscoelasticity.fit_prony` solves the constrained active-set Non-Negative Least Squares problem $\min_{\mathbf{g} \ge \mathbf{0}} \lVert\mathbf{A}\mathbf{g} - (\mathbf{y} - G_e)\rVert_2^2$ via Householder QR (`solvers.nnls`) so every discrete Maxwell weight satisfies $G_i \ge 0$ without post-hoc clipping bias.
4. **Connection to the *Computational Rheology* trilogy:** Positive tensile stress conventions — where $\sigma_{\mathrm{eng}} > 0$ under extension $\lambda > 1$, shear stress obeys $\sigma(t) = \int_0^t G(t - t')\dot{\gamma}(t')\ dt'$, and SAOS strain $\gamma(t) = \gamma_0\sin(\omega t)$ yields $\sigma(t) = \gamma_0[G'\sin(\omega t) + G''\cos(\omega t)]$ — match *Computational Rheology: Fundamentals*, *Applied*, and *Advanced* directly.
