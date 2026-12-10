# Verification Record and Evidentiary Tiers

**Release 1.0.0 · December 2026** — generated deterministically by `python docs/validate.py`.

Every check below is stratified by evidentiary tier so mathematical/numerical verification is never conflated with experimental material validation:
- **Tier 1 — Independent Analytical & Quadrature Verification (90 checks):** Closed-form thermodynamic limits, conservation identities, root-finding brackets, and independent quadratures.
- **Tier 2 — Synthetic Inverse Recovery (10 checks):** Forward-generated synthetic observations inverted to recover known generating parameters.
- **Tier 3 — Tabulated Literature Reference Benchmarks (7 checks):** Representative experimental parameters from primary handbooks and papers within experimental scatter.


## Polymer database

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| PE Kuhn length from C_inf l / cos(theta/2) [nm] | Tier 3 | 1.4 | 1.3746 | 1.81% | 3.0% | R&C Table 2.1 (b = 1.4 nm) | PASS |
| PS consistency C_inf n l^2 / (N_K b^2) | Tier 3 | 1 | 0.96144 | 3.86% | 5.0% | R&C eq. 2.17: C_inf n l^2 = N b^2 | PASS |

## Molar mass

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Flory distribution M_n, p = 0.99 | Tier 1 | 10000 | 10000 | 0.00% | 0.0% | exact, X_n = 1/(1-p) | PASS |
| Flory distribution M_w, p = 0.99 | Tier 1 | 19900 | 19900 | 0.00% | 0.0% | exact, X_w = (1+p)/(1-p) | PASS |
| Flory distribution M_z, p = 0.99 | Tier 1 | 29850 | 29850 | 0.00% | 0.0% | exact, X_z = (1+4p+p^2)/(1-p^2) | PASS |
| Poisson dispersity, nu = 99 | Tier 1 | 1.0099 | 1.0099 | 0.00% | 0.0% | exact, D = 1 + nu/(nu+1)^2 (Flory 1940) | PASS |
| Schulz-Zimm M_w/M_n, k = 1 | Tier 1 | 2 | 2 | 0.00% | 0.2% | exact, D = 1 + 1/k | PASS |
| Schulz-Zimm M_z/M_w, k = 1 | Tier 1 | 1.5 | 1.5 | 0.00% | 0.2% | exact, (k+2)/(k+1) | PASS |
| Schulz-Zimm M_w/M_n, k = 4 | Tier 1 | 1.25 | 1.25 | 0.00% | 0.2% | exact, D = 1 + 1/k | PASS |
| Schulz-Zimm M_z/M_w, k = 4 | Tier 1 | 1.2 | 1.2 | 0.00% | 0.2% | exact, (k+2)/(k+1) | PASS |
| Schulz-Zimm M_n, narrow standard k = 400 [g/mol] | Tier 1 | 1e+05 | 1e+05 | 0.00% | 0.0% | exact, narrow standard D = 1.0025 | PASS |
| Log-normal M_z/M_w = D, D = 2 | Tier 1 | 2 | 2 | 0.00% | 0.2% | exact, sigma^2 = ln D | PASS |
| M_n of a three-component blend [g/mol] | Tier 1 | 17778 | 17778 | 0.00% | 0.0% | exact, M_n = 1 / sum(w_i/M_i) | PASS |

## Polymerisation

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Carothers X_n at p = 0.99 | Tier 1 | 100 | 100 | 0.00% | 0.0% | Carothers (1936) | PASS |
| Limiting X_n at r = 0.98, p = 1 | Tier 1 | 99 | 99 | 0.00% | 0.0% | exact, (1+r)/(1-r) | PASS |
| Gel point A_2 + B_3, r = 1 | Tier 1 | 0.70711 | 0.70711 | 0.00% | 0.0% | Flory-Stockmayer, p_c = 1/sqrt(f-1) | PASS |
| Gel point A_4 + B_2, r = 0.8 | Tier 1 | 0.6455 | 0.6455 | 0.00% | 0.0% | Flory (1953), p_c = [r(f-1)]^-1/2 | PASS |
| Gel point of A_3 self-condensation | Tier 1 | 0.5 | 0.5 | 0.00% | 0.0% | Flory (1941) | PASS |
| Mayo-Lewis F_1, r_1 = 2, r_2 = 0.5, f_1 = 0.5 | Tier 1 | 0.66667 | 0.66667 | 0.00% | 0.0% | ideal copolymerisation, F_1 = r_1 f_1/(r_1 f_1 + f_2) | PASS |

## Chain statistics

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Freely rotating C_inf, theta = 68 deg | Tier 1 | 2.198 | 2.198 | 0.00% | 0.0% | Flory (1969), (1+cos)/(1-cos) | PASS |
| Freely rotating C_n -> C_inf (n = 10^6) | Tier 1 | 2.198 | 2.198 | 0.00% | 0.0% | Flory (1969), large-n limit | PASS |
| Kratky-Porod <R^2>/(2 l_p L), L = 2000 l_p | Tier 1 | 1 | 0.9995 | 0.05% | 0.1% | flexible limit, b = 2 l_p | PASS |
| Kratky-Porod <R^2>/L^2, L = l_p/1000 | Tier 1 | 1 | 0.99967 | 0.03% | 0.1% | rigid-rod limit | PASS |
| Benoit-Doty <R_g^2>/(l_p L/3), L = 2000 l_p | Tier 1 | 1 | 0.9985 | 0.15% | 0.2% | flexible limit | PASS |
| Benoit-Doty <R_g^2>/(L^2/12), L = l_p/1000 | Tier 1 | 1 | 0.9998 | 0.02% | 0.1% | rigid-rod limit | PASS |
| Benoit-Doty <R_g^2>/(L^2/12), L = l_p/10^4 | Tier 1 | 0.99998 | 0.99998 | 0.00% | 0.0% | Benoit & Doty (1953), 1 - L/(5 l_p) | PASS |
| R_g^2(ring) / R_g^2(linear) | Tier 1 | 0.5 | 0.5 | 0.00% | 0.0% | Kramers (1946), exact 1/2 | PASS |
| Star g-factor, f = 4 arms | Tier 1 | 0.625 | 0.625 | 0.00% | 0.0% | Zimm & Stockmayer (1949), (3f-2)/f^2 | PASS |
| Gaussian radial distribution normalisation | Tier 1 | 1 | 1 | 0.00% | 0.0% | exact, integral = 1 | PASS |
| Gaussian <R^2> / (N b^2) | Tier 1 | 1 | 1 | 0.00% | 0.0% | exact second moment | PASS |

## Real chains

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Flory exponent from R_F(N) | Tier 1 | 0.6 | 0.6 | 0.00% | 0.0% | Flory (1949), nu = 3/5 | PASS |
| Globule exponent from R(N) | Tier 1 | 0.33333 | 0.33333 | 0.00% | 0.0% | space filling, nu = 1/3 | PASS |
| Expansion factor alpha^5 at z = 10^4 | Tier 1 | 12762 | 12762 | 0.00% | 0.0% | modified Flory equation, alpha^5 - alpha^3 = (134/105) z | PASS |
| Semidilute Pi ~ phi^x, good solvent | Tier 1 | 2.3089 | 2.3089 | 0.00% | 0.0% | des Cloizeaux (1975), 3nu/(3nu-1) = 2.31 | PASS |
| Semidilute Pi ~ phi^x, theta solvent | Tier 1 | 3 | 3 | 0.00% | 0.0% | de Gennes (1979), exponent 3 | PASS |
| Mark-Houwink exponent, good solvent | Tier 1 | 0.764 | 0.764 | 0.00% | 0.0% | a = 3 nu - 1 (Flory-Fox) | PASS |

## Single chain

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Langevin L(y) / (y/3), y = 10^-3 | Tier 1 | 1 | 1 | 0.00% | 0.0% | small-y limit | PASS |
| Langevin L(y), y = 50 | Tier 1 | 0.98 | 0.98 | 0.00% | 0.0% | large-y limit, 1 - 1/y | PASS |
| Inverse Langevin round trip, x = 0.95 | Tier 1 | 0.95 | 0.95 | 0.00% | 0.0% | identity | PASS |
| k_B T at 298 K [pN nm] | Tier 1 | 4.11 | 4.1143 | 0.11% | 0.2% | R&C / Phillips et al., 4.1 pN nm | PASS |
| FJC low-force extension / Gaussian | Tier 1 | 1 | 1 | 0.00% | 0.0% | linear response, x = N b^2 f / 3kT | PASS |
| WLC low-force extension, f = 10^-5 pN | Tier 1 | 1.3287 | 1.3286 | 0.00% | 0.1% | Marko & Siggia (1995), x = 2 l_p L f / 3kT | PASS |
| WLC extension at 50 pN (lambda-DNA) [nm] | Tier 1 | 16067 | 16067 | 0.00% | 0.0% | Marko & Siggia (1995), 1 - (kT/4 f l_p)^1/2 | PASS |

## Solutions

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Critical phi_c, N = 100 | Tier 1 | 0.090909 | 0.090909 | 0.00% | 0.0% | Flory (1953), 1/(1+N^1/2) | PASS |
| Critical chi_c, N = 100 | Tier 1 | 0.605 | 0.605 | 0.00% | 0.0% | Flory (1953), 1/2 + N^-1/2 + 1/2N | PASS |
| Critical phi_c, N = 10000 | Tier 1 | 0.009901 | 0.009901 | 0.00% | 0.0% | Flory (1953), 1/(1+N^1/2) | PASS |
| Critical chi_c, N = 10000 | Tier 1 | 0.51005 | 0.51005 | 0.00% | 0.0% | Flory (1953), 1/2 + N^-1/2 + 1/2N | PASS |
| Symmetric binodal phi', chi N = 2.5 | Tier 1 | 0.14479 | 0.14479 | 0.00% | 0.0% | exact, ln((1-phi)/phi) = chi N (1-2phi) | PASS |
| Symmetric binodal phi', chi N = 3 | Tier 1 | 0.07072 | 0.07072 | 0.00% | 0.0% | exact, ln((1-phi)/phi) = chi N (1-2phi) | PASS |
| Strong-segregation symmetric binodal phi', chi N = 50 | Tier 1 | 1.9287e-22 | 1.9287e-22 | 0.00% | 0.0% | asymptotic exp(-chi N) | PASS |
| FH osmotic pressure, dilute limit [Pa] | Tier 1 | 0.22958 | 0.22958 | 0.00% | 0.1% | van 't Hoff, Pi = kT phi/(N v) | PASS |
| van 't Hoff Pi, 10 g/L of 100 kg/mol [Pa] | Tier 1 | 247.9 | 247.9 | 0.00% | 0.0% | exact, Pi = cRT/M | PASS |
| Theta temperature PS/cyclohexane [degC] | Tier 1 | 34.5 | 34.439 | 0.18% | 1.0% | Brandrup & Immergut; Fox & Flory (1951) | PASS |
| Binodal: equal solvent chemical potential | Tier 1 | -1.4565e-05 | -1.4565e-05 | 0.00% | 0.0% | common tangent, N = 100, chi = 0.7 | PASS |

## Characterisation

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Flory-Fox [eta], PS 100 kg/mol, R_0 = 26.9 nm [mL/g] | Tier 1 | 48.663 | 48.663 | 0.00% | 0.0% | Flory & Fox (1951), Phi = 2.5e23 /mol | PASS |
| Debye P(x), x -> 0 | Tier 1 | 0.99967 | 0.99967 | 0.00% | 0.0% | Guinier, 1 - x/3 | PASS |
| Debye P(x) x/2, x = 10^4 | Tier 1 | 1 | 0.9999 | 0.01% | 0.1% | asymptote 2/x | PASS |
| Kratky plateau (q R_g)^2 P, q R_g = 100 | Tier 1 | 2 | 1.9998 | 0.01% | 0.1% | Gaussian coil, plateau 2 | PASS |
| Rod form factor, small qL | Tier 1 | 0.99972 | 0.99972 | 0.00% | 0.0% | Guinier, R_g^2 = L^2/12 | PASS |
| Rod form factor asymptote (qL / pi) P(q), qL = 10^4 | Tier 1 | 1 | 0.99994 | 0.01% | 0.1% | Neugebauer (1943), P -> pi/(qL) | PASS |
| Zimm round trip M_w [g/mol] | Tier 2 | 1e+06 | 1e+06 | 0.00% | 0.0% | synthetic Zimm grid | PASS |
| Zimm round trip R_g [nm] | Tier 2 | 40 | 40 | 0.00% | 0.0% | synthetic Zimm grid | PASS |
| Zimm round trip A_2 [mol mL/g^2] | Tier 2 | 0.0004 | 0.0004 | 0.00% | 0.0% | synthetic Zimm grid | PASS |
| Stokes-Einstein R_h [nm] | Tier 1 | 12.269 | 12.269 | 0.00% | 0.0% | Einstein (1905) | PASS |

## Rubber

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Affine modulus rho R T / M_x [MPa] | Tier 1 | 0.4839 | 0.4839 | 0.00% | 0.0% | James & Guth / Flory (1953) | PASS |
| Phantom / affine modulus, f = 4 | Tier 1 | 0.5 | 0.5 | 0.00% | 0.0% | James & Guth (1943), 1 - 2/f | PASS |
| Small-strain Young's modulus E / G | Tier 1 | 3 | 3 | 0.00% | 0.0% | incompressible, E = 3G | PASS |
| Finite extensibility -> neo-Hookean (N = 10^6) | Tier 1 | 7e+05 | 7e+05 | 0.00% | 0.0% | Treloar (1975), N -> infinity | PASS |
| Flory-Rehner round trip nu [mol/m3] | Tier 2 | 100 | 100 | 0.00% | 0.0% | synthetic Flory-Rehner inversion | PASS |
| Mooney-Rivlin fit C_1 [Pa] | Tier 2 | 1.5e+05 | 1.5e+05 | 0.00% | 0.0% | synthetic Mooney-Rivlin grid | PASS |
| Mooney-Rivlin fit C_2 [Pa] | Tier 2 | 50000 | 50000 | 0.00% | 0.0% | synthetic Mooney-Rivlin grid | PASS |

## Dynamics

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Rouse tau_R(2N) / tau_R(N) | Tier 1 | 4 | 4 | 0.00% | 0.0% | Rouse (1953), tau ~ N^2 | PASS |
| tau_rep / tau_R at N/N_e = 20 | Tier 1 | 60 | 60 | 0.00% | 0.0% | Doi & Edwards (1986), 3 N/N_e | PASS |
| D_rep(2N) / D_rep(N) | Tier 1 | 0.25 | 0.25 | 0.00% | 0.0% | de Gennes (1971), D ~ N^-2 | PASS |
| Rouse viscosity = integral of G(t) [Pa s] | Tier 1 | 3.4056 | 3.4066 | 0.03% | 0.1% | Rouse (1953), (pi^2/12) nu kT tau_R | PASS |
| Doi-Edwards viscosity = integral of G(t) [Pa s] | Tier 1 | 82247 | 82247 | 0.00% | 0.2% | Doi & Edwards (1986), (pi^2/12) G_N tau_d | PASS |
| Doi-Edwards G(0) / G_N^0 | Tier 1 | 1 | 0.99999 | 0.00% | 0.0% | (8/pi^2) sum 1/p^2 (odd p) = 1 | PASS |
| Plateau modulus PE, 413 K [MPa] | Tier 3 | 2.6 | 2.6021 | 0.08% | 10.0% | Fetters et al. (1994) Table | PASS |
| Plateau modulus 1,4-PI, 413 K [MPa] | Tier 3 | 0.35 | 0.35639 | 1.83% | 10.0% | Fetters et al. (1994) Table | PASS |
| Plateau modulus PS, 413 K [MPa] | Tier 3 | 0.2 | 0.20022 | 0.11% | 10.0% | Fetters et al. (1994) Table | PASS |
| Plateau modulus PDMS, 413 K [MPa] | Tier 3 | 0.2 | 0.20496 | 2.48% | 10.0% | Fetters et al. (1994) Table | PASS |
| Plateau modulus PB, 413 K [MPa] | Tier 3 | 1.15 | 1.1947 | 3.89% | 10.0% | Fetters et al. (1994) Table | PASS |

## Viscoelasticity

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Maxwell G' = G'' at omega tau = 1 [Pa] | Tier 1 | 50000 | 50000 | 0.00% | 0.0% | exact, G/2 | PASS |
| Maxwell crossover frequency, tau = 0.25 s [rad/s] | Tier 1 | 4 | 4 | 0.00% | 0.0% | exact, omega_c = 1/tau | PASS |
| Zero-shear viscosity sum G_i tau_i [Pa s] | Tier 1 | 2e+05 | 2e+05 | 0.00% | 0.0% | Ferry (1980) | PASS |
| Passive NNLS Prony fit round trip G_1 [Pa] | Tier 2 | 1e+05 | 1e+05 | 0.00% | 0.0% | synthetic Prony grid | PASS |
| Mode-windowed Boltzmann startup (t = 1e5 tau_min) [Pa] | Tier 1 | 10 | 10 | 0.00% | 0.0% | exact steady eta_0 * gdot | PASS |
| Boltzmann superposition, start-up stress [Pa] | Tier 1 | 2.7735e+05 | 2.7735e+05 | 0.00% | 0.0% | exact, sum eta_i gdot (1 - e^-t/tau_i) | PASS |

## Glass transition

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| WLF log10 a_T at T_g + 50 K | Tier 1 | -8.5827 | -8.5827 | 0.00% | 0.0% | Williams, Landel & Ferry (1955) | PASS |
| Free-volume fraction at T_g | Tier 1 | 0.025 | 0.024902 | 0.39% | 1.0% | Ferry (1980), f_g = 0.025 | PASS |
| Free-volume expansion alpha_f [1/K] | Tier 1 | 0.00048 | 0.0004826 | 0.54% | 1.0% | Ferry (1980), alpha_f = 4.8e-4 | PASS |
| VFT = WLF viscosity at T_g + 30 K | Tier 1 | 3.8747e+05 | 3.8747e+05 | 0.00% | 0.0% | exact equivalence, T_0 = T_g - C_2 | PASS |
| Fox equation, 50/50 PS/PPO-like [K] | Tier 1 | 420.93 | 420.93 | 0.00% | 0.0% | Fox (1956) | PASS |

## Crystallisation

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Avrami half-time, k = 1e-3, n = 3 [s] | Tier 1 | 8.85 | 8.85 | 0.00% | 0.0% | Avrami (1939) | PASS |
| Avrami fit round trip n | Tier 2 | 3 | 3 | 0.00% | 0.0% | synthetic Avrami isotherm | PASS |
| Gibbs-Thomson round trip l [nm] | Tier 2 | 10 | 10 | 0.00% | 0.0% | synthetic Gibbs-Thomson inversion | PASS |
| Hoffman-Weeks extrapolated T_m^0 [K] | Tier 2 | 418.7 | 418.7 | 0.00% | 0.0% | synthetic Hoffman-Weeks series | PASS |

## Blends/copolymers

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Leibler (chi N)_s, f = 1/2 | Tier 1 | 10.495 | 10.495 | 0.00% | 0.0% | Leibler (1980) | PASS |
| Leibler peak `q* R_g`, f = 1/2 | Tier 1 | 1.946 | 1.9456 | 0.02% | 0.1% | Leibler (1980) | PASS |
| Symmetric blend chi_c N | Tier 1 | 2 | 2 | 0.00% | 0.0% | Flory-Huggins | PASS |
| Helfand-Tagami width, chi = 0.04, b = 0.7 nm [nm] | Tier 1 | 2.8577 | 2.8577 | 0.00% | 0.0% | Helfand & Tagami (1972) | PASS |
| Broseta finite-chain width w(N)/w_inf, chi N = 4 | Tier 1 | 1.2371 | 1.2371 | 0.00% | 0.0% | Broseta et al. (1990), Eq. 3.16 | PASS |

## Polyelectrolytes

| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |
|---|---|---:|---:|---:|---:|---|:-:|
| Bjerrum length, water 25 degC [nm] | Tier 1 | 0.71 | 0.71487 | 0.69% | 1.0% | standard value for water, eps_r = 78.4 | PASS |
| Debye length, 1 M 1:1 salt [nm] | Tier 1 | 0.304 | 0.30401 | 0.00% | 0.5% | Israelachvili (2011), 0.304/sqrt(I) | PASS |
| Debye length, 1 mM 1:1 salt [nm] | Tier 1 | 9.6 | 9.6137 | 0.14% | 1.0% | Israelachvili (2011), 9.6 nm | PASS |
| Manning parameter of DNA, A = 0.17 nm | Tier 1 | 4.2 | 4.2051 | 0.12% | 1.0% | Manning (1969, 1978), xi = 4.2 | PASS |
| Condensed counterion fraction on DNA | Tier 1 | 0.76 | 0.7622 | 0.29% | 1.0% | Manning (1978), 1 - 1/xi = 0.76 | PASS |

**107 of 107 stratified checks pass.**
