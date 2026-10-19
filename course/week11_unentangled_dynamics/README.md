# Week 11 - Dynamics of unentangled chains: Rouse and Zimm

**Syllabus:** Monomer friction and Brownian motion; the Rouse model of unentangled melts (diffusion, relaxation
times, normal modes, monomer sub-diffusion, stress relaxation and viscosity); the Zimm model of dilute solutions
(hydrodynamic interaction, diffusion, sedimentation, intrinsic viscosity); dynamic moduli; Brownian dynamics.

**Course learning outcomes:** CLO 1, 4, 5  |  **Assessment:** HW-7

**Reading:** R&C Chapter 8 (Sections 8.1-8.8); Hiemenz & Lodge Chapter 9; Doi, *Introduction to Polymer Physics*, Chapter 6.

## Learning objectives

- Relate the monomer friction coefficient to the solvent viscosity (Stokes) and the diffusion coefficient (Einstein).
- Derive the Rouse scaling D ~ N^-1, tau_R ~ N^2 and eta ~ N, and explain the t^(-1/2) relaxation modulus from the normal modes.
- Extract the Kuhn-monomer friction coefficient from the viscosity of an unentangled melt.
- Explain hydrodynamic interaction and use the Zimm results D ~ eta_s^-1 R^-1, tau_Z ~ eta_s R^3 / kT and [eta] ~ R^3 / M.
- Interpret DLS, sedimentation and viscometry data of dilute solutions (exponents nu, 1 - nu and 3 nu - 1).
- Distinguish Rouse and Zimm behaviour from the frequency dependence of G' and G'' (slope 1/2 versus 2/3).
- Run a Brownian-dynamics simulation of a bead-spring chain and compare it with the analytical Rouse model.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w11_01_monomer_friction_and_diffusion.py`](w11_01_monomer_friction_and_diffusion.py) | Friction and Brownian motion of a single monomer (Stokes, Einstein, tau_0) | polyphys only |
| [`w11_02_rouse_scaling.py`](w11_02_rouse_scaling.py) | The Rouse model - D_R ~ 1/N and tau_R ~ N^2 | polyphys only |
| [`w11_03_rouse_normal_modes.py`](w11_03_rouse_normal_modes.py) | Rouse normal modes, tau_p = tau_R / p^2 | polyphys only |
| [`w11_04_rouse_monomer_msd.py`](w11_04_rouse_monomer_msd.py) | Mean-square displacement of a Rouse monomer (t^1/2 sub-diffusion) | matplotlib |
| [`w11_05_rouse_relaxation_modulus.py`](w11_05_rouse_relaxation_modulus.py) | Rouse stress relaxation modulus G(t) ~ t^-1/2 and viscosity ~ N | polyphys only |
| [`w11_06_melt_viscosity_and_friction.py`](w11_06_melt_viscosity_and_friction.py) | Unentangled melt viscosity ~ M and the monomeric friction coefficient | polyphys only |
| [`w11_07_zimm_vs_rouse.py`](w11_07_zimm_vs_rouse.py) | The Zimm model - hydrodynamic interaction, D_Z and tau_Z versus Rouse | polyphys only |
| [`w11_08_dilute_diffusion_vs_m.py`](w11_08_dilute_diffusion_vs_m.py) | D versus M from light scattering (illustrative data), fit of the exponent, R_h | polyphys only |
| [`w11_09_rouse_vs_zimm_dynamic_moduli.py`](w11_09_rouse_vs_zimm_dynamic_moduli.py) | Dynamic moduli G', G'' - Rouse (slope 1/2) versus Zimm (slope 2/3) | numpy, matplotlib |
| [`w11_10_rouse_brownian_dynamics.py`](w11_10_rouse_brownian_dynamics.py) | Brownian dynamics of a Rouse chain: end-to-end autocorrelation versus tau_R | numpy, matplotlib |
| [`w11_11_sedimentation_svedberg.py`](w11_11_sedimentation_svedberg.py) | Sedimentation in the ultracentrifuge - the Svedberg equation | polyphys only |
| [`w11_12_intrinsic_viscosity_zimm.py`](w11_12_intrinsic_viscosity_zimm.py) | Intrinsic viscosity from Zimm theory and the Mark-Houwink exponent | polyphys only |

Run a script from this folder, e.g. `python w11_05_rouse_relaxation_modulus.py`. Figures are saved as PNG files
in the current directory. `w11_10` honours `POLYPHYS_QUICK=1` (shorter simulation runs).

## Suggested student exercises

1. In `w11_06`, the viscosity of the same PS samples at 160 degC is 12 times lower. What is zeta at 160 degC, and
   by how much do tau_0 and tau_R change? Compare with the WLF shift factor of Week 12.
2. Run `w11_10` with longer runs (raise `RUN_LENGTH`) and with N = 64, and plot the relative error of the fitted
   tau against run length - does it fall as 1/sqrt(run length)?
3. Use `w11_08` and `w11_11` together: from D and s of an unknown PS sample in cyclohexane (D = 2.0e-11 m2/s,
   s = 11 S) find M with the Svedberg equation and check it against the D(M) fit.
