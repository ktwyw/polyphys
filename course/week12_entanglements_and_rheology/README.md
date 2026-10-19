# Week 12 - Entanglements, reptation and linear viscoelasticity

**Syllabus:** Entanglements and the rubbery plateau (M_e, G_N^0, tube diameter, packing length); reptation
(tau_e, tau_R, tau_rep, D ~ M^-2, eta ~ M^3 versus the observed M^3.4); the Doi-Edwards relaxation modulus;
linear viscoelasticity: Maxwell and generalised Maxwell models, Prony series, Boltzmann superposition, creep and
recovery, zero-shear viscosity and steady-state compliance; time-temperature superposition and the WLF equation.

**Course learning outcomes:** CLO 3, 4, 5  |  **Assessment:** Lab Assignment #3

**Reading:** R&C Chapter 7 (Sections 7.2, 7.7-7.8) and Chapter 9; Ferry, *Viscoelastic Properties of Polymers*, Ch. 3 and 11;
Doi, *Introduction to Polymer Physics*, Chapter 7.

## Learning objectives

- Relate the plateau modulus to the entanglement molar mass (and state which convention, Ferry or Doi-Edwards, is used).
- Compute tube diameter, primitive-path length and packing length, and explain why a / p ~ 20 for all flexible polymers.
- Derive and compare the reptation time scales and the scaling laws D ~ M^-2 and eta_0 ~ M^3; explain the observed M^3.4.
- Describe G(t), G'(w) and G''(w) of an entangled melt and of Maxwell and generalised Maxwell models; locate the crossover.
- Fit a Prony series to relaxation data and use Boltzmann superposition to predict multi-step, start-up and creep experiments.
- Extract eta_0 and J_e^0 from creep data and from the terminal regime of G' and G''.
- Construct a master curve by time-temperature superposition and fit the WLF constants.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w12_01_plateau_modulus_and_me.py`](w12_01_plateau_modulus_and_me.py) | Entanglement molar mass and the plateau modulus G_N^0 = (4/5) rho R T / M_e (database M_e) | polyphys only |
| [`w12_02_tube_diameter_packing_length.py`](w12_02_tube_diameter_packing_length.py) | Tube diameter, primitive path and packing length (a / p ~ 20) | polyphys only |
| [`w12_03_reptation_time_scales.py`](w12_03_reptation_time_scales.py) | Time scales of an entangled chain: tau_0, tau_e, tau_R, tau_rep (`EntangledMelt`) | polyphys only |
| [`w12_04_reptation_diffusion.py`](w12_04_reptation_diffusion.py) | Self-diffusion D ~ M^-1 (Rouse) and ~ M^-2 (reptation), illustrative tracer data | polyphys only |
| [`w12_05_viscosity_m3_vs_m34.py`](w12_05_viscosity_m3_vs_m34.py) | Melt viscosity: Rouse M^1, reptation M^3 and the observed M^3.4 crossover | polyphys only |
| [`w12_06_doi_edwards_relaxation.py`](w12_06_doi_edwards_relaxation.py) | Doi-Edwards (+ Rouse) G(t), eta_0 and J_e^0 = 6/(5 G_N) | matplotlib |
| [`w12_07_maxwell_models.py`](w12_07_maxwell_models.py) | Maxwell and generalised Maxwell models: G', G'', crossover, Cox-Merz | matplotlib |
| [`w12_08_prony_series_fit.py`](w12_08_prony_series_fit.py) | Prony-series fit of illustrative stress-relaxation data | polyphys only |
| [`w12_09_boltzmann_superposition.py`](w12_09_boltzmann_superposition.py) | Boltzmann superposition: step strains, start-up and cessation of shear | polyphys only |
| [`w12_10_creep_and_recovery.py`](w12_10_creep_and_recovery.py) | Creep and recovery of a liquid (Burgers) and a rubber (standard linear solid) | polyphys only |
| [`w12_11_wlf_shift_factors.py`](w12_11_wlf_shift_factors.py) | Time-temperature superposition: WLF shift factors, activation energy, fragility | polyphys only |
| [`w12_12_terminal_regime_eta0_je.py`](w12_12_terminal_regime_eta0_je.py) | Zero-shear viscosity and steady-state compliance from the terminal regime of G', G'' | polyphys only |
| [`w12_lab3_master_curve.py`](w12_lab3_master_curve.py) | Lab Assignment #3: DMA sweeps of PS -> shift factors -> WLF fit -> master curve | numpy, matplotlib |

Run a script from this folder, e.g. `python w12_03_reptation_time_scales.py`. Figures are saved as PNG files
in the current directory. All PS examples use the Kuhn friction zeta = 1e-6 kg/s at 140 degC from Week 11 (`w11_06`).

## Suggested student exercises

1. Replace the generated isotherms in `w12_lab3` with your own Lab 3 measurements, shift them, and compare your
   C_1, C_2 and G_N^0 with the literature values for PS printed by the script.
2. Use `w12_03` and `w12_11` to find the temperature at which a 300 kg/mol PS melt has tau_rep = 1 s.
3. In `w12_05`, how much must M_w rise to double the zero-shear viscosity? Compare the answer for M^3 and M^3.4,
   and estimate the effect of a 10 K temperature increase at 180 degC with `w12_11`.
