# Week 4 - Single-chain elasticity

**Syllabus:** Entropic elasticity of a single chain: the Gaussian spring and its breakdown; the freely jointed
chain and the Langevin function; the worm-like chain and the Marko-Siggia formula; single-molecule experiments
(optical tweezers, AFM); tension blobs and Pincus scaling; stretching free energy; temperature dependence of the
entropic force.

**Course learning outcomes:** CLO 1, 3  |  **Assessment:** HW-3

**Reading:** Rubinstein & Colby (R&C), Sections 2.6-2.7 and 3.2 (tension blobs). Hiemenz & Lodge, Chapters 6 and 10.
Marko & Siggia, *Macromolecules* 28, 8759 (1995).

## Learning objectives

- Derive the entropic spring constant 3 k T / (N b^2) and state where the Gaussian force law fails.
- Compute force-extension curves of the freely jointed and worm-like chains and identify the force scale k T / b.
- Fit a persistence length to single-molecule data and interpret AFM unfolding sawtooth patterns.
- Use tension blobs to explain the Pincus regime of a swollen chain under force.
- Explain why the entropic force is proportional to absolute temperature and what f_e / f measures for real chains.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w04_01_entropic_spring_constant.py`](w04_01_entropic_spring_constant.py) | The entropic spring constant of a Gaussian chain | polyphys only |
| [`w04_02_gaussian_force_extension_breakdown.py`](w04_02_gaussian_force_extension_breakdown.py) | Force-extension of the Gaussian chain and where it fails | polyphys only |
| [`w04_03_langevin_freely_jointed_chain.py`](w04_03_langevin_freely_jointed_chain.py) | The Langevin function and the freely jointed chain under force | polyphys only |
| [`w04_04_inverse_langevin_approximations.py`](w04_04_inverse_langevin_approximations.py) | The inverse Langevin function - exact versus Cohen's approximation | polyphys only |
| [`w04_05_wlc_marko_siggia_dna.py`](w04_05_wlc_marko_siggia_dna.py) | Stretching lambda-DNA - the worm-like chain and the Marko-Siggia formula | polyphys only |
| [`w04_06_fit_persistence_length_tweezers.py`](w04_06_fit_persistence_length_tweezers.py) | Fitting the persistence length to optical-tweezers data | polyphys only |
| [`w04_07_afm_protein_unfolding.py`](w04_07_afm_protein_unfolding.py) | Single-molecule AFM - unfolding a modular protein | polyphys only |
| [`w04_08_thermal_force_and_tension_blobs.py`](w04_08_thermal_force_and_tension_blobs.py) | The thermal force scale and tension blobs | polyphys only |
| [`w04_09_pincus_scaling_swollen_chain.py`](w04_09_pincus_scaling_swollen_chain.py) | Pincus scaling - stretching a swollen chain in a good solvent | polyphys only |
| [`w04_10_stretching_free_energy_and_work.py`](w04_10_stretching_free_energy_and_work.py) | Stretching free energy and the work done on a chain | polyphys only |
| [`w04_11_comparing_chain_models_figure.py`](w04_11_comparing_chain_models_figure.py) | Gaussian, freely jointed and worm-like chains side by side (figure) | matplotlib |
| [`w04_12_heating_a_stretched_chain.py`](w04_12_heating_a_stretched_chain.py) | Heating a stretched chain - the entropic force grows with T | polyphys only |

Run a script from this folder, e.g. `python w04_03_langevin_freely_jointed_chain.py`. Figures are saved as PNG
files in the current directory.

## Suggested student exercises

1. A single-stranded DNA molecule has b ~ 1.5 nm. At what force does its extension reach 90 % of the contour
   length according to the FJC, and how does that compare with dsDNA (l_p = 50 nm, WLC)? Use `fjc_force` and
   `wlc_force`.
2. In `w04_11`, change the WLC persistence length from b/2 to b and explain why the two curves no longer agree at
   small extension.
3. A rubber band (G = 0.5 MPa) is held at a fixed stretch of 2 and warmed from 20 to 60 degC. Using the result
   of `w04_12` (f proportional to T), estimate the change in tension, then repeat assuming f_e/f = 0.15.
