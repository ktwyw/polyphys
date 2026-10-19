# Week 3 - Real chains

**Syllabus:** Excluded volume and the Mayer f-function; solvent quality and the Flory chi parameter; Flory theory
of a swollen chain and the exponent nu = 3/(d+2); the expansion factor and the two-parameter theory; thermal
blobs; the theta temperature, coil-globule transition and globule size; measuring nu; chi(T), A_2 and coil
interpenetration; polymer brushes; chains confined in slits and tubes. Lab 1: random walks vs. self-avoiding walks.

**Course learning outcomes:** CLO 1, 2  |  **Assessment:** Lab Assignment #1

**Reading:** Rubinstein & Colby (R&C), Chapter 3 (and Sections 4.1-4.2). Hiemenz & Lodge, Sections 7.3-7.4 and 8.8.
de Gennes, *Scaling Concepts in Polymer Physics*, Chapters I and III.

## Learning objectives

- Compute the excluded volume from a monomer-monomer potential and relate it to chi and to the theta temperature.
- Derive the Flory radius by minimising the Flory free energy, and explain why nu = 3/(d+2) and why d = 4 is special.
- Use the expansion factor alpha(z) and the thermal blob to describe the crossover from theta to good solvent.
- Describe the coil-globule transition and estimate the size and density of a collapsed globule.
- Extract nu from R_g(M) data and recognise apparent exponents in the crossover regime.
- Apply blob arguments to grafted (brush) and confined chains.
- Simulate random walks and self-avoiding walks and measure the Flory exponent (Lab 1).

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w03_01_excluded_volume_mayer_f.py`](w03_01_excluded_volume_mayer_f.py) | Excluded volume from the Mayer f-function (square-well and Lennard-Jones) and the theta point | polyphys only |
| [`w03_02_solvent_quality_and_chi.py`](w03_02_solvent_quality_and_chi.py) | Solvent quality, chi and chain size: PS in cyclohexane and toluene, PEO in water | polyphys only |
| [`w03_03_flory_theory_swollen_chain.py`](w03_03_flory_theory_swollen_chain.py) | Flory theory of a swollen chain by numerical free-energy minimisation | polyphys only |
| [`w03_04_flory_exponent_dimensions.py`](w03_04_flory_exponent_dimensions.py) | The Flory exponent 3/(d+2) in d = 1, 2, 3, 4 and the upper critical dimension | polyphys only |
| [`w03_05_expansion_factor_vs_z.py`](w03_05_expansion_factor_vs_z.py) | Expansion factor alpha vs. the excluded-volume parameter z (PS above theta) | polyphys only |
| [`w03_06_thermal_blobs.py`](w03_06_thermal_blobs.py) | Thermal blobs and the theta-to-good-solvent crossover | polyphys only |
| [`w03_07_coil_globule_transition.py`](w03_07_coil_globule_transition.py) | The theta temperature and the coil-globule transition (mean field with three-body term) | numpy, matplotlib |
| [`w03_08_globule_size.py`](w03_08_globule_size.py) | Size and density of a collapsed globule (PS in cyclohexane below theta) | polyphys only |
| [`w03_09_rg_vs_molar_mass_fit_nu.py`](w03_09_rg_vs_molar_mass_fit_nu.py) | Measuring nu from R_g vs. M (illustrative data) and apparent exponents | polyphys only |
| [`w03_10_chi_temperature_and_interpenetration.py`](w03_10_chi_temperature_and_interpenetration.py) | chi(T), Flory-Huggins A_2 and the interpenetration function Psi | polyphys only |
| [`w03_11_polymer_brushes.py`](w03_11_polymer_brushes.py) | Polymer brushes: Alexander-de Gennes h ~ N sigma^(1/3), PEG stealth layers | polyphys only |
| [`w03_12_confined_chains_slit_tube.py`](w03_12_confined_chains_slit_tube.py) | Chains confined in a slit or a tube (de Gennes blobs), DNA in nanochannels | polyphys only |
| [`w03_lab1_random_walks_vs_saw.py`](w03_lab1_random_walks_vs_saw.py) | **Lab Assignment #1:** random walks vs. self-avoiding walks, attrition, Rosenbluth sampling, nu | numpy, matplotlib |

Run a script from this folder, e.g. `python w03_03_flory_theory_swollen_chain.py`. Figures are saved as PNG files
in the current directory. The lab takes ~20 s; `POLYPHYS_QUICK=1 python w03_lab1_random_walks_vs_saw.py` gives a
fast, coarse run. The lab report questions are listed in the lab script's docstring.

## Suggested student exercises

1. Repeat the Flory minimisation of `w03_03` with a three-body term w N^3 / R^6 and v < 0. Show that the minimum
   gives R ~ N^(1/3) and compare with `globule_size`.
2. Using `w03_06`, find the lowest temperature at which a 10^7 g/mol polystyrene chain in cyclohexane contains at
   least 10 thermal blobs. What apparent exponent would R_g(M) data measured at that temperature give?
3. In the lab script, replace Rosenbluth growth by naive sampling (generate random walks and keep only the
   self-avoiding ones). Up to what N can you go in one minute, and does nu agree with the Rosenbluth value?
