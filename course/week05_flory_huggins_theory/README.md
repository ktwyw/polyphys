# Week 5 - Flory-Huggins theory of polymer solutions

**Syllabus:** Lattice model and entropy of mixing for small molecules and polymers; the Flory-Huggins free
energy and its curvature; the interaction parameter chi from solubility parameters and its temperature
dependence (UCST and LCST); critical point, spinodal and binodal (common tangent); lever rule and phase
diagrams; Shultz-Flory determination of the theta temperature; chemical potential and osmotic pressure;
fractionation by precipitation.

**Course learning outcomes:** CLO 1, 2  |  **Assessment:** HW-4

**Reading:** Rubinstein & Colby (R&C), Chapter 4 (Sections 4.1-4.5). Hiemenz & Lodge, Chapter 7.
Flory, *Principles of Polymer Chemistry* (1953), Chapters XII-XIII.

## Learning objectives

- Derive the Flory-Huggins entropy of mixing from lattice counting and explain why it is ~1/N smaller for polymers.
- Distinguish "f < 0" from thermodynamic stability (f'' > 0), and compute spinodal and binodal compositions.
- Estimate chi from Hildebrand solubility parameters and recognise when the estimate fails.
- Use chi(T) = A + B/T to locate theta, UCST and LCST behaviour and the critical temperature of a given molar mass.
- Apply the lever rule to a quenched solution and explain why precipitation purifies and fractionates polymers.
- Extract theta and psi from critical temperatures with a Shultz-Flory plot.
- Derive the osmotic pressure and its virial expansion from the Flory-Huggins free energy.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w05_01_lattice_entropy_of_mixing.py`](w05_01_lattice_entropy_of_mixing.py) | The lattice model and the entropy of mixing (small molecules, solutions, blends) | polyphys only |
| [`w05_02_mixing_free_energy_and_curvature.py`](w05_02_mixing_free_energy_and_curvature.py) | The Flory-Huggins free energy of mixing and its curvature | polyphys only |
| [`w05_03_chi_from_solubility_parameters.py`](w05_03_chi_from_solubility_parameters.py) | Estimating chi from Hildebrand solubility parameters | polyphys only |
| [`w05_04_chi_temperature_ucst_lcst.py`](w05_04_chi_temperature_ucst_lcst.py) | chi(T) = A + B/T - upper and lower critical solution temperatures | polyphys only |
| [`w05_05_critical_point_vs_n.py`](w05_05_critical_point_vs_n.py) | The critical point phi_c and chi_c versus chain length | polyphys only |
| [`w05_06_spinodal.py`](w05_06_spinodal.py) | The spinodal - the limit of local stability | polyphys only |
| [`w05_07_binodal_common_tangent.py`](w05_07_binodal_common_tangent.py) | The binodal by the common-tangent construction (`FloryHuggins.binodal`) | polyphys only |
| [`w05_08_lever_rule.py`](w05_08_lever_rule.py) | The lever rule - how much of each phase forms (PS/cyclohexane) | polyphys only |
| [`w05_09_phase_diagram_figure.py`](w05_09_phase_diagram_figure.py) | Phase diagram of a polymer solution: chi-phi and T-phi (figure) | matplotlib |
| [`w05_10_shultz_flory_plot.py`](w05_10_shultz_flory_plot.py) | The Shultz-Flory plot - theta and psi from critical temperatures | polyphys only |
| [`w05_11_chemical_potential_and_osmotic_pressure.py`](w05_11_chemical_potential_and_osmotic_pressure.py) | Solvent chemical potential and osmotic pressure from Flory-Huggins | polyphys only |
| [`w05_12_fractionation_by_precipitation.py`](w05_12_fractionation_by_precipitation.py) | Fractionating a polydisperse polymer by precipitation | polyphys only |

Run a script from this folder, e.g. `python w05_07_binodal_common_tangent.py`. Figures are saved as PNG files
in the current directory.

## Suggested student exercises

1. Poly(vinyl acetate) has delta ~ 19.2 MPa^1/2. Using the approach of `w05_03`, rank methanol, acetone, toluene
   and n-hexane as solvents and compare with what you can find in a polymer handbook.
2. For PS of 200 kg/mol in cyclohexane, compute phi_c and T_c with the library chi(T), then the binodal at
   T_c - 5 K and the lever-rule fractions for an overall phi_0 = 0.03. Which phase is larger?
3. Repeat `w05_12` with N = 1000 and N = 4000 (same N_w ratio) and with phi_0 = 0.03 instead of 0.01. Does
   fractionation become more or less selective, and why?
