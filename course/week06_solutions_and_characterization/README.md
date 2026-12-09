# Week 6 - Polymer solutions and molar-mass characterisation

**Syllabus:** Osmotic pressure and the virial expansion, A_2 from chi; membrane osmometry; the overlap
concentration; semidilute solutions - correlation length, concentration blobs and des Cloizeaux's law;
static light scattering and the Zimm plot; Guinier and Debye form factors; dynamic light scattering and
R_g/R_h; intrinsic viscosity, Flory-Fox and Mark-Houwink; size-exclusion chromatography and universal
calibration; end-group analysis versus other methods. Laboratory: dilute-solution viscometry.

**Course learning outcomes:** CLO 1, 2, 5  |  **Assessment:** Lab Assignment #2

**Reading:** Rubinstein & Colby (R&C), Section 1.7, Section 2.8 and Chapter 5; Chapter 8 for hydrodynamic radius and
intrinsic viscosity. Hiemenz & Lodge, Chapters 7, 8 and 9. de Gennes, *Scaling Concepts in Polymer Physics*, Chapter III.

## Learning objectives

- Relate A_2 to chi and solvent quality, and extract M_n and A_2 from osmotic-pressure data.
- Estimate `c*` for a given polymer and molar mass and decide whether a solution is dilute or semidilute.
- Use the blob picture to derive the semidilute correlation length, chain size and Pi ~ c^(9/4) independent of M.
- Analyse static light-scattering data with a Zimm plot (M_w, R_g, A_2) and know the q range where Guinier holds.
- Convert DLS diffusion coefficients into R_h and use R_g/R_h as a shape and solvent-quality indicator.
- Measure [eta] by Huggins/Kraemer extrapolation and convert it to M_v (Mark-Houwink) and a coil size (Flory-Fox).
- Apply universal calibration in SEC and choose the right technique for the molar-mass average required.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w06_01_osmotic_virial_and_a2_from_chi.py`](w06_01_osmotic_virial_and_a2_from_chi.py) | Virial expansion of the osmotic pressure and A_2 from chi | polyphys only |
| [`w06_02_membrane_osmometry.py`](w06_02_membrane_osmometry.py) | Membrane osmometry - M_n and A_2 from a dilution series | polyphys only |
| [`w06_03_overlap_concentration_ps.py`](w06_03_overlap_concentration_ps.py) | The overlap concentration `c*` of polystyrene | polyphys only |
| [`w06_04_semidilute_correlation_length_and_pressure.py`](w06_04_semidilute_correlation_length_and_pressure.py) | Semidilute correlation length and des Cloizeaux's law Pi ~ c^(9/4) | polyphys only |
| [`w06_05_concentration_blobs.py`](w06_05_concentration_blobs.py) | The concentration-blob picture of a semidilute solution | polyphys only |
| [`w06_06_zimm_plot.py`](w06_06_zimm_plot.py) | Static light scattering and the Zimm plot (`fit_zimm`) | matplotlib |
| [`w06_07_guinier_and_debye_form_factor.py`](w06_07_guinier_and_debye_form_factor.py) | The form factor of a coil - Guinier and Debye | polyphys only |
| [`w06_08_dls_hydrodynamic_radius.py`](w06_08_dls_hydrodynamic_radius.py) | Dynamic light scattering - R_h and the ratio R_g/R_h | polyphys only |
| [`w06_09_intrinsic_viscosity_flory_fox.py`](w06_09_intrinsic_viscosity_flory_fox.py) | Intrinsic viscosity and the Flory-Fox equation | polyphys only |
| [`w06_10_mark_houwink_solvent_quality.py`](w06_10_mark_houwink_solvent_quality.py) | Mark-Houwink exponents and solvent quality | polyphys only |
| [`w06_11_sec_universal_calibration.py`](w06_11_sec_universal_calibration.py) | SEC universal calibration - true molar masses of PMMA | polyphys only |
| [`w06_12_end_groups_vs_other_methods.py`](w06_12_end_groups_vs_other_methods.py) | End-group analysis versus the other molar-mass methods | polyphys only |
| [`w06_lab2_dilute_solution_viscometry.py`](w06_lab2_dilute_solution_viscometry.py) | **Lab Assignment #2:** Ubbelohde viscometry - Huggins/Kraemer plots, [eta] and M_v | matplotlib |

Run a script from this folder, e.g. `python w06_06_zimm_plot.py`. Figures are saved as PNG files in the current
directory. For Lab Assignment #2, replace the illustrative flow times in `DATA` and `t0_runs` with your own
measurements; the script prints the full analysis table and saves `lab2_viscometry.png` for the report.

## Suggested student exercises

1. Osmometry of a PMMA sample in toluene at 25 degC gives Pi/c = 15.2, 17.1, 19.0 and 20.9 Pa L/g at c = 2, 4, 6
   and 8 g/L. Find M_n and A_2 with `osmotic_molar_mass`, and estimate chi from A_2 (V_1 = 106.8 mL/mol,
   v_bar = 0.81 mL/g).
2. In `w06_06`, drop the 135 and 150 degree data and repeat the Zimm analysis. How do M_w and R_g change, and why?
3. Using `w06_lab2`, how large an error in t_0 (in seconds) produces a 5 % error in M_v? What does this imply for
   temperature control of the viscometer bath?
