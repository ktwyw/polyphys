# Week 9 - Polymer blends, interfaces and block copolymers

**Syllabus:** Flory-Huggins theory of polymer blends: why long chains rarely mix, binodal and spinodal, UCST and
LCST phase diagrams, nucleation versus spinodal decomposition. Measuring chi by small-angle neutron scattering
(RPA). Interfaces between immiscible polymers (Helfand-Tagami) and compatibilisation. Block copolymers:
microphase separation, the Leibler mean-field theory, morphologies and domain-size scaling.

**Course learning outcomes:** CLO 2, 5  |  **Assessment:** HW-5

**Reading:** R&C Chapter 4 (Sections 4.1-4.7 and problems on block copolymers). Hiemenz & Lodge, Sections 7.3-7.7
and 8.8. Strobl, "The Physics of Polymers", Ch. 3. Bates & Fredrickson, *Physics Today* 52(2), 32 (1999).

## Learning objectives

- Explain why the entropy of mixing per site falls as 1/N and why chi_c = 2/N makes most polymer pairs immiscible.
- Construct binodal and spinodal curves in the chi-phi and T-phi planes for symmetric and asymmetric blends (UCST and LCST).
- Tell nucleation and growth from spinodal decomposition, and estimate the initial pattern size from the quench depth.
- Extract chi(T) and the spinodal temperature from SANS data with the random-phase approximation.
- Estimate interfacial width and tension, and the amount of block copolymer needed to compatibilise a blend.
- Use Leibler's theory (`(chi N)_s = 10.495`, `q* R_g = 1.946`) and the strong-segregation `N^(2/3)` law to predict
  the order-disorder transition, morphology and period of a diblock copolymer.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w09_01_why_polymers_do_not_mix.py`](w09_01_why_polymers_do_not_mix.py) | Why polymers do not mix: mixing entropy per site and chi_c = 2/N | polyphys only |
| [`w09_02_blend_free_energy_and_phase_diagram.py`](w09_02_blend_free_energy_and_phase_diagram.py) | Blend free energy and the chi-phi phase diagram (binodal, spinodal, critical point) | matplotlib |
| [`w09_03_asymmetric_blends.py`](w09_03_asymmetric_blends.py) | Asymmetric blends (N_A != N_B): shifted critical point, skewed coexistence | polyphys only |
| [`w09_04_ucst_ps_pmma_vs_n.py`](w09_04_ucst_ps_pmma_vs_n.py) | UCST phase diagram of PS/PMMA versus chain length | matplotlib |
| [`w09_05_rpa_sans_chi.py`](w09_05_rpa_sans_chi.py) | RPA structure factor and chi(T) from illustrative SANS data; spinodal by extrapolation | polyphys only |
| [`w09_06_decomposition_and_quench_depth.py`](w09_06_decomposition_and_quench_depth.py) | Stable, metastable and unstable blends; fastest-growing wavelength versus quench depth | polyphys only |
| [`w09_07_interfacial_width_and_tension.py`](w09_07_interfacial_width_and_tension.py) | Interfacial width and tension (Helfand-Tagami) with the finite-N correction | polyphys only |
| [`w09_08_compatibilisers_and_microphase_separation.py`](w09_08_compatibilisers_and_microphase_separation.py) | Why diblocks microphase separate (chi N = 4 vs 10.5) and how much compatibiliser a blend needs | polyphys only |
| [`w09_09_leibler_spinodal_and_peak.py`](w09_09_leibler_spinodal_and_peak.py) | Leibler's RPA: `(chi N)_s(f)`, the correlation-hole peak `q*`, and `T_ODT` of PS-PI with fluctuation correction | polyphys only |
| [`w09_10_morphology_map.py`](w09_10_morphology_map.py) | Diblock morphology map versus f and chi N (spheres, cylinders, gyroid, lamellae) | numpy, matplotlib |
| [`w09_11_lamellar_period_scaling.py`](w09_11_lamellar_period_scaling.py) | Lamellar period: strong-segregation N^(2/3) chi^(1/6) from minimising F(d) vs weak-segregation N^(1/2) | polyphys only |
| [`w09_12_blend_phase_diagram_figure.py`](w09_12_blend_phase_diagram_figure.py) | A complete blend phase diagram: chi-phi with shaded regions and a PS/PVME-like LCST diagram with quenches | numpy, matplotlib |

Run a script from this folder, e.g. `python w09_05_rpa_sans_chi.py`. Figures are saved as PNG files in the
current directory. Data labelled *illustrative* are generated from the model with added noise, not measured.

## Suggested student exercises

1. In `w09_05`, double the noise level and use only three temperatures: how precisely can you still locate the
   spinodal temperature? Which q range carries most of the information about chi?
2. Using `w09_07` and `w09_08`, estimate the diblock loading needed to keep 0.5 um PMMA droplets stable in PS at
   200 degC, and compare the diblock period from `w09_11` with the interfacial width.
3. A symmetric PS-PMMA diblock (chi = 0.028 + 3.9/T) is to form lamellae of 20 nm period for lithography. Find the
   required N, check that chi N exceeds the ODT at 450 K (`w09_09`), and decide whether the system is weakly or
   strongly segregated.
