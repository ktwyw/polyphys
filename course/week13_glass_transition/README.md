# Week 13 - The glass transition

**Syllabus:** The glass transition as a kinetic freezing of segmental motion: dilatometry and DSC, cooling-rate
dependence, free volume (Doolittle) and the WLF/VFT equations, fragility; Tg versus molar mass (Flory-Fox), blend
and copolymer composition (Fox, Gordon-Taylor), plasticisers, chain structure and crosslinking; physical ageing
and the viscosity near Tg.

**Course learning outcomes:** CLO 4, 5  |  **Assessment:** HW-8

**Reading:** Hiemenz & Lodge, Chapter 12. Rubinstein & Colby (R&C), Chapter 8 (temperature dependence and WLF).
Strobl, Chapter 6. Ferry, *Viscoelastic Properties of Polymers*, Chapter 11. Angell, *Science* 267, 1924 (1995).

## Learning objectives

- Determine Tg from dilatometric and DSC data (two-slope intersection; onset, midpoint, endset) and explain why
  the value depends on the cooling rate.
- Derive the WLF equation from the Doolittle free-volume equation and convert between WLF and VFT parameters.
- Compute and interpret the fragility index m and place polymers on an Angell plot.
- Predict Tg of oligomers (Flory-Fox), miscible blends, random copolymers and plasticised polymers (Fox,
  Gordon-Taylor) and size a plasticiser or comonomer content for a target Tg.
- Relate Tg to chain stiffness, side-group bulk, tacticity and crosslink density.
- Describe physical ageing with a KWW stretched exponential and explain the 1e12 Pa s convention for Tg.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w13_01_dilatometry_what_is_tg.py`](w13_01_dilatometry_what_is_tg.py) | What is Tg? Dilatometry of PS, two-slope fit and the Simha-Boyer rules | polyphys only |
| [`w13_02_cooling_rate_dependence.py`](w13_02_cooling_rate_dependence.py) | Tg depends on the cooling rate: Arrhenius tangent versus WLF, slow DSC to flash DSC | polyphys only |
| [`w13_03_free_volume_doolittle_wlf.py`](w13_03_free_volume_doolittle_wlf.py) | Free volume, the Doolittle equation and WLF (f_g ~ 2.5 %, alpha_f ~ 4.8e-4 1/K) | polyphys only |
| [`w13_04_wlf_vft_fragility.py`](w13_04_wlf_vft_fragility.py) | WLF versus VFT and the fragility of glass formers (Angell-plot data) | polyphys only |
| [`w13_05_flory_fox_molar_mass.py`](w13_05_flory_fox_molar_mass.py) | Tg versus molar mass: Flory-Fox fit to illustrative PS standards | polyphys only |
| [`w13_06_fox_gordon_taylor_blends.py`](w13_06_fox_gordon_taylor_blends.py) | Tg of miscible blends (PS/PPO) and random copolymers (S/BA latex) | polyphys only |
| [`w13_07_plasticised_pvc.py`](w13_07_plasticised_pvc.py) | Plasticising PVC with DOP: Tg versus phr and plasticiser sizing | polyphys only |
| [`w13_08_tg_structure_and_crosslinking.py`](w13_08_tg_structure_and_crosslinking.py) | What sets Tg? Chain stiffness, side groups, tacticity and crosslinking | polyphys only |
| [`w13_09_physical_ageing_kww.py`](w13_09_physical_ageing_kww.py) | Physical ageing and the KWW stretched exponential | polyphys only |
| [`w13_10_dsc_heat_capacity_step.py`](w13_10_dsc_heat_capacity_step.py) | Reading Tg from a DSC heat-capacity step; rigid amorphous fraction | polyphys only |
| [`w13_11_viscosity_near_tg.py`](w13_11_viscosity_near_tg.py) | Viscosity near Tg and the 1e12 Pa s definition | polyphys only |
| [`w13_12_glass_transition_figure.py`](w13_12_glass_transition_figure.py) | The glass transition in four panels (summary figure) | numpy, matplotlib |

Run a script from this folder, e.g. `python w13_01_dilatometry_what_is_tg.py`. Figures are saved as PNG files
in the current directory.

## Suggested student exercises

1. In `w13_01`, add a second data set cooled at 100 K/min (shift Tg with `tg_cooling_rate`) and check that the
   two-slope fit recovers the shift of ~3 K.
2. Use `fit_wlf` on shift factors read from a master curve of your Lab 3 rheology data and compute C1, C2, f_g
   and the fragility m. Is your polymer more or less fragile than PS?
3. A PMMA sheet must stay rigid at 80 degC but contains 3 wt% residual MMA monomer (Tg ~ 167 K). Use the Fox
   equation to decide whether it passes, and how far the residual monomer must be reduced.
