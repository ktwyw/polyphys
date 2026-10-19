# Examples

Fifty self-contained, runnable worked examples. Each script prints its
results as tables with units and explains what they mean; some also save a
figure. Run one with

```bash
python examples/01_polymer_database.py
```

or run all 50 (figures go to `examples/output/`):

```bash
python examples/run_all.py
```

Scripts marked 📈 draw a figure. Those marked *(required)* need
`pip install -e ".[examples]"` (numpy and matplotlib); the others skip the plot
if matplotlib is missing. Every other script uses the standard library only.

## Polymer database and molar mass

| # | Script | What it shows |
|---|---|---|
| 01 | `01_polymer_database.py` | Kuhn length, C∞, M_e, tube diameter, Mark-Houwink and χ parameters of common polymers |
| 02 | `02_molar_mass_averages.py` | M_n, M_w, M_z and dispersity of a mixture and of a GPC-like histogram |
| 03 | `03_flory_vs_poisson_distributions.py` 📈 | Most-probable (step-growth) vs. Poisson (living) distributions at the same X_n |
| 04 | `04_carothers_and_stoichiometry.py` | Carothers equation: conversion, stoichiometric imbalance and reaction time |
| 05 | `05_gelation.py` | Flory-Stockmayer gel point of a branched step-growth polymerisation |
| 06 | `06_radical_kinetics.py` | Free-radical polymerisation: rate, kinetic chain length, chain transfer (Mayo) |
| 07 | `07_copolymer_composition.py` 📈 | Mayo-Lewis curves, azeotropes and composition drift with conversion |

## Chain statistics

| # | Script | What it shows |
|---|---|---|
| 08 | `08_chain_dimensions_of_common_polymers.py` | Unperturbed R_0 and R_g of common polymers at several molar masses |
| 09 | `09_freely_rotating_vs_hindered.py` | Freely jointed, freely rotating and hindered-rotation chain models |
| 10 | `10_end_to_end_distribution.py` 📈 | The Gaussian end-to-end distribution of an ideal chain |
| 11 | `11_worm_like_chain_dna.py` | Worm-like chain from rigid rod to random coil, with DNA as the example |
| 12 | `12_random_walk_simulation.py` 📈 *(required)* | Random walks vs. self-avoiding walks by simulation; the Flory exponent |
| 13 | `13_solvent_quality_and_chain_size.py` | Excluded volume, thermal blobs and the size of a real chain |
| 14 | `14_flory_expansion_factor.py` | Flory expansion factor α near the theta temperature |
| 15 | `15_force_extension_models.py` 📈 *(required)* | Force-extension curves of Gaussian, freely jointed and worm-like chains |

## Solutions and phase behaviour

| # | Script | What it shows |
|---|---|---|
| 16 | `16_flory_huggins_free_energy.py` | Flory-Huggins free energy of mixing: why long chains are hard to dissolve |
| 17 | `17_chemical_potential_and_osmotic_pressure.py` | Solvent chemical potential, osmotic pressure and A_2 from Flory-Huggins theory |
| 18 | `18_critical_point_and_theta_temperature.py` | Critical temperature vs. chain length and the theta temperature (Shultz-Flory plot) |
| 19 | `19_phase_diagram_polymer_solution.py` 📈 *(required)* | Binodal and spinodal of polystyrene in cyclohexane vs. temperature |
| 20 | `20_lever_rule_fractionation.py` | Lever rule after a quench; fractionation of a polydisperse sample |
| 22 | `22_overlap_concentration_and_semidilute_blobs.py` | Overlap concentration, correlation blobs and semidilute osmotic pressure |

## Characterisation

| # | Script | What it shows |
|---|---|---|
| 21 | `21_osmometry_and_second_virial.py` | Membrane osmometry: M_n and the second virial coefficient |
| 23 | `23_intrinsic_viscosity_huggins_kraemer.py` | Intrinsic viscosity by Huggins and Kraemer extrapolation |
| 24 | `24_mark_houwink_and_universal_calibration.py` | Mark-Houwink relation, viscosity-average M_v and universal SEC calibration |
| 25 | `25_zimm_plot_light_scattering.py` 📈 *(required)* | Static light scattering: a Zimm plot gives M_w, R_g and A_2 |
| 26 | `26_dynamic_light_scattering_rg_rh.py` | Dynamic light scattering: hydrodynamic radius and the shape ratio R_g/R_h |
| 27 | `27_sec_calibration_and_molar_mass_distribution.py` | SEC calibration with narrow standards; M_n, M_w, M_z of a sample |

## Networks

| # | Script | What it shows |
|---|---|---|
| 28 | `28_rubber_stress_strain_models.py` 📈 *(required)* | Uniaxial tension: affine, phantom, Mooney-Rivlin and finite extensibility |
| 29 | `29_crosslink_density_from_modulus_and_swelling.py` | Crosslink density from the modulus and from Flory-Rehner swelling |
| 30 | `30_thermoelastic_inversion.py` | Thermoelastic inversion and the energetic fraction f_e/f of rubber |

## Dynamics and rheology

| # | Script | What it shows |
|---|---|---|
| 31 | `31_rouse_and_zimm_scaling.py` | Rouse vs. Zimm dynamics of a chain in dilute solution |
| 32 | `32_reptation_estimates_for_melts.py` | Tube diameter, relaxation times, viscosity and diffusion of PS, PE, PI and PDMS melts |
| 33 | `33_plateau_modulus_and_entanglement_mass.py` | Plateau modulus, entanglement molar mass and tube diameter; the packing-length correlation |
| 34 | `34_melt_viscosity_vs_molar_mass.py` 📈 *(required)* | η_0 ~ M (Rouse) below M_c and ~ M^3.4 above, for PS at 180 °C; comparison with reptation |
| 35 | `35_maxwell_and_kelvin_voigt_models.py` | Stress relaxation, creep, G′ and G″ of the Maxwell, Kelvin-Voigt and Zener models |
| 36 | `36_generalized_maxwell_prony_fit.py` 📈 *(required)* | Prony-series fit of G(t) data, then G′(ω), G″(ω), η_0 and J_e⁰ |
| 37 | `37_boltzmann_superposition_step_strains.py` | Boltzmann superposition for strain steps and a ramp-and-hold history |
| 38 | `38_time_temperature_superposition_master_curve.py` 📈 *(required)* | Shifting isotherms into a master curve; WLF fit of the shift factors |

## Glass transition and crystallisation

| # | Script | What it shows |
|---|---|---|
| 39 | `39_wlf_vft_and_fragility.py` | WLF ↔ VFT conversion, free volume and the fragility index of several polymers |
| 40 | `40_tg_of_blends_and_plasticisers.py` | Fox and Gordon-Taylor equations; PS/PPO blends and DOP-plasticised PVC |
| 41 | `41_tg_vs_molar_mass_flory_fox.py` | T_g(M_n) = T_g,∞ − K/M_n for polystyrene; free volume per chain end |
| 42 | `42_crystallinity_dsc_and_density.py` | Crystallinity of PE and PET samples by density and by DSC |
| 43 | `43_avrami_kinetics_fit.py` 📈 *(required)* | Avrami analysis of isothermal DSC data: n, k and half-time at three T_c |
| 44 | `44_lamellar_thickness_and_melting.py` | Gibbs-Thomson, Hoffman-Weeks extrapolation and Lauritzen-Hoffman growth of PE |

## Blends, copolymers, interfaces, polyelectrolytes and scattering

| # | Script | What it shows |
|---|---|---|
| 45 | `45_blend_miscibility_and_phase_diagram.py` | χ(T) of PS/PMMA (UCST) and PS/PVME (LCST); critical point vs. N; phase diagram |
| 46 | `46_block_copolymer_microphase_separation.py` | Leibler spinodal, morphologies, ODT of PS-PI and the domain period vs. N |
| 47 | `47_polymer_interfaces.py` | Helfand-Tagami width and tension, finite-N broadening, compatibiliser coverage |
| 48 | `48_polyelectrolyte_dna_manning.py` | Bjerrum and Debye lengths, Manning condensation, DNA persistence length vs. salt |
| 49 | `49_scattering_form_factors.py` 📈 *(required)* | Coil, sphere and rod form factors; Guinier, Zimm and Kratky representations |

## Practice

| # | Script | What it shows |
|---|---|---|
| 50 | `50_uncertainty_in_molar_mass_estimates.py` | Monte Carlo error propagation for viscometry (M_v) and osmometry (M_n) |

> Data labelled *illustrative* (synthetic DSC runs, rheometer isotherms,
> sample densities, light-scattering intensities) are generated from the
> models with realistic parameters and noise for teaching; replace them with
> your own measurements.
