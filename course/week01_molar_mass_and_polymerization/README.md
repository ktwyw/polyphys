# Week 1 - Molar mass and polymerisation

**Syllabus:** What makes a molecule a polymer; number-, weight- and z-average molar masses and dispersity;
molar-mass distributions (Flory, Poisson, Schulz-Zimm, log-normal); step-growth (Carothers) and chain-growth
(radical) polymerisation; gelation; copolymer composition; measuring molar mass (end groups, light scattering, SEC).

**Course learning outcomes:** CLO 1, 5  |  **Assessment:** HW-1

**Reading:** Rubinstein & Colby (R&C), Chapter 1 and Section 6.1. Hiemenz & Lodge, Chapters 1-5 and Section 9.7.
Odian, *Principles of Polymerization*, Chapters 2, 3 and 6.

## Learning objectives

- Compute M_n, M_w, M_z and the dispersity of a mixture and explain which experiment measures which average.
- Derive and use the Flory most-probable and Poisson distributions and recognise their dispersities (2 and ~1 + 1/X_n).
- Apply the Carothers equation, stoichiometric imbalance and the Flory-Stockmayer gel point to step-growth polymerisation.
- Relate initiator concentration, rate and chain length in free-radical polymerisation, including chain transfer.
- Predict copolymer composition (Mayo-Lewis) and its drift with conversion.
- Turn a calibrated SEC trace into molar-mass averages without confusing weight and number fractions.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w01_01_what_is_a_polymer.py`](w01_01_what_is_a_polymer.py) | What makes a molecule a polymer? Degree of polymerisation and size of common chains | polyphys only |
| [`w01_02_molar_mass_averages.py`](w01_02_molar_mass_averages.py) | Number, weight and z averages of a mixture of standards | polyphys only |
| [`w01_03_end_groups_vs_light_scattering.py`](w01_03_end_groups_vs_light_scattering.py) | M_n from end-group analysis, M_w from light scattering | polyphys only |
| [`w01_04_flory_most_probable_distribution.py`](w01_04_flory_most_probable_distribution.py) | The Flory (most probable) distribution of step growth | polyphys only |
| [`w01_05_poisson_living_polymerization.py`](w01_05_poisson_living_polymerization.py) | The Poisson distribution of living polymerisation | polyphys only |
| [`w01_06_distribution_shapes.py`](w01_06_distribution_shapes.py) | Shapes of molar-mass distributions (Schulz-Zimm, log-normal, Poisson) | matplotlib |
| [`w01_07_carothers_and_stoichiometry.py`](w01_07_carothers_and_stoichiometry.py) | Carothers equation and stoichiometric control of X_n | polyphys only |
| [`w01_08_time_to_reach_conversion.py`](w01_08_time_to_reach_conversion.py) | How long does a polyesterification take? | polyphys only |
| [`w01_09_gelation_flory_stockmayer.py`](w01_09_gelation_flory_stockmayer.py) | Gelation and the Flory-Stockmayer gel point | polyphys only |
| [`w01_10_radical_kinetics_and_chain_transfer.py`](w01_10_radical_kinetics_and_chain_transfer.py) | Free-radical kinetics, kinetic chain length and the Mayo equation | polyphys only |
| [`w01_11_copolymer_composition_drift.py`](w01_11_copolymer_composition_drift.py) | Mayo-Lewis copolymer composition and its drift with conversion (S/MMA vs. S/VAc) | polyphys only |
| [`w01_12_sec_trace_to_averages.py`](w01_12_sec_trace_to_averages.py) | From a calibrated SEC (GPC) trace to M_n, M_w and M_z | polyphys only |

Run a script from this folder, e.g. `python w01_02_molar_mass_averages.py`. Figures are saved as PNG files
in the current directory.

## Suggested student exercises

1. Mix equal masses of two Flory-distributed polymers with M_n = 20 and 200 kg/mol: predict M_n, M_w and D by hand,
   then check with `Distribution.mixed_with`.
2. A nylon-6,6 producer wants M_n = 15 kg/mol at p = 0.995. How much acetic acid (monofunctional) per mole of
   adipic acid must be added? Use `monofunctional_ratio` and `carothers`.
3. In `w01_12`, broaden the RI peak (width 0.55 -> 0.9 mL) and shift it to 17 mL. How do M_n, M_w and D change,
   and which slices of the chromatogram fall outside the calibration range?
