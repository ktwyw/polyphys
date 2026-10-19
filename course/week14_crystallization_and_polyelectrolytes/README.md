# Week 14 - Crystallisation and polyelectrolytes

**Syllabus:** Which polymers crystallise; degree of crystallinity from density and DSC; crystallisation kinetics
(Avrami, spherulite growth, Lauritzen-Hoffman); lamellar thickness and melting (Gibbs-Thomson, Hoffman-Weeks);
melting-point depression by diluents and comonomers. Charged polymers: Bjerrum and Debye lengths, Manning
counterion condensation, electrostatic persistence length (OSF) and Donnan equilibrium.

**Course learning outcomes:** CLO 1, 2, 5  |  **Assessment:** HW-9

**Reading:** Hiemenz & Lodge, Chapter 13. Strobl, *The Physics of Polymers*, Chapter 4. Flory, *Principles of
Polymer Chemistry*, Chapter XIII (melting-point depression, ionic networks). Dobrynin & Rubinstein, *Prog. Polym.
Sci.* 30, 1049 (2005) (polyelectrolytes).

## Learning objectives

- Explain which chain structures crystallise and why a semicrystalline polymer has both Tg and Tm.
- Compute the degree of crystallinity from density and from DSC, and explain why the two differ.
- Fit isothermal crystallisation data with the Avrami equation and connect the constant k to the spherulite
  growth rate and nucleation density.
- Relate lamellar thickness to melting point (Gibbs-Thomson) and obtain T_m^0 by Hoffman-Weeks extrapolation.
- Explain the bell-shaped growth rate G(T) with the Lauritzen-Hoffman theory and extract K_g from an LH plot.
- Apply the Flory equations for melting-point depression by a diluent and by non-crystallisable comonomers.
- Compute Bjerrum and Debye lengths, Manning condensed fractions, OSF persistence lengths and Donnan partitioning.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w14_01_which_polymers_crystallise.py`](w14_01_which_polymers_crystallise.py) | Which polymers crystallise? Tg/Tm and the two-thirds rule | polyphys only |
| [`w14_02_crystallinity_density_and_dsc.py`](w14_02_crystallinity_density_and_dsc.py) | Degree of crystallinity from density and from DSC | polyphys only |
| [`w14_03_avrami_kinetics_fit.py`](w14_03_avrami_kinetics_fit.py) | Avrami analysis of an isothermal DSC experiment (illustrative iPP data) | polyphys only |
| [`w14_04_spherulite_growth.py`](w14_04_spherulite_growth.py) | Spherulite growth rate, nucleation density and the Avrami constant | polyphys only |
| [`w14_05_gibbs_thomson_lamellae.py`](w14_05_gibbs_thomson_lamellae.py) | Lamellar thickness and the Gibbs-Thomson equation (PE) | polyphys only |
| [`w14_06_hoffman_weeks_extrapolation.py`](w14_06_hoffman_weeks_extrapolation.py) | Equilibrium melting point by Hoffman-Weeks extrapolation (iPP) | polyphys only |
| [`w14_07_lauritzen_hoffman_growth.py`](w14_07_lauritzen_hoffman_growth.py) | The Lauritzen-Hoffman growth-rate bell curve and the LH plot | polyphys only |
| [`w14_08_melting_point_depression.py`](w14_08_melting_point_depression.py) | Melting-point depression by a diluent, comonomers and chain ends | polyphys only |
| [`w14_09_bjerrum_and_debye_lengths.py`](w14_09_bjerrum_and_debye_lengths.py) | The two electrostatic lengths: Bjerrum and Debye | polyphys only |
| [`w14_10_manning_condensation_dna.py`](w14_10_manning_condensation_dna.py) | Manning counterion condensation on DNA and other polyions | polyphys only |
| [`w14_11_electrostatic_persistence_length.py`](w14_11_electrostatic_persistence_length.py) | Electrostatic stiffening: the OSF persistence length of DNA and NaPSS | polyphys only |
| [`w14_12_donnan_equilibrium.py`](w14_12_donnan_equilibrium.py) | Donnan equilibrium: salt exclusion, swelling pressure and osmometry | polyphys only |

Run a script from this folder, e.g. `python w14_03_avrami_kinetics_fit.py`. Figures are saved as PNG files
in the current directory.

## Suggested student exercises

1. In `w14_03`, narrow the fit window to 10 % < X < 60 % and then widen it to 1 % < X < 95 %. How do n and
   t_1/2 change, and which window would you report?
2. Combine `w14_05` and `w14_07`: for iPP crystallised at 120, 130 and 140 degC, predict l*, the melting
   point of those lamellae, and the time to fill a 2 mm part with 20 um spherulites.
3. A polyacrylate superabsorbent (c_p = 0.2 M) is tested in 0.9 % saline. By how much does the Donnan pressure
   fall relative to deionised water, and how does the OSF persistence length of its chains change?
