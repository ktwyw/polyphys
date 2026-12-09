# Week 2 - Ideal chains

**Syllabus:** Conformations of an ideal chain: freely jointed, freely rotating and hindered-rotation models;
rotational isomeric states; the characteristic ratio C_inf and the Kuhn monomer; the Gaussian end-to-end
distribution; radius of gyration of linear, ring and star polymers; the worm-like chain and the persistence
length; fractal dimension, pervaded volume and overlap; the entropic spring.

**Course learning outcomes:** CLO 1, 3  |  **Assessment:** HW-2

**Reading:** Rubinstein & Colby (R&C), Chapter 2 (and Sections 1.5-1.6). Hiemenz & Lodge, Chapter 6.
Flory, *Statistical Mechanics of Chain Molecules*, Chapters 1-3.

## Learning objectives

- Derive <R^2> for the freely jointed and freely rotating chains and explain why torsional preferences raise C_inf.
- Map any flexible polymer onto an equivalent freely jointed chain of N Kuhn monomers of length b.
- Use the Gaussian end-to-end distribution and the radius of gyration of linear, ring and star chains.
- Describe semiflexible polymers with the worm-like chain and the persistence length l_p = b/2.
- Explain the fractal (D = 2) structure of an ideal coil and its consequences: pervaded volume, overlap concentration.
- Show that an ideal chain is an entropic spring with k = 3 k_B T / (N b^2), and extract C_inf from measured R_g.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w02_01_freely_jointed_chain.py`](w02_01_freely_jointed_chain.py) | The freely jointed chain, <R^2> = n l^2, applied to polyethylene | polyphys only |
| [`w02_02_freely_rotating_chain.py`](w02_02_freely_rotating_chain.py) | Fixed bond angles: the freely rotating chain, C_n and C_inf | polyphys only |
| [`w02_03_rotational_isomeric_states.py`](w02_03_rotational_isomeric_states.py) | Hindered rotation, trans/gauche energies and the temperature dependence of C_inf | polyphys only |
| [`w02_04_kuhn_length_and_contour_length.py`](w02_04_kuhn_length_and_contour_length.py) | Kuhn length, Kuhn mass and contour length of common polymers (database) | polyphys only |
| [`w02_05_gaussian_end_to_end_distribution.py`](w02_05_gaussian_end_to_end_distribution.py) | The Gaussian end-to-end distribution vs. a simulated freely jointed chain | numpy, matplotlib |
| [`w02_06_radius_of_gyration_architectures.py`](w02_06_radius_of_gyration_architectures.py) | R_g of linear, ring and star chains, checked with numpy random walks | numpy |
| [`w02_07_worm_like_chain_persistence_length.py`](w02_07_worm_like_chain_persistence_length.py) | Worm-like chain and persistence length: PS, DNA, actin, microtubules | polyphys only |
| [`w02_08_fractal_dimension.py`](w02_08_fractal_dimension.py) | The ideal coil as a fractal of dimension 2 (sub-chain sizes and mass-radius) | numpy, matplotlib |
| [`w02_09_pervaded_volume_self_concentration.py`](w02_09_pervaded_volume_self_concentration.py) | Pervaded volume, self-concentration and the overlap concentration `c*` | polyphys only |
| [`w02_10_entropic_spring.py`](w02_10_entropic_spring.py) | Counting walks: the entropic spring from the binomial distribution | polyphys only |
| [`w02_11_random_walk_simulation.py`](w02_11_random_walk_simulation.py) | Random-walk and worm-like-chain simulations, <R^2>/<R_g^2> = 6 and nu = 1/2 | numpy, matplotlib |
| [`w02_12_characteristic_ratio_from_rg.py`](w02_12_characteristic_ratio_from_rg.py) | Inverse problem: C_inf, b and M_K of polystyrene from theta-solvent R_g data | polyphys only |

Run a script from this folder, e.g. `python w02_04_kuhn_length_and_contour_length.py`. Figures are saved as PNG
files in the current directory.

## Suggested student exercises

1. Using `w02_03`, find the gauche energy that would give PE its measured C_inf = 7.4 if torsions were independent.
   Is it physically reasonable? What does that tell you about the pentane effect?
2. A DNA linker must span 300 nm between two anchors. How many base pairs are needed for its rms end-to-end
   distance to equal 300 nm? Compare the worm-like-chain answer with the Gaussian (b = 100 nm) estimate.
3. Modify `w02_06` to simulate an H-shaped (pom-pom) molecule and compute its contraction factor g.
