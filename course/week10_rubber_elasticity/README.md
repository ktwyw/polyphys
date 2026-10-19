# Week 10 - Rubber elasticity, networks and gels

**Syllabus:** Networks as entropic solids: affine and phantom network models, G = rho R T / M_x. Large deformations:
neo-Hookean uniaxial, biaxial and shear response, engineering versus true stress, the Mooney-Rivlin plot and
finite extensibility. Thermoelasticity: thermoelastic inversion, energetic and entropic contributions to the force.
Swollen networks and gels: Flory-Rehner swelling, gelation and sol fraction, network defects and entanglements.

**Course learning outcomes:** CLO 3, 2  |  **Assessment:** HW-6

**Reading:** R&C Chapter 7 (Sections 7.1-7.6) and Chapter 6 (Sections 6.1-6.4, gelation). Treloar, "The Physics of
Rubber Elasticity", Chs. 2, 4-6 and 10. Mark & Erman, "Rubberlike Elasticity: A Molecular Primer", Chs. 4-5.
Hiemenz & Lodge, Chapter 10.

## Learning objectives

- Relate the shear modulus of a network to its strand density and M_x, and explain why rubbers are 10^5 times softer than metals.
- Distinguish affine and phantom networks and state which crosslink density each implies for a measured modulus.
- Compute engineering and true stresses for uniaxial, equibiaxial, pure-shear and simple-shear deformations of a neo-Hookean solid.
- Fit Mooney-Rivlin constants to tension data and recognise the finite-extensibility upturn (inverse Langevin, Gent).
- Explain thermoelastic inversion and extract the energetic fraction f_e/f from force-temperature data.
- Determine crosslink density from equilibrium swelling (Flory-Rehner), and the gel point and sol fraction of a network.
- Correct the modulus for dangling ends and trapped entanglements.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w10_01_affine_network_modulus.py`](w10_01_affine_network_modulus.py) | Shear modulus G = rho R T / M_x of an affine network; rubber vs steel vs hydrogel | polyphys only |
| [`w10_02_affine_vs_phantom.py`](w10_02_affine_vs_phantom.py) | Affine versus phantom networks, (1 - 2/f), and the M_x inferred from a measured G | polyphys only |
| [`w10_03_uniaxial_neo_hookean.py`](w10_03_uniaxial_neo_hookean.py) | Uniaxial neo-Hookean tension and compression; engineering vs true stress; a rubber band | polyphys only |
| [`w10_04_mooney_rivlin_fit.py`](w10_04_mooney_rivlin_fit.py) | Mooney-Rivlin plot and fit of illustrative tension data (C_1, C_2) | polyphys only |
| [`w10_05_biaxial_and_shear.py`](w10_05_biaxial_and_shear.py) | Equibiaxial, pure-shear and simple-shear deformation; balloon inflation instability | polyphys only |
| [`w10_06_finite_extensibility.py`](w10_06_finite_extensibility.py) | Finite extensibility: inverse-Langevin three-chain model and Gent versus neo-Hookean | polyphys only |
| [`w10_07_thermoelastic_inversion.py`](w10_07_thermoelastic_inversion.py) | Thermoelastic inversion: stress versus temperature at fixed length | polyphys only |
| [`w10_08_energy_and_entropy_contributions.py`](w10_08_energy_and_entropy_contributions.py) | Energetic and entropic parts of the force from illustrative f(T) data; adiabatic heating | polyphys only |
| [`w10_09_flory_rehner_swelling.py`](w10_09_flory_rehner_swelling.py) | Flory-Rehner equilibrium swelling and crosslink density from a swelling measurement | polyphys only |
| [`w10_10_gel_point_and_sol_fraction.py`](w10_10_gel_point_and_sol_fraction.py) | Gel point and sol fraction: A_f step growth, random crosslinking, Charlesby-Pinner analysis | polyphys only |
| [`w10_11_dangling_ends_and_entanglements.py`](w10_11_dangling_ends_and_entanglements.py) | Dangling-end correction (1 - 2 M_x / M_n) and the trapped-entanglement contribution to G | polyphys only |
| [`w10_12_stress_strain_models_figure.py`](w10_12_stress_strain_models_figure.py) | Stress-strain and Mooney plots comparing affine, phantom, Mooney-Rivlin, inverse-Langevin and Gent | numpy, matplotlib |

Run a script from this folder, e.g. `python w10_01_affine_network_modulus.py`. Figures are saved as PNG files in
the current directory. Data labelled *illustrative* are generated from the model with added noise, not measured.

## Suggested student exercises

1. A PDMS elastomer (rho = 0.97 g/cm^3) has E = 1.5 MPa at 25 degC. Find M_x with the affine and phantom (f = 4)
   models, then predict its equilibrium swelling in toluene (chi ~ 0.45, V_1 = 106 cm^3/mol) with `w10_09`.
2. Hang a weight on a rubber band and heat it with a hair dryer. Using `w10_07`, predict the strain below which
   the band will lengthen rather than contract, and test it.
3. Replace the illustrative data in `w10_04` with Treloar's natural-rubber tension data (Treloar, Ch. 10) and
   compare the fitted 2(C_1 + C_2) with the modulus from swelling. At what stretch does the Mooney fit fail?
