# Elementary Polymer Physics - weekly Python materials

**Author:** Yanwei Wang, School of Engineering, Nazarbayev University, Astana, Kazakhstan
([NU Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/),
[GitHub @ktwyw](https://github.com/ktwyw),
[ORCID 0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)).

Python scripts that follow the weekly lecture plan of a one-semester course on **Elementary Polymer
Physics**. Every teaching week has **12 worked lecture examples**; Weeks 3, 6 and 12 add Python versions of the
three lab assignments, and Weeks 7 and 15 provide review problems with computed solutions. The scripts use the
`polyphys` library in this repository and follow the main textbook, Rubinstein & Colby, *Polymer Physics*
(Oxford University Press, 2003), with Hiemenz & Lodge, *Polymer Chemistry* (2nd ed., CRC Press, 2007) and
Strobl, *The Physics of Polymers* (3rd ed., Springer, 2007) as companion texts.

| Week | Topic | CLOs | Assessment | Lecture examples | Labs |
|:-:|---|:-:|---|:-:|:-:|
| 1 | [Molar mass and polymerisation](week01_molar_mass_and_polymerization/) | 1, 5 | HW-1 | 12 |  |
| 2 | [Ideal chains](week02_ideal_chains/) | 1, 3 | HW-2 | 12 |  |
| 3 | [Real chains: excluded volume and solvent quality](week03_real_chains/) | 1, 2 | Lab Assignment #1 | 12 | 1 |
| 4 | [Single-chain elasticity](week04_single_chain_elasticity/) | 1, 3 | HW-3 | 12 |  |
| 5 | [Flory-Huggins theory of polymer solutions](week05_flory_huggins_theory/) | 1, 2 | HW-4 | 12 |  |
| 6 | [Polymer solutions and characterisation](week06_solutions_and_characterization/) | 1, 2, 5 | Lab Assignment #2 | 12 | 1 |
| 7 | [Midterm review](week07_midterm_review/) | 1, 2, 3, 5 | Midterm exam | 1 |  |
| 9 | [Polymer blends and block copolymers](week09_blends_and_block_copolymers/) | 2, 5 | HW-5 | 12 |  |
| 10 | [Networks and rubber elasticity](week10_rubber_elasticity/) | 2, 3 | HW-6 | 12 |  |
| 11 | [Unentangled dynamics: Rouse and Zimm](week11_unentangled_dynamics/) | 1, 4, 5 | HW-7 | 12 |  |
| 12 | [Entanglements, reptation and rheology](week12_entanglements_and_rheology/) | 3, 4, 5 | Lab Assignment #3 | 12 | 1 |
| 13 | [The glass transition](week13_glass_transition/) | 4, 5 | HW-8 | 12 |  |
| 14 | [Crystallisation and polyelectrolytes](week14_crystallization_and_polyelectrolytes/) | 1, 2, 5 | HW-9 | 12 |  |
| 15 | [Course recap](week15_course_recap/) | 1, 2, 3, 4, 5 | Final exam preparation | 2 |  |

Week 8 is the mid-semester break. 12 teaching weeks x 12 lecture examples = 144, plus 3 labs, the midterm
practice set and 2 recap scripts: **150 scripts in total.**

## Getting started

```bash
pip install -e ".[course]"      # polyphys + numpy, matplotlib
cd course/week13_glass_transition
python w13_01_dilatometry_what_is_tg.py
python ../run_all.py            # run every course script (figures -> course/output/)
```

Most scripts need only `polyphys` (which has no dependencies); figure scripts need numpy and matplotlib.

## How the scripts are written

- Every script starts with a docstring stating the week and example number, the physics in a few lines and the
  reading in Rubinstein & Colby (R&C), Hiemenz & Lodge, Strobl or the original papers, and prints its results as
  aligned tables with units followed by a short interpretation ("what this means").
- Scripts are short and self-contained so they can be shown in lectures and modified by students; the physics
  lives in the tested `polyphys` library, the script shows how to use it.
- Data labelled *illustrative* are invented but physically consistent with literature values; replace them with
  your own lab data.
- Scripts marked `# requires: ...` need the named packages (all included in the `course` extra). Figures are
  saved as PNG files in the current directory.
- The midterm (Week 7) and recap (Week 15) scripts print problems; add `--solutions` for the answers.

## Mapping to course learning outcomes

1. **Chain statistics and molar mass** - describe chain conformations (ideal, real, worm-like) and molar-mass
   distributions, and relate them to measurable sizes - Weeks 1-6, 11, 14
2. **Thermodynamics of polymer solutions and blends** - apply Flory-Huggins theory to solubility, phase diagrams,
   osmotic pressure, blends, block copolymers, gels and melting-point depression - Weeks 3, 5, 6, 9, 10, 14
3. **Networks and elasticity** - explain entropic elasticity of single chains, rubbers, gels and temporary
   entanglement networks, and predict moduli and swelling - Weeks 2, 4, 10, 12
4. **Dynamics and rheology** - use the Rouse, Zimm and reptation models and linear viscoelasticity to predict
   diffusion, relaxation times, viscosity and the effect of temperature (WLF) - Weeks 11-13
5. **Transitions and characterisation** - interpret characterisation data (SEC, light scattering, viscometry,
   rheometry, DSC, dilatometry, SANS/SAXS) and the glass transition, crystallisation and melting - Weeks 1, 6, 9, 11-14

Weeks 7 and 15 revisit all five outcomes; the integrated design problem in Week 15 combines them in one
materials-selection exercise.
