# Week 15 - Course recap

**Syllabus:** Course recap and final-exam preparation: an integrated design problem and review problems from
Weeks 9-14 (blends and block copolymers, rubber elasticity, Rouse and reptation dynamics, viscoelasticity, the
glass transition, crystallisation and polyelectrolytes).

**Course learning outcomes:** CLO 1, 2, 3, 4, 5

**Reading:** All course notes; R&C Chapters 1-9; Hiemenz & Lodge Chapters 7-13; Strobl Chapters 4-6.

## Learning objectives

- Combine molar mass, chain size, solution thermodynamics, entanglement dynamics and the glass transition in
  one materials-selection problem with competing constraints.
- Practise final-exam problems from Weeks 9-14 with computed solutions.

## Scripts

| Script | Content | Needs |
|---|---|---|
| [`w15_01_integrated_design_problem.py`](w15_01_integrated_design_problem.py) | Choose a polymer and molar mass for a transparent hot-fill lid film (Tg, entanglements, melt viscosity, casting solution) | polyphys only |
| [`w15_02_final_review_problems.py`](w15_02_final_review_problems.py) | Elementary Polymer Physics - Week 15 - Final-exam practice problems (Weeks 9-14) with computed solutions | polyphys only |

The ten review problems cover: (1) PS/PMMA blend miscibility; (2) order-disorder temperature of a PS-PI diblock;
(3) affine and phantom moduli of a rubber band; (4) Rouse time and diffusion; (5) plateau modulus and the M^3.4
law; (6) WLF time-temperature superposition; (7) plasticising PVC (Fox); (8) Avrami kinetics; (9) Gibbs-Thomson
lamellar thickness and long period; (10) Debye length, Manning condensation and OSF persistence length of DNA.

Run a script from this folder, e.g. `python w15_01_integrated_design_problem.py`;
`python w15_02_final_review_problems.py --solutions` adds the answers.

## Suggested student exercises

1. Answer the four reflection questions printed by `w15_01`; then rerun it with `T_USE` = 85 degC.
2. Solve `w15_02` by hand, then check with `--solutions`.
3. Write one new exam-style problem for any week of the course, with its solution as a function in the style of
   `w15_02` (text, computed answer).
