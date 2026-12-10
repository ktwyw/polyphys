# Teaching Design, Semester Syllabus, and Assessment Guide

**Release 1.0.0 · December 2026.** This document connects the **16 executed book chapters** (`notebooks/part1..part4/`) and **16 executed worked-solution notebooks** (`solutions/part1..part4/`) to a one-semester upper-level undergraduate or entry-level graduate course in **Polymer Physics**, alongside the **150 short lecture/lab scripts** in `course/` and the **50 standalone worked examples** in `examples/`.

## Pedagogical Cycle: Learning by Computing

Every chapter in this volume follows the same six-stage reasoning cycle:
1. **Context & Physical Question:** Motivate the macroscopic phenomenon before writing formulas.
2. **Physical Principles & Derivations:** State conservation, thermodynamic, or statistical-mechanical postulates, derive numbered equations step by step, and declare unit conventions in an explicit table.
3. **Inside the Algorithm:** Implement the core discrete operator — quadrature, log-coordinate root bracket, ODE/SDE integrator, Fourier-spectral update, or active-set NNLS — transparently in Python/NumPy before calling `polyphys`, highlighting numerical watch-outs.
4. **Independent Verification & Visual Diagnosis:** Test calculations with explicit `assert` statements against analytical limits or conservation laws, and explain every curve, marker, and shaded regime in a *"How to Read Figure"* guide labeled by evidentiary tier.
5. **Conceptual Exploration & Self-Check:** Probe limiting cases through two self-check question-and-answer cards.
6. **Verify / Diagnose / Extend Practice:** Consolidate understanding through three structured exercises — reproducing a known limit (**Verify**), locating and fixing a plausible physical or numerical failure (**Diagnose**), and relaxing one assumption (**Extend**) — each paired with an executed worked solution.

## Measurable Course Learning Outcomes

| Outcome | Observable Student Competency | Assessed Chapters |
|---|---|---|
| **CLO 1 — Chain statistics & molar mass** | Compute molar-mass moments $M_n, M_w, M_z, M_v, \mathcal{D}$ from polymerization kinetics or SEC traces, map chemical backbones onto Kuhn and worm-like chains, and predict coil dimensions across solvent regimes | Chapters 00–04, 15 |
| **CLO 2 — Solution & blend thermodynamics** | Derive and solve Flory–Huggins spinodals and log-coordinate common-tangent binodals, interpret osmometry/scattering/viscometry data, and analyze Cahn–Hilliard spinodal kinetics and Leibler diblock RPA | Chapters 05–08 |
| **CLO 3 — Single-chain & network elasticity** | Distinguish Gaussian, Langevin FJC, and Marko–Siggia WLC elasticity, relate affine/phantom/Mooney–Rivlin moduli and Flory–Rehner gel swelling to strand molar mass $M_x$, and evaluate thermoelastic work | Chapters 04, 09, 11 |
| **CLO 4 — Chain dynamics & viscoelastic rheology** | Connect Rouse, Zimm, and Doi–Edwards tube timescales $\tau_0, \tau_e, \tau_R, \tau_{\mathrm{rep}}$ to diffusion and melt viscosity, invert passive NNLS Prony spectra, and construct WLF master curves | Chapters 10–13, 15 |
| **CLO 5 — Phase transitions, polyelectrolytes & design** | Analyze free-volume fragility, Fox/Gordon–Taylor plasticization, Avrami/Lauritzen–Hoffman crystallization, and Manning/OSF/Donnan electrostatics, and defend a multi-constraint polymer selection under uncertainty | Chapters 13–15 |

## Suggested 15-Week Semester Alignment

| Teaching Week | Book Chapter(s) | Companion `course/` Lecture & Lab Scripts | Primary Reading |
|:-:|---|---|---|
| **Week 1** | Ch. 00 & Ch. 01 | `course/week01_molar_mass_and_polymerization` (`w01_01`–`w01_12`) | R&C Ch. 1, §6.1; H&L Chs. 1–5 |
| **Week 2** | Ch. 02 | `course/week02_ideal_chains` (`w02_01`–`w02_12`) | R&C Ch. 2; Flory (1969) Chs. 1–2 |
| **Week 3** | Ch. 03 | `course/week03_real_chains` (`w03_01`–`w03_12` + **Lab 1:** RW vs SAW) | R&C Ch. 3; de Gennes Chs. I, III |
| **Week 4** | Ch. 04 | `course/week04_single_chain_elasticity` (`w04_01`–`w04_12`) | R&C §§2.6–2.7; Marko & Siggia (1995) |
| **Week 5** | Ch. 05 | `course/week05_flory_huggins_theory` (`w05_01`–`w05_12`) | R&C Ch. 4; Flory (1953) Chs. XII–XIII |
| **Week 6** | Ch. 06 | `course/week06_solutions_and_characterization` (`w06_01`–`w06_12` + **Lab 2:** Viscometry) | R&C Chs. 5, 8; H&L Chs. 7–9 |
| **Week 7** | Midterm synthesis | `course/week07_midterm_review` (`w07_midterm_practice.py --solutions`) | Comprehensive Part I–II review |
| **Week 8** | *Mid-semester break* | — | — |
| **Week 9** | Ch. 07 & Ch. 08 | `course/week09_blends_and_block_copolymers` (`w09_01`–`w09_12`) | R&C §§4.3–4.7; Leibler (1980) |
| **Week 10** | Ch. 09 | `course/week10_rubber_elasticity` (`w10_01`–`w10_12`) | R&C Ch. 7; Treloar Chs. 4–6 |
| **Week 11** | Ch. 10 | `course/week11_unentangled_dynamics` (`w11_01`–`w11_12`) | R&C Ch. 8; Doi & Edwards Ch. 4 |
| **Week 12** | Ch. 11 & Ch. 12 | `course/week12_entanglements_and_rheology` (`w12_01`–`w12_12` + **Lab 3:** TTS Master Curve) | R&C Ch. 9; Ferry Chs. 3, 11 |
| **Week 13** | Ch. 13 | `course/week13_glass_transition` (`w13_01`–`w13_12`) | H&L Ch. 12; Strobl Ch. 6; Angell (1995) |
| **Week 14** | Ch. 14 & Ch. 15 (§§1–4) | `course/week14_crystallization_and_polyelectrolytes` (`w14_01`–`w14_12`) | Strobl Ch. 4; Dobrynin & Rubinstein (2005) |
| **Week 15** | Ch. 15 (Capstone) | `course/week15_course_recap` (`w15_01`, `w15_02 --solutions`) | Integrated polymer design & final review |

## Capstone Assessment Rubric (100 Points, Chapter 15)

| Criterion | Weight | Strong Evidence | Revision Needed |
|---|---:|---|---|
| **Physical constraints & unit conversions** | 20 | Service temperature, clarity/crystallinity exclusion, entanglement floor $Z \ge Z_{\min}$, and extrusion viscosity ceiling stated in coherent units | Mixed $\mathrm{g/mol}$ vs $\mathrm{kg/mol}$ or Celsius vs Kelvin inside WLF/reptation equations |
| **Constitutive & scaling models** | 25 | Flory–Fox $T_g(M_n)$, Fetters plateau/entanglement scaling, and WLF-shifted melt viscosity combined consistently with stated limitations | Newtonian zero-shear melt viscosity treated as high-shear die viscosity without disclosing shear-thinning bias |
| **Independent verification** | 20 | Threshold molar masses and WLF/VFT shift factors verified against closed-form analytical limits and database benchmarks | Unchecked black-box calls without limiting-case assertions |
| **Uncertainty propagation & decision** | 25 | Joint $(M_n, \mathcal{D}, T_{\mathrm{proc}})$ synthetic uncertainty propagated transparently; feasible operating window and conditional recommendation defended | Single point estimate quoted without sensitivity to molar-mass dispersity $M_w = \mathcal{D} M_n$ or die temperature drift |
| **Reproducibility & communication** | 10 | Clean, rerunnable code, publication-grade labeled axes with units, and honest separation of database estimates from plant measurements | Unlabeled axes, hardcoded magic constants, or overstated experimental certainty |
