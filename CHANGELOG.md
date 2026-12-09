# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-10

### Fixed
- **Strong-segregation Flory–Huggins & blend binodals (`solutions`, `blends`):** parametrised both
  coexisting branches in log coordinates, $\ln\phi'$ and $\ln(1 - \phi'')$, and eliminated catastrophic
  cancellation in `spinodal_compositions`, resolving `ValueError` crashes for $\chi N \gtrsim 35.5$ and
  asymmetric blends with $N_B > N_A$.
- **Worm-like chain rigid-rod asymptotics (`ideal_chain`):** added exact small-$L/l_p$ Taylor series to
  `wlc_radius_of_gyration_squared` (Benoit–Doty) and `wlc_mean_square_end_to_end` (Kratky–Porod),
  eliminating negative or severely cancelled $\langle R_g^2\rangle$ values for stiff oligomers.
- **Polyelectrolytes & Donnan equilibrium (`polyelectrolytes`):** guarded `electrostatic_blob(f=0)`,
  restored the single-blob Gaussian coil floor $R_0 = b\sqrt{N}$ in `salt_free_chain_size` for weakly
  charged chains, propagated `relative_permittivity` across all electrostatic functions, and rationalised
  `donnan_ratio` and `donnan_osmotic_pressure` to avoid cancellation and zero-salt division errors.
- **Schulz–Zimm distributions (`molar_mass`):** centered the geometric sampling grid around $M_n$ for
  narrow standards with $k \gg 1$ and widened low-$k$ tails so $M_n, M_w, M_z$ remain accurate across all $k$.
- **Scattering form factors (`scattering`, `characterization`):** unified duplicate `debye` implementations,
  added Guinier small-$q$ expansions to `sphere_form_factor` and `rod_form_factor`, and replaced fixed-grid
  quadrature at large $qL$ with adaptive Simpson integration and the exact asymptotic $\mathrm{Si}(qL)$ expansion.
- **Real-chain globule $R_g$, Broseta interfaces, FJC free energy & Rouse MSD:** eliminated the upward jump in
  `ChainSize.radius_of_gyration` across the $\theta$-to-globule crossover, updated
  `finite_chain_interfacial_width` to Broseta et al. (1990) $[1 - 2\ln 2/(\chi N)]^{-1/2}$, replaced numerical
  trapezoid integration in `fjc_free_energy` with the exact Legendre-transform analytical formula, made
  `Rouse.mean_square_displacement` continuous across $t = \tau_0$ and added `Rouse.monomer_msd_exact`, and
  assigned realistic backbone bond lengths (`0.164 nm` Si–O for PDMS, `0.147 nm` for PEO/PI/PB) in `POLYMERS`.
- **Edge-case validation, viscoelastic solids & CLI (`rubber`, `viscoelasticity`, `polymerization`,
  `crystallization`, `simulation`, `cli`):** validated `phantom_f >= 3`, compressive lateral finite
  extensibility, `StandardLinearSolid(G_e=0)` and `GeneralizedMaxwell(G_e > 0).steady_state_compliance`,
  `mayo_lewis` boundary limits, `fit_avrami` $t = 0$ filtering, Bessel-corrected weighted SEM in
  `sample_statistics`, `polyphys step -p 1.0`, and case-insensitive solvent matching in `polyphys visc`.
- **Interactive apps, figures & GitHub MathJax rendering:** fixed slider-endpoint crashes in
  `polyphys_studio.py` and `explorer_flory_huggins.py`, aligned $\tfrac{4}{5}\rho RT/M_e$ plateau-modulus
  annotations, added NumPy 1.x/2.x `trapezoid`/`trapz` compatibility, and repaired all CommonMark/MathJax
  `^*` and backslash-punctuation collisions across `docs/THEORY.md`, `showcase/README.md` and the four
  tutorial notebooks.

### Added
- Pure-stdlib zero-dependency CI job in `.github/workflows/tests.yml`, optional-dependency doctest skip hook
  in `conftest.py`, CommonMark/MathJax and notebook hygiene tests, GUI slider-boundary tests, and five
  additional analytical checks in `docs/VALIDATION.md` (115/115 checks).

## [0.1.0] - 2026-10-19

First public release.

### Added
- Pure-Python library with 20 modules: polymer database, molar-mass distributions, polymerisation
  statistics, ideal and real chains, single-chain force-extension, Flory-Huggins solutions and
  semidilute scaling, characterisation (viscometry, light scattering, osmometry, SEC), rubber
  elasticity and swelling, Rouse/Zimm/reptation dynamics, linear viscoelasticity, glass transition,
  crystallisation, blends and block copolymers, scattering, polyelectrolytes, unit conversion and
  numerical helpers; optional `simulation` (numpy) and `viz` (matplotlib) modules.
- Command-line calculator `polyphys` (props, chain, mmd, fh, visc, rubber, melt, step, convert).
- Worked examples, a complete set of weekly teaching scripts for an introductory polymer physics
  course (lecture examples, three labs, midterm and final review problems), four Jupyter tutorials,
  a showcase of advanced topics, animations, publication figures and the PolyPhys Studio web app.
- Test suite with doctests, validation report against exact results and published data, CI on
  Linux, Windows and macOS.
