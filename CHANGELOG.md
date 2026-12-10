# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-10

### Added
- **Open Jupyter Book 2 Textbook & GitHub Pages Website (`myst.yml`, `.github/workflows/book.yml`, `https://ktwyw.github.io/polyphys/`):**
  16 executed chapter notebooks (`notebooks/part1..part4/00..15_*.ipynb`) and 16 executed worked-solution notebooks
  (`solutions/part1..part4/00..15_*_solutions.ipynb`) — 32 executed Jupyter notebooks with 48 `Verify` / `Diagnose` / `Extend`
  computational exercises built deterministically from canonical percent-format sources (`lessons/` and `solution_lessons/`)
  via `tools/build_notebooks.py` and verified in fresh IPython kernels via `tools/check_notebooks.py --execute`.
- **House Publication Visual Design (`polyphys.plotting` & `scripts/make_gallery.py`):** lazy-loaded boxed 1.0 pt four-spine
  axes, four-side inward major/minor ticks, frameless legends, bold in-axes `(a)`, `(b)` panel labels, `slope_triangle`
  scaling guides, and the 14-stop diverging `josey2024` palette adapted from Josey et al., *Nature* **636**, 635–639 (2024).
- **Pure-Python Householder QR & Lawson–Hanson Active-Set NNLS (`solvers.lstsq_qr`, `solvers.nnls`):** zero-dependency
  least-squares and non-negative least-squares solvers, discrete sine-mode Rouse monomer MSD (`Rouse.monomer_msd_discrete`),
  multivalent counterion `valence` support in `effective_charge_spacing` / `osf_persistence_length`, and optional
  Manning-renormalised `electrostatic_blob(..., manning_condensation=True)`.
- **Book Reference Pages & Stratified Verification (`docs/intro.md`, `docs/notation.md`, `docs/pedagogy.md`,
  `docs/references.md`, `docs/VALIDATION.md`):** complete symbol/unit convention dictionary, 15-week course & lab guide,
  75-entry primary bibliography, and 107 stratified verification checks separated explicitly into Tier 1 (analytical/quadrature),
  Tier 2 (synthetic inverse recovery), and Tier 3 (literature reference tables).

### Fixed
- **Mode-windowed Boltzmann superposition (`GeneralizedMaxwell.stress_history`):** integrates each Prony mode across its
  active memory horizon $[\max(0, t - 36\tau_i), t]$ with $\ge 40$ Simpson intervals per $\tau_i$, eliminating severe short-mode
  aliasing when $t \gg \tau_{\min}$ spans many decades.
- **Thermodynamically passive Prony fitting (`viscoelasticity.fit_prony`):** replaced unconstrained normal-equation fitting
  plus post-hoc negative clipping with active-set Lawson–Hanson NNLS via Householder QR so $G_i \ge 0$ is optimal without
  residual spikes.
- **Near-critical high-$M$ binodals & extreme Flory–Rehner deswelling (`solutions.binodal`, `rubber.equilibrium_swelling`):**
  scaled the near-critical Landau threshold relatively to $\min(\phi_{s1}, 1 - \phi_{s2})$ so high-$M$ binodals never turn
  negative, guarded open-interval bounds $(0, 1)$ for $N_B > N_A$, and solved concentrated Flory–Rehner equilibria in
  $v = \ln(1 - \phi)$ so $\chi \ge 20$ never underflows `1.0 - gap == 1.0`.
- **Parity, monotonicity, and domain guards across modules:** enforced even parity in `sphere_form_factor`, `rod_form_factor`,
  `kratky`, `fractal_form_factor`, `complex_viscosity`, and `cox_merz_viscosity`; made `ChainSize.radius_of_gyration`
  continuous and strictly monotonic across the good-solvent thermal-blob crossover $N = g_T$; guarded `order_disorder_chi_n`
  at asymmetric $f \ne 0.5$, `monofunctional_ratio` stoichiometric limits, `living_dispersity(xn >= 1)`, `Rouse(N=1)` zero
  internal modes, `log_normal` high-dispersity tails, full-precision temperature conversions above $0\ \mathrm{K}$,
  importance-sampling ratio SEM in `simulation.sample_statistics`, and boolean rejection in `constants` and `units`.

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
