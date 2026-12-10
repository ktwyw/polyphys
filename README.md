<div align="center">

# polyphys

**Elementary polymer physics in Python — from chain statistics and Flory–Huggins solutions to
rubber elasticity, reptation, viscoelasticity, the glass transition and crystallisation, with
animations, publication-quality figures and an interactive web app.**

[![tests](https://github.com/ktwyw/polyphys/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/polyphys/actions/workflows/tests.yml)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Core dependencies](https://img.shields.io/badge/core%20dependencies-none-brightgreen.svg)](pyproject.toml)
[![Validated](https://img.shields.io/badge/validation-115%2F115%20checks-brightgreen.svg)](docs/VALIDATION.md)
[![License: MIT / CC BY 4.0](https://img.shields.io/badge/license-MIT%20%2F%20CC%20BY%204.0-green.svg)](LICENSE)

<img src="docs/images/spinodal_decomposition.gif" width="780" alt="Spinodal decomposition of a polymer blend computed with the Cahn-Hilliard showcase script">

<sub>Spinodal decomposition of a quenched polymer blend (Cahn–Hilliard simulation, <code>showcase/animations/g03_spinodal_decomposition.py</code>).</sub>

</div>

`polyphys` is a small, readable, **dependency-free** library for the calculations of an introductory
polymer physics course: how big a chain is, when a polymer dissolves, how a rubber stretches, how a melt
flows and how a glass or a crystal forms. Every function is documented with its equation and units, tested,
and [validated against exact results and published data](docs/VALIDATION.md). It comes with
**50 worked examples**, **4 Jupyter tutorials**, a **command-line calculator**, a complete set of
**[weekly teaching materials](course/)** (150 scripts: 12 lecture examples for every teaching week, three labs
and review problems) for a one-semester course, and a **[showcase](showcase/)** of advanced topics, animations,
publication figures and interactive apps.

> **Try it in 60 seconds:** `pip install -e ".[apps]"` then `streamlit run showcase/apps/polyphys_studio.py`
> opens PolyPhys Studio in your browser - six live calculators with charts.

## Why polyphys?

- **Zero core dependencies.** The calculation library is pure Python; NumPy and matplotlib are only
  needed for the optional simulations, figures, animations and apps.
- **Student-friendly.** Consistent units (nm, g/mol, K, Pa), clear function names, results as dataclasses,
  a database of common polymers, and a `units` module for kDa, kcal/mol, pN, mL/g and friends.
- **Trustworthy.** 900+ tests, doctests, and a validation report against exact limits and
  reference data (Rubinstein & Colby, Fetters et al., Marko & Siggia, Leibler, WLF, ...).
- **Educational.** Short, commented source you can read alongside your textbook, plus a
  [theory reference](docs/THEORY.md) listing every equation used.
- **Beyond the textbook.** A common-tangent binodal solver for solutions and blends, Leibler's RPA
  for block copolymers, Marko–Siggia worm-like chains, Flory–Rehner swelling, Doi–Edwards reptation,
  Prony-series fitting, Lauritzen–Hoffman growth, Manning condensation, and Monte Carlo / Brownian-dynamics
  simulations of single chains.
- **Beautiful output.** A `viz` module for journal-ready figures, GIF animations and a browser app.

## Installation

```bash
pip install git+https://github.com/ktwyw/polyphys.git
```

or, for development:

```bash
git clone https://github.com/ktwyw/polyphys.git
cd polyphys
pip install -e ".[dev,examples]"
```

## Quick start

**How big is a chain?** — the polymer database and ideal/real chain sizes:

```python
from polyphys import POLYMERS
from polyphys.real_chain import polymer_chain_size

ps = POLYMERS["PS"]  # atactic polystyrene: b = 1.8 nm, M_K = 720 g/mol, C_inf = 9.5
ps.kuhn_segments(1e5), ps.end_to_end_distance(1e5), ps.radius_of_gyration(1e5)  # 139, 21.2 nm, 8.7 nm
polymer_chain_size(ps, 1e5, chi=0.44)  # ChainSize(regime='swollen coil', size=22.7 nm, ...)
```

**Molar-mass distributions:**

```python
from polyphys.molar_mass import Distribution, flory, poisson

d = Distribution([1e4, 2e4, 4e4], weight_fractions=[0.25, 0.5, 0.25])
d.Mn, d.Mw, d.dispersity  # 17778, 22500, 1.27
flory(0.99, monomer_mass=100).summary()  # most probable distribution: Mn 10 000, Mw 19 900, D = 1.99
poisson(99, 100).dispersity  # living polymerisation: 1.01
```

**Flory–Huggins phase behaviour:**

```python
from polyphys import FloryHuggins

fh = FloryHuggins(N=100, chi=0.7)
fh.critical_point  # (0.0909, 0.605)
fh.spinodal()  # (0.027, 0.266)
fh.binodal()  # (0.0015, 0.371)   common-tangent construction
fh.phase_fractions(0.1)  # lever rule: 73 % dilute phase, 27 % concentrated phase
```

**Single-chain force–extension and rubber elasticity:**

```python
from polyphys import single_chain as sc, rubber

sc.wlc_force(extension=8000, contour_length=16400, persistence_length=50, temperature=298)  # lambda-DNA: 0.1 pN
sc.fjc_extension(force=5e-12, N=100, b=1.0, temperature=300)  # 36.8 nm

G = rubber.modulus_from_mx(density=0.97, Mx=5000, temperature=298)  # 0.48 MPa
rubber.uniaxial_stress(2.0, G)  # 0.84 MPa at lambda = 2
rubber.equilibrium_swelling(chi=0.4, strand_density_mol=100, solvent_molar_volume=1e-4).swelling_ratio
```

**Dynamics, rheology and the glass transition:**

```python
from polyphys import dynamics, GeneralizedMaxwell
from polyphys.glass_transition import fox_equation, wlf_log_shift

melt = dynamics.EntangledMelt(POLYMERS["PS"], 3e5, temperature=433, zeta=1e-9)
melt.Z, melt.tau_rep, melt.plateau_modulus, melt.viscosity  # 22.6 entanglements, 0.2 s, 0.21 MPa, 3.7e4 Pa s

gm = GeneralizedMaxwell([1e5, 1e4], [1.0, 10.0])
gm.storage_modulus(1.0), gm.zero_shear_viscosity, gm.crossover_frequency()  # 6.0e4 Pa, 2e5 Pa s, 0.82 rad/s
wlf_log_shift(423.15, 373.15)  # log10 a_T = -8.58 for PS 50 K above Tg
fox_equation([0.5, 0.5], [373, 378])  # Tg of a 50/50 blend: 375.5 K
```

**Unit conversion:**

```python
from polyphys.units import convert

convert(2.5, "kcal/mol", "kT")  # 4.22 at 25 degC
convert(50, "mL/g", "m3/kg")  # 0.05
```

## Command-line calculator

```console
$ polyphys chain -p PS -M 1e5 --chi 0.44
PS chain, M = 100,000 g/mol
  repeat units           960
  Kuhn monomers          138.9
  contour length R_max   250.0 nm
  ideal R_0 = b sqrt(N)  21.21 nm
  ideal R_g              8.66 nm
  solvent chi = 0.440: swollen coil, R = 22.74 nm (v = 0.700 nm3)
  overlap concentration  61.03 kg/m3 (ideal R_g)
  entanglements Z        7.5

$ polyphys fh -N 100 --chi 0.7 --phi 0.1        # Flory-Huggins binodal, spinodal, lever rule
$ polyphys rubber --Mx 5000 --stretch 1.5 2 3   # network modulus and stress-strain
$ polyphys melt -p PS -M 3e5                    # reptation estimates for an entangled melt
$ polyphys mmd --flory 0.99                     # molar-mass averages of a distribution
$ polyphys props PDMS                           # polymer database
$ polyphys convert 2.5 kcal/mol kT              # units
```

## Showcase: see polymer physics move

| | |
|:-:|:-:|
| <img src="docs/images/random_walk_growth.gif" width="400"><br>A random walk growing monomer by monomer | <img src="docs/images/rouse_chain_dynamics.gif" width="400"><br>Brownian dynamics of a Rouse chain |
| <img src="docs/images/force_extension_stretching.gif" width="400"><br>Stretching a worm-like chain (Marko–Siggia) | <img src="docs/images/phase_diagram_temperature_sweep.gif" width="400"><br>Cooling a polymer solution through its binodal |
| <img src="docs/images/random_walk_vs_saw.png" width="400"><br>Self-avoiding walks: the Flory exponent from simulation | <img src="docs/images/master_curve.png" width="400"><br>Time–temperature superposition master curve |

The [showcase](showcase/) contains six **advanced topics** (self-avoiding walks, Rouse Brownian dynamics,
full Flory–Huggins phase-diagram solver, Leibler RPA for block copolymers, worm-like-chain Monte Carlo,
the tube model), the scripts that make these **animations**, four **publication-quality figures**, the
**PolyPhys Studio** web app and two desktop slider explorers.

```python
from polyphys import viz  # journal-ready figures in three lines

with viz.style("paper"):
    fig, ax = viz.figure(width="single")
    viz.phase_diagram_chart(ax, N=100)
    viz.savefig(fig, "phase_diagram", ("pdf", "png", "svg"))
```

## Gallery

| | |
|:-:|:-:|
| <img src="docs/images/phase_diagram.png" width="400"><br>Phase diagram of polystyrene in cyclohexane | <img src="docs/images/force_extension.png" width="400"><br>Gaussian, freely jointed and worm-like chains |
| <img src="docs/images/rubber_stress_strain.png" width="400"><br>Affine, phantom, Mooney–Rivlin and finite-extensibility networks | <img src="docs/images/viscosity_vs_molar_mass.png" width="400"><br>Melt viscosity: M¹ → M³·⁴ at the entanglement crossover |

## What's inside

| Module | Capabilities |
|---|---|
| `polymers` | Database of common polymers (C∞, Kuhn length and mass, density, Tg, Tm, Me), Mark–Houwink and χ(T) tables |
| `molar_mass` | Mn, Mw, Mz, Mv, dispersity; Flory, Poisson, Schulz–Zimm and log-normal distributions; GPC traces |
| `polymerization` | Carothers equation, stoichiometric control, Flory–Stockmayer gel point, radical kinetics, Mayo equation, Mayo–Lewis copolymerisation |
| `ideal_chain` | Freely jointed, freely rotating, hindered rotation, Kuhn and worm-like chains; Gaussian statistics; entropic springs |
| `real_chain` | Excluded volume, solvent quality, Flory theory, expansion factor, thermal and tension blobs, globules |
| `single_chain` | Force–extension: Gaussian, Langevin (FJC) and Marko–Siggia (WLC); DNA stretching |
| `solutions` | Flory–Huggins free energy, chemical potentials, spinodal, critical point, common-tangent binodal; osmotic pressure and virial coefficients; overlap concentration and semidilute scaling |
| `characterization` | Huggins/Kraemer viscometry, Mark–Houwink, Flory–Fox, Zimm plots, DLS, osmometry, SEC and universal calibration |
| `rubber` | Affine and phantom networks, neo-Hookean and Mooney–Rivlin stress–strain, finite extensibility, thermoelasticity, Flory–Rehner swelling |
| `dynamics` | Rouse and Zimm models, reptation (τ_e, τ_R, τ_rep, D), plateau modulus, Doi–Edwards G(t), viscosity–M scaling |
| `viscoelasticity` | Maxwell, Kelvin–Voigt, Zener and generalised Maxwell models; G′, G″, tan δ, η*; Prony fits; Boltzmann superposition; shift factors |
| `glass_transition` | WLF and VFT, free volume, fragility; Fox, Gordon–Taylor and Flory–Fox equations; cooling-rate and dilatometric Tg |
| `crystallization` | Crystallinity from density and DSC, Avrami kinetics, Gibbs–Thomson, Hoffman–Weeks, Lauritzen–Hoffman growth, melting-point depression |
| `blends` | Blend miscibility and phase diagrams, decomposition mechanism, Helfand interfaces, Leibler RPA, block-copolymer morphologies and periods |
| `scattering` | Scattering vector, Guinier, Debye, Kratky, sphere and rod form factors, Ornstein–Zernike, RPA structure factors |
| `polyelectrolytes` | Bjerrum and Debye lengths, Manning condensation, OSF persistence length, electrostatic blobs, Donnan equilibrium |
| `units` | Conversion of ~90 units across 15 quantities, including temperatures and kT |
| `solvers` | Bisection, bracketing and Newton root finders, linear solver, polynomial and linear fits, Simpson integration, golden-section search |
| `simulation` *(optional: numpy)* | Freely jointed, worm-like and self-avoiding chains, ensemble statistics, Rouse Brownian dynamics |
| `viz` *(optional: matplotlib)* | Publication styles (paper/slides/poster), colour-blind-safe palette, ready-made charts, multi-format export |

## Repository layout

| Folder | Contents |
|---|---|
| [`src/polyphys/`](src/polyphys) | The library (20 modules; the core modules need no dependencies) |
| [`examples/`](examples) | 50 worked examples |
| [`course/`](course) | Weekly teaching scripts, labs and review problems (150) |
| [`showcase/`](showcase) | Advanced topics, GIF animations, publication figures and interactive apps |
| [`notebooks/`](notebooks) | Four executed Jupyter tutorials |
| [`docs/`](docs) | Theory reference, validation report, gallery images |
| [`tests/`](tests) | 900+ tests, run on Linux, Windows and macOS for every push |

## Teaching materials: Elementary Polymer Physics

The [`course/`](course/) folder follows the weekly plan of a one-semester introductory polymer physics
course with **150 short, runnable scripts** — 12 lecture examples for every teaching week,
Python versions of three lab assignments, and midterm and final review problems with computed solutions.

| Weeks | Topics |
|:-:|---|
| 1–3 | Molar-mass distributions and polymerisation statistics · ideal chains · real chains and scaling (Lab 1: random walks vs. self-avoiding walks) |
| 4–6 | Single-chain elasticity and DNA stretching · Flory–Huggins theory · dilute and semidilute solutions, characterisation (Lab 2: viscometry) |
| 9–10 | Blends, block copolymers and interfaces · rubber elasticity and gels |
| 11–13 | Rouse and Zimm dynamics · entanglements, reptation and rheology (Lab 3: master curves) · the glass transition |
| 14–15 | Crystallisation and polyelectrolytes · integrated design problem and final review |

```bash
pip install -e ".[course]"
python course/week10_rubber_elasticity/w10_01_affine_network_modulus.py
python course/run_all.py      # run all course scripts
```

## Examples and tutorials

**[50 worked examples](examples/README.md)** covering the whole subject — each a short,
runnable script that prints its results and explains them. A selection:

| Topic | Examples |
|---|---|
| Chains | polymer database · chain dimensions · Gaussian statistics · worm-like DNA · random-walk simulation · solvent quality |
| Solutions | Flory–Huggins free energy · phase diagrams · lever rule · osmotic pressure and virial coefficients · overlap and blobs · viscometry · Zimm plots · SEC calibration |
| Networks | stress–strain models · crosslink density from modulus and swelling · thermoelastic effect |
| Dynamics | Rouse/Zimm scaling · reptation estimates · plateau modulus · Maxwell models · Boltzmann superposition · master curves |
| Transitions | WLF/VFT and fragility · Tg of blends and plasticised polymers · Avrami kinetics · lamellae and melting · block-copolymer phase behaviour |

**[Jupyter tutorials](notebooks/)** (render directly on GitHub):
[Getting started](notebooks/01_getting_started.ipynb) ·
[Solutions and phase behaviour](notebooks/02_solutions_and_phase_behaviour.ipynb) ·
[Networks and single chains](notebooks/03_networks_and_single_chains.ipynb) ·
[Dynamics and viscoelasticity](notebooks/04_dynamics_and_viscoelasticity.ipynb)

```bash
python examples/19_phase_diagram_polymer_solution.py   # run one example
python examples/run_all.py                             # run all examples
```

## Validation

Results are checked against exact limits (Gaussian statistics, Kratky–Porod, Flory–Stockmayer, Flory–Huggins
critical point, symmetric-blend binodal, Maxwell crossover, WLF) and published data (Rubinstein & Colby chain
statistics, Fetters et al. plateau moduli, Leibler's (χN)_s = 10.495, Bjerrum and Debye lengths, Manning
condensation of DNA). See the full **[validation report](docs/VALIDATION.md)**; regenerate it with
`python docs/validate.py`.

## Scope and limitations

`polyphys` targets the mean-field and scaling results of an *elementary* course. It uses the lattice
Flory–Huggins model (no compressibility or concentration-dependent χ), pure reptation without
contour-length fluctuations or constraint release, and the Marko–Siggia interpolation for worm-like
chains. Database values are representative literature numbers for teaching and estimates; consult the
original sources for design work.

## Roadmap

- [ ] Notebook versions of the weekly course scripts
- [ ] More PolyPhys Studio pages (block copolymers, crystallisation kinetics)
- [ ] Contour-length fluctuations and constraint release in the tube model
- [ ] Self-consistent-field theory for polymer brushes and interfaces
- [ ] Semiflexible-chain force–extension beyond Marko–Siggia
- [ ] Optional NumPy vectorisation for parameter sweeps

Ideas, bug reports and pull requests are welcome — see [CONTRIBUTING.md](CONTRIBUTING.md) or open an [issue](https://github.com/ktwyw/polyphys/issues).

## Author

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use `polyphys` or its teaching materials, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026polyphys,
  author  = {Wang, Yanwei},
  title   = {polyphys: Elementary Polymer Physics in {Python} for Teaching and Practice},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/ktwyw/polyphys}
}
```

## License

- Code (`src/polyphys/`, `examples/`, `course/`, `showcase/`, `tests/`, and notebook code cells): MIT ([`LICENSE`](LICENSE))
- Text, figures, and notebook outputs: CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)); tabulated literature parameters in `src/polyphys/polymers.py` and `docs/validate.py` remain under the conditions of their original sources (see [`DATA_LICENSE.md`](DATA_LICENSE.md) and [`docs/THEORY.md`](docs/THEORY.md))
