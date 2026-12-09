# Showcase: advanced topics, animations, publication figures and apps

This folder goes beyond the course: small but real simulations of chains, tubes and blends, animations you
can put in a lecture, figures ready for a thesis or paper, and interactive apps. Everything is built on the
tested `polyphys` library, and every advanced result is checked against an exact solution or the literature
(see [`docs/VALIDATION.md`](../docs/VALIDATION.md)).

```bash
pip install -e ".[showcase,apps]"      # numpy, scipy, matplotlib, pillow, streamlit
```

Run any script from a scratch directory; it prints a validation table and writes its figures there.
Set `POLYPHYS_QUICK=1` for a fast, coarse run (a few seconds; this is what the automated tests use).
Full runs take between a few seconds and about two minutes.

```bash
mkdir -p ~/polyphys-runs && cd ~/polyphys-runs
POLYPHYS_QUICK=1 python /path/to/polyphys/showcase/advanced/a01_self_avoiding_walks.py   # quick look
python /path/to/polyphys/showcase/animations/g03_spinodal_decomposition.py               # full quality
```

## Interactive apps (`apps/`)

| App | How to start | What it does |
|---|---|---|
| **PolyPhys Studio** | `streamlit run showcase/apps/polyphys_studio.py` | Six live calculators in your browser: chain dimensions, molar-mass distribution, Flory–Huggins phase diagram, force–extension, viscoelastic models, time–temperature superposition |
| Flory–Huggins explorer | `python showcase/apps/explorer_flory_huggins.py` | Drag sliders for `N`, `chi` and `phi_A` and watch the free-energy curve, the common tangent and the phase diagram respond |
| Maxwell explorer | `python showcase/apps/explorer_maxwell.py` | Change modulus and relaxation time and see creep, stress relaxation and G′/G″ change together |

PolyPhys Studio can be published for free on [Streamlit Community Cloud](https://streamlit.io/cloud)
so that students can use it from a phone. The two explorers need only matplotlib and a desktop.

## Advanced topics (`advanced/`)

| Script | Topic | Validated against |
|---|---|---|
| `a01_self_avoiding_walks.py` | Ideal random walks vs. self-avoiding walks (pivot algorithm in numpy, Rosenbluth cross-check) | Flory exponent ν = 0.5876 (Clisby 2010) vs. 1/2; ⟨R²⟩/⟨R_g²⟩ = 6 and ≈ 6.25 |
| `a02_rouse_brownian_dynamics.py` | Brownian dynamics of an ensemble of bead-spring chains | Rouse τ_p = τ_1/p² (exact discrete modes), D = kT/(Nζ), monomer MSD = (12kTb²t/πζ)^½ |
| `a03_flory_huggins_phase_diagram.py` | Binodal and spinodal of PS/cyclohexane for 20 kg/mol – 10 Mg/mol | Critical-point formulas, equal chemical potentials, mean-field β = ½, Shultz–Flory extrapolation to θ |
| `a04_leibler_rpa_block_copolymers.py` | RPA structure factor of diblock melts approaching the ODT | Leibler (1980): `(χN)_s = 10.495`, `q*R_g = 1.946`; `N/S(q*) = 2[(χN)_s − χN]`; Fredrickson–Helfand shift |
| `a05_worm_like_chain_monte_carlo.py` | Discrete worm-like chains: direct sampling and Metropolis under tension | Kratky–Porod ⟨R²⟩, exact transfer-matrix solution; ~8 % error of the Marko–Siggia interpolation |
| `a06_tube_model_reptation.py` | Primitive-chain Monte Carlo of reptation; Doi–Edwards G(t), G′, G″ | ψ(t) = Σ 8/(p²π²) e^(−p²t/τ_d), τ_d ∝ N³, η₀ = (π²/12) G_N τ_d, J_e G_N = 6/5 |

Each script also discusses the limits of its model: corrections to scaling for short walks, the
concentration dependence of χ that mean-field Flory–Huggins misses, the fluctuation shift of the ODT,
and the contour-length fluctuations that turn η ∝ M³ into the observed M^3.4.

## Animations (`animations/`)

| Script | GIF |
|---|---|
| `g01_random_walk_growth.py` | A random walk and a self-avoiding walk grow side by side; the circles show R ∝ N^0.5 and N^0.588 |
| `g02_rouse_chain_dynamics.py` | A bead-spring chain wriggling in a solvent, with its slow and fast Rouse modes |
| `g03_spinodal_decomposition.py` | A quenched polymer blend demixing (Cahn–Hilliard with Flory–Huggins free energy); the dominant wavevector matches q_max = q_c/√2 and the domains coarsen as t^⅓ |
| `g04_force_extension_stretching.py` | A DNA-like worm-like chain pulled from 5 fN to 20 pN, its extension moving along the Marko–Siggia curve |
| `g05_phase_diagram_temperature_sweep.py` | A polymer solution cooled through its binodal: the state point, the tie line and the common tangent |

The technique is the same in every script: compute a list of frames, then
`FuncAnimation(fig, draw, frames=...)` and `anim.save("name.gif", writer=PillowWriter(fps=...))`.
Each script also saves its last frame as a PNG. `g03` shows how to keep a GIF small: quantise every
frame to a fixed number of colours without dithering.

## Publication-quality figures (`figures/`)

| Script | Figure | Technique shown |
|---|---|---|
| `f01_chain_scaling_figure.py` | Chain size vs. N across solvent quality; R_g of polystyrene in theta and good solvents | Log-log slope triangles, direct labels instead of a legend, a secondary axis in other units |
| `f02_phase_diagram_figure.py` | Flory–Huggins free-energy curves with the common tangent; UCST phase diagrams of PS/cyclohexane | Annotating a construction, °C axis with a θ reference line, shaded two-phase regions |
| `f03_viscoelastic_master_curve.py` | G′, G″ master curve of an entangled PS melt (reptation + Rouse modes) and its WLF shift factors | Colour-mapped isotherms with a colour bar, slope triangles, WLF vs. Arrhenius |
| `f04_force_extension_figure.py` | Force–extension of DNA (Gaussian, FJC, WLC) and stress–stretch of a rubber network | Semi-log force axis, markers plus model curves, model comparison |

All of them use `polyphys.viz`:

```python
from polyphys import viz

with viz.style("paper"):  # or "slides" / "poster"
    fig, ax = viz.figure(width="single")  # 3.5 in journal column
    viz.phase_diagram_chart(ax, N=1000)  # binodal + spinodal of a polymer solution
    viz.savefig(fig, "phase_diagram", ("pdf", "png", "svg"))  # vector + 300-dpi raster
```

`viz.style` sets journal conventions (inward ticks, thin lines, embedded TrueType fonts) and the
Okabe–Ito colour-blind-safe palette (`viz.COLORS`). Ready-made charts include `phase_diagram_chart`,
`force_extension_chart`, `dynamic_moduli_chart`, `distribution_chart`, `chain_conformation` and
`master_curve_chart`; `viz.label_panels` adds (a), (b), (c).

## Challenges for students

1. **Self-avoiding walks:** fit ⟨R²⟩ = A N^2ν (1 + B N^−0.53) to the pivot data of `a01` to include the
   leading correction to scaling. How close to ν = 0.5876 do you get? Add an attraction between non-bonded
   neighbours and find the θ point where ν = ½.
2. **Zimm dynamics:** add hydrodynamic interactions (Rotne–Prager tensor) to the Brownian dynamics of `a02`
   and show that τ_1 changes from N² to N^(3ν).
3. **Contour-length fluctuations:** let the tube length of the primitive chains in `a06` fluctuate (chain ends
   retracting by Rouse motion) and measure the apparent exponent of τ_d(N). Do you approach 3.4?
4. **Off-critical quench:** run `g03` with φ₀ = 0.3 or 0.35: droplets instead of a bicontinuous pattern. Add
   thermal noise (Cahn–Hilliard–Cook) and quench between the binodal and the spinodal to see nucleation.
5. **Block copolymers:** extend `a04` to the Ohta–Kawasaki free energy and simulate the lamellae that form
   above (χN)_ODT with the spectral solver of `g03`.
6. **Apps:** add a page to PolyPhys Studio (e.g. rubber elasticity with `polyphys.rubber`, or a Rouse/reptation
   G′, G″ calculator with `polyphys.dynamics`).
7. **Figures:** reproduce a figure from Rubinstein & Colby with `viz.style("paper")`.
