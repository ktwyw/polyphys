# Computational Polymer Physics in Python

**Chain statistics, solution thermodynamics, networks, dynamics, viscoelasticity, and phase transitions — Learning by Computing**

Welcome to *Computational Polymer Physics in Python*. This open book develops the physical models, mathematical derivations, and numerical methods of polymer physics from first principles across **16 executed chapter notebooks** and **16 executed worked-solution notebooks**, backed by **`polyphys`**, a zero-dependency pure-Python scientific package paired with optional NumPy/SciPy stochastic simulations, publication figures, and interactive explorers.

![Spinodal decomposition of a symmetric polymer blend quenched into the Flory-Huggins spinodal region](images/spinodal_decomposition.gif)

*Part II in motion (Chapters 05–07): 2D semi-implicit Fourier-spectral Cahn–Hilliard evolution of a symmetric binary polymer blend quenched inside the Flory–Huggins spinodal $\chi N > 2$, coarsening a bicontinuous domain morphology whose early-stage characteristic wavelength obeys $\Lambda_m = 2\pi / q_m$ while conserving mean composition $\langle\phi\rangle = 0.5$ and decreasing total free energy monotonically.*

## Place in the *Learning by Computing* Polymer & Rheology Series

| Book | Scope & Level | Core Focus |
|---|---|---|
| **[Polymer Physics](https://github.com/ktwyw/polyphys)** *(this book)* | Upper-level undergraduate & entry graduate | Molar-mass distributions, polymerization & gelation, ideal/real/worm-like chains, Flory–Huggins solutions & blends, Leibler RPA, rubber networks & swelling, Rouse/Zimm/reptation dynamics, passive Prony LVE, glass transition, crystallization, polyelectrolytes |
| **[Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate & entry graduate | Continuum kinematics, rotational & capillary rheometry, GNF & ideal yield-stress channel flows, stiff LVE ODE time stepping, Prony identifiability, rotating-frame & Langevin bridges |
| **[Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** | Graduate & engineering modeling | 3D objective tensor closures (Oldroyd-B, FENE-P, Giesekus, Rolie-Poly, Pom-Pom), Brownian dynamics with hydrodynamic interactions, augmented-Lagrangian viscoplasticity, 2D DEVSS-G solvers |
| **[Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD (after Owens & Phillips) | Fredholm/GCV spectrum inversion, Chebyshev spectral elements, LBB-stable mixed FEM, Petrov–Galerkin LUST, *a posteriori* *p*-adaptivity, 3D FENE hysteresis & viscoelastic LBM |

## How every chapter works

Every chapter poses a concrete physical question, derives the governing equations step by step with explicit dimensional conventions, writes out the core numerical algorithm transparently in Python/NumPy before calling `polyphys`, and tests the result against an **independent verification benchmark** — exact analytical identities, thermodynamic conservation laws, log-coordinate root brackets, Monte Carlo / Brownian-dynamics ensembles, or synthetic noisy inverse recovery.

Throughout the volume, every benchmark and figure panel is classified honestly by evidentiary tier:
- **Tier 1 — Independent Numerical Verification:** Discrete quadrature, ODE/PDE integration, root-finding, or stochastic simulation checked against closed-form analytical limits or conservation invariants.
- **Tier 2 — Synthetic Inverse Recovery:** Forward-generated synthetic observations with stated noise models inverted to recover known generating parameters (such as Zimm light scattering, passive NNLS Prony spectra, Avrami kinetics, and capstone Monte Carlo uncertainty).
- **Tier 3 — Tabulated Literature Reference Benchmarks:** Representative experimental parameters compiled from primary handbooks and papers (Rubinstein and Colby 2003; Fetters et al. 1994; Brandrup, Immergut, and Grulke 1999), cited explicitly and separated from solver error checks.

## Structure of the book

- **Part I — Chain Architecture, Statistics & Single-Molecule Elasticity (Chapters 00–04):** Unit discipline and molar-mass moments $M_n, M_w, M_z, M_v, \mathcal{D}$, Carothers step-growth, Flory–Stockmayer gelation and Skeist copolymer composition drift, FJC/FRC/RIS Kuhn mapping and Kratky–Porod worm-like filaments, Mayer excluded volume, thermal blobs and Rosenbluth self-avoiding walks, and Langevin versus Marko–Siggia single-chain force–extension.
- **Part II — Solution Thermodynamics, Characterization & Self-Assembly (Chapters 05–08):** Flory–Huggins mixing free energy and log-coordinate common-tangent binodals, dilute osmometry, Zimm light scattering, Huggins/Kraemer viscometry and semidilute des Cloizeaux scaling, Helfand–Tagami/Broseta blend interfaces and 2D Cahn–Hilliard spinodal decomposition, and Leibler RPA microphase separation in diblock copolymers.
- **Part III — Networks, Chain Dynamics & Viscoelastic Rheology (Chapters 09–12):** Affine, phantom, Mooney–Rivlin, and finite-extensibility rubber networks alongside Flory–Rehner gel swelling, Rouse normal modes, Euler–Maruyama Brownian dynamics and Zimm hydrodynamics, tube confinement and 1D first-passage Doi–Edwards reptation survival, and active-set Lawson–Hanson NNLS Prony inversion with WLF time–temperature superposition.
- **Part IV — Glass Transition, Semicrystalline Solids, Polyelectrolytes & Design (Chapters 13–15):** Dilatometric $T_g$, Doolittle free volume, WLF–VFT equivalence, Angell fragility and Fox/Gordon–Taylor plasticization, Avrami crystallization, Gibbs–Thomson melting, Hoffman–Weeks extrapolation and Lauritzen–Hoffman bell-curve growth, and Manning/OSF/Donnan polyelectrolyte physics culminating in a multi-constraint polymer selection capstone.

## Author

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan
[wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)
