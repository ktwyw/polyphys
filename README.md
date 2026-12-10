<div align="center">

# Computational Polymer Physics in Python

## Chain statistics, Flory–Huggins solutions, block-copolymer RPA, rubber elasticity, Rouse/reptation dynamics, viscoelasticity, the glass transition and crystallization, from scratch

**An open book of 32 executed Jupyter notebooks (16 chapters and 16 worked solutions) backed by a
zero-dependency pure-Python library (`polyphys`): every physical model and numerical algorithm is
derived step by step, written out transparently, and checked against exact analytical solutions,
thermodynamic invariants, or tabulated primary-literature benchmarks.**

[![tests](https://github.com/ktwyw/polyphys/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/polyphys/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/polyphys/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/polyphys/)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](pyproject.toml)
[![Core dependencies](https://img.shields.io/badge/core%20dependencies-none-brightgreen.svg)](pyproject.toml)
[![Notebooks](https://img.shields.io/badge/notebooks-32%20executed-brightgreen.svg)](#whats-inside)
[![Code: MIT](https://img.shields.io/badge/code-MIT-green.svg)](LICENSE)
[![Text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey.svg)](DATA_LICENSE.md)

<a href="docs/images/spinodal_decomposition.gif"><img src="docs/images/spinodal_decomposition.gif" width="800" alt="2D semi-implicit Cahn-Hilliard spinodal decomposition of a symmetric polymer blend quenched inside the Flory-Huggins spinodal"></a>

<sub>2D semi-implicit Fourier-spectral Cahn–Hilliard evolution of a symmetric binary polymer blend quenched inside the Flory–Huggins spinodal (&chi;<i>N</i> &gt; 2), coarsening a bicontinuous morphology whose early-stage fastest-growing wavelength obeys &Lambda;<sub><i>m</i></sub> = 2&pi;/<i>q<sub>m</sub></i> while conserving mean composition and decreasing free energy monotonically (Chapter 07; <code>showcase/animations/g03_spinodal_decomposition.py</code>).</sub>

</div>

---

How large is a dissolved macromolecule, when does a polymer solution or blend separate into two coexisting phases, why does a rubber warm up when stretched adiabatically, how does topological tube confinement slow melt relaxation from $N^2$ to $N^3$, and how do free volume and secondary nucleation govern the glass transition and lamellar crystallization? This open book works through the physics and numerical methods of **Rubinstein & Colby, *Polymer Physics* (2003)**, **Flory, *Principles of Polymer Chemistry* (1953)**, **Doi & Edwards, *The Theory of Polymer Dynamics* (1986)**, **Hiemenz & Lodge, *Polymer Chemistry* (2007)**, and **Strobl, *The Physics of Polymers* (2007)** across **16 chapters** in **four parts**, accompanied by **16 executed worked-solution notebooks** in [`solutions/`](solutions/), a zero-dependency pure-Python calculation toolkit **`polyphys`** (with CLI calculator), **150 weekly lecture/lab scripts** in [`course/`](course/), **50 worked scripts** in [`examples/`](examples/), and interactive apps in [`showcase/`](showcase/).

> **Start in 60 seconds:** read the [typeset Jupyter Book online](https://ktwyw.github.io/polyphys/), open [Chapter 05 — Flory–Huggins Phase Equilibria](notebooks/part2_solutions_blends/05_flory_huggins_phase_equilibria.ipynb) or [Chapter 11 — Entanglements & Tube Reptation](notebooks/part3_networks_dynamics/11_entanglements_and_tube_reptation.ipynb) directly on GitHub (every notebook is stored executed with 200-dpi figures, passing assertions, and a Google Colab install fallback), or launch PolyPhys Studio locally via `pip install -e ".[apps]"` and `streamlit run showcase/apps/polyphys_studio.py`.

> **Status:** version 1.0.0. All 16 chapters and 16 worked-solution notebooks are executed and verified alongside 930+ unit tests, doctests, script smoke tests, and [107 stratified verification benchmarks](docs/VALIDATION.md).

---

## Place in the *Learning by Computing* Polymer & Rheology Series

| Volume | Audience & Focus | Core Scope |
|---|---|---|
| **[Polymer Physics](https://github.com/ktwyw/polyphys)** *(this book)* | Upper-level undergraduate & entry graduate | Chain statistics, polymerization & gelation, Flory–Huggins solutions & blends, Leibler RPA, rubber elasticity & swelling, Rouse/Zimm/reptation dynamics, passive Prony LVE, glass transition, crystallization, polyelectrolytes |
| **[Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals)** | Upper-level undergraduate & entry graduate | Continuum kinematics, rotational & capillary rheometry, GNF & ideal yield-stress channel flows, stiff LVE ODE time stepping, Prony identifiability, rotating-frame & Langevin bridges |
| **[Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied)** | Graduate & engineering modeling | 3D objective tensor closures (Oldroyd-B, FENE-P, Giesekus, Rolie-Poly, Pom-Pom), Brownian dynamics with hydrodynamic interactions, augmented-Lagrangian viscoplasticity, 2D DEVSS-G solvers |
| **[Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced)** | Research & viscoelastic CFD (after Owens & Phillips) | Tikhonov/GCV spectrum inversion, Chebyshev spectral elements, LBB-stable mixed FEM, Petrov–Galerkin LUST, *a posteriori* *p*-adaptivity, 3D FENE hysteresis & viscoelastic LBM |

---

## What the checks show

<p align="center">
<a href="docs/images/checks_overview.png"><img src="docs/images/checks_overview.png" width="800" alt="Left: 1D Brownian tube-escape survival fraction matching the exact Doi-Edwards odd-mode series. Right: active-set Lawson-Hanson NNLS Prony recovery enforcing G_k >= 0 contrasted against unconstrained OLS oscillations"></a>
</p>

*Representative verification checks: (a) 1D absorbing-boundary primitive-chain Brownian survival fraction for $M = 5000$ trajectories matching the exact Doi–Edwards odd-mode series $\psi(t) = \sum_{p\ \mathrm{odd}} \frac{8}{\pi^2 p^2}e^{-p^2 t/\tau_{\mathrm{rep}}}$ (Chapter 11); (b) active-set Householder-QR Lawson–Hanson NNLS Prony inversion (`polyphys.viscoelasticity.fit_prony`) enforcing thermodynamic passivity $G_k \ge 0$ versus oscillating unconstrained least squares on a stretched-exponential relaxation decay (Chapter 12).*

| Chapter & Check | Model / Algorithm | Independent Reference / Invariant | Agreement |
|---|---|---|---|
| Ch. 00: molar-mass moments | discrete & log-grid $M_n, M_w, M_z, M_v$ & SEC trace quadrature | exact Flory $1+p$, Poisson $1+\nu/(\nu+1)^2$, Schulz–Zimm $1+1/k$, log-normal $M_z/M_w = \mathcal{D}$ | $< 2\times 10^{-3}$ across $\mathcal{D} \in [1.01, 50]$ |
| Ch. 01: polymerization & Skeist | Carothers $X_n(p,r)$, Flory–Stockmayer $p_c$, midpoint Skeist ODE | stoichiometric limit $(1+r)/(1-r)$; ideal azeotrope $F_1 = f_1$; monomer mass balance | machine precision below $10^{-12}$ |
| Ch. 02: ideal chains & WLC | bond-correlation Toeplitz sum, Kuhn mapping, Benoit–Doty $R_g^2$ | Gaussian radial PDF $\int_0^\infty 4\pi R^2 P(R)\ dR = 1$; small-$L/l_p$ rigid-rod Taylor series | $< 10^{-10}$ rod limit; exact $g_{\mathrm{ring}} = 1/2$ |
| Ch. 03: real chains & SAW MC | Mayer $f(r)$ quadrature, bisection $\alpha(z)$, Rosenbluth/pivot SAW | continuous $R_g(N)$ across thermal blob $N = g_T$; 3D RG exponent $\nu = 0.588$ | monotone $R_g(N)$; $\hat{\nu}_{\mathrm{SAW}} \approx 0.59$ |
| Ch. 04: single-chain elasticity | bracketed $\mathcal{L}^{-1}(u)$, Legendre FJC $\Delta F$, Marko–Siggia WLC | numerical force-extension work $\int_0^x f(x')\ dx'$; $3k_B T/(Nb^2)$ low-force slope | $< 10^{-5}$ at $x/R_{\max} = 0.99$ |
| Ch. 05: Flory–Huggins binodals | log-coordinate $(u = \ln\phi', v = \ln(1-\phi''))$ common tangent | equal exchange chemical potentials $\Delta\mu_s, \Delta\mu_p$ & critical $(\phi_c, \chi_c)$ | $< 10^{-11}$ up to $\chi N = 100$ |
| Ch. 06: scattering & viscometry | synthetic Zimm double extrapolation, Debye/Kratky, Huggins/Kraemer | generating $(M_w, R_g, A_2)$ recovery; Kratky $(qR_g)^2 P(q) \to 2$; des Cloizeaux $c^{2.31}$ | exact noiseless & unbiased MC Zimm recovery |
| Ch. 07: blends & Cahn–Hilliard | Broseta finite-$N$ interface; 2D semi-implicit spectral Cahn–Hilliard | mass conservation $\langle\phi\rangle = \phi_0$, monotone $dF/dt \le 0$, fastest mode $q_m$ | $\lvert\Delta\langle\phi\rangle\rvert < 10^{-14}$; peak tracks $q_m$ |
| Ch. 08: diblock Leibler RPA | golden-section $\min_x F(x,f)$ on $S(q)/N = [F(x,f) - 2\chi N]^{-1}$ | Leibler (1980) symmetric $(\chi N)_s = 10.495$ and $q^{\ast}R_g = 1.946$; correlation hole $S(0)=0$ | $4$ significant digits (`10.495`, `1.946`) |
| Ch. 09: rubber & gel swelling | neo-Hookean, Mooney–Rivlin, 3-chain $\mathcal{L}^{-1}$, log-gap Flory–Rehner | small-strain $E = 3G$, phantom $(1-2/f)$, swelling round-trip across $\chi \in [0.2, 50]$ | $< 10^{-7}$ residual up to $\chi = 20$ |
| Ch. 10: Rouse BD & Zimm | discrete sine-mode MSD & Euler–Maruyama bead-spring BD | exact internal plateau $2R_g^2 = (N^2-1)b^2/(3N)$, COM $6 D_R t$, odd-mode $\langle\mathbf{R}(t)\cdot\mathbf{R}(0)\rangle$ | $< 3\%$ BD ensemble agreement |
| Ch. 11: tube confinement | Fetters $4/5$ plateau $G_N^0$; 1D absorbing-tube escape Monte Carlo | Doi–Edwards survival $\sum_{p\ \mathrm{odd}} \frac{8}{\pi^2 p^2}e^{-p^2 t/\tau_{\mathrm{rep}}}$; $\int_0^\infty G(t)\ dt = \frac{\pi^2}{12}G_N^0\tau_{\mathrm{rep}}$ | $< 1.5\%$ MC survival; $10^{-4}$ viscosity integral |
| Ch. 12: passive Prony & TTS | Householder-QR Lawson–Hanson NNLS & mode-windowed Boltzmann integral | KKT passivity $G_k \ge 0$, Kramers–Kronig log-loss area, startup at $t = 10^6\tau_{\min}$, WLF collapse | $10^{-6}$ multi-decade Boltzmann accuracy |
| Ch. 13: glass transition | dilatometric $V(T)$ intersection, Doolittle $\to$ WLF $\leftrightarrow$ VFT, Fox | exact VFT equivalence $T_0 = T_g - C_2$, $B = 2.303 C_1 C_2$; Angell fragility $m = C_1^g T_g / C_2^g$ | $10^{-12}$ WLF–VFT viscosity parity |
| Ch. 14: crystallization | Avrami double-log fit, Gibbs–Thomson $T_m(l)$, Lauritzen–Hoffman $G(T)$ | analytical half-time $(\ln 2 / k)^{1/n}$; Hoffman–Weeks $T_m = T_c$ equilibrium $T_m^0$ | $10^{-9}$ synthetic parameter recovery |
| Ch. 15: polyelectrolytes & design | multivalent Manning/OSF $l_p(I)$, Donnan $\Pi$, 500-draw MC film selection | DNA $f_{\mathrm{cond}} = 0.762$, $l_{\mathrm{OSF}} \propto I^{-1}$, salt-free $\Pi \to c_p R T$; joint $(M_n, \mathcal{D}, T)$ window | $< 10^{-12}$ Donnan limits; verified feasible window |

See the complete stratified **[Verification Record (`docs/VALIDATION.md`)](docs/VALIDATION.md)** (regenerated by `python docs/validate.py`).

---

## Physics in motion

| | |
|:-:|:-:|
| [<img src="docs/images/random_walk_growth.gif" width="400" alt="Comparison of a growing 3D ideal random walk and a swollen self-avoiding walk">](docs/images/random_walk_growth.gif)<br>Excluded volume swells a growing chain: $R \sim N^{0.5}$ vs $N^{0.588}$ (Ch. 02–03) | [<img src="docs/images/force_extension_stretching.gif" width="400" alt="Single-molecule worm-like chain stretching curve along the Marko-Siggia law">](docs/images/force_extension_stretching.gif)<br>Stretching a worm-like chain along the Marko–Siggia law (Ch. 04) |
| [<img src="docs/images/phase_diagram_temperature_sweep.gif" width="400" alt="Cooling a polymer solution across its Flory-Huggins UCST binodal and spinodal">](docs/images/phase_diagram_temperature_sweep.gif)<br>Cooling a polymer solution across its Flory–Huggins UCST binodal (Ch. 05) | [<img src="docs/images/rouse_chain_dynamics.gif" width="400" alt="Brownian dynamics trajectory of a Rouse bead-spring polymer chain">](docs/images/rouse_chain_dynamics.gif)<br>Overdamped Brownian dynamics of a Rouse bead-spring chain (Ch. 10) |

---

## Gallery

One publication figure from each of the 16 book chapters (click any panel to view full resolution):

| | |
|---|---|
| [<img src="docs/images/ch00_molar_mass.png" width="400" alt="Ch. 00 Flory, Poisson, and Schulz-Zimm molar-mass distributions and unit discipline">](docs/images/ch00_molar_mass.png)<br>Ch. 00: Flory, Poisson, and Schulz–Zimm distributions and SEC moments | [<img src="docs/images/ch01_polymerization.png" width="400" alt="Ch. 01 Carothers stoichiometric ceiling, gelation, and Skeist copolymer drift">](docs/images/ch01_polymerization.png)<br>Ch. 01: Carothers stoichiometric limit, gel point, and Skeist drift |
| [<img src="docs/images/ch02_ideal_chains.png" width="400" alt="Ch. 02 Kratky-Porod rod-to-coil crossover and 3D Gaussian end-to-end PDF">](docs/images/ch02_ideal_chains.png)<br>Ch. 02: Kratky–Porod rod-to-coil crossover and Gaussian $P(R)$ | [<img src="docs/images/ch03_real_chains_saw.png" width="400" alt="Ch. 03 Random walk vs self-avoiding walk scaling and thermal-blob crossover">](docs/images/ch03_real_chains_saw.png)<br>Ch. 03: Rosenbluth SAW exponent $\nu \approx 0.588$ and thermal blobs |
| [<img src="docs/images/ch04_single_chain.png" width="400" alt="Ch. 04 Gaussian, Langevin FJC, and Marko-Siggia WLC DNA force-extension">](docs/images/ch04_single_chain.png)<br>Ch. 04: Langevin FJC vs Marko–Siggia WLC $\lambda$-DNA stretching | [<img src="docs/images/ch05_flory_huggins.png" width="400" alt="Ch. 05 Flory-Huggins common-tangent construction and PS/cyclohexane UCST">](docs/images/ch05_flory_huggins.png)<br>Ch. 05: Common-tangent construction and PS/cyclohexane binodals |
| [<img src="docs/images/ch06_zimm_semidilute.png" width="400" alt="Ch. 06 Synthetic Zimm double extrapolation and semidilute des Cloizeaux scaling">](docs/images/ch06_zimm_semidilute.png)<br>Ch. 06: Zimm light-scattering grid and des Cloizeaux $\Pi \propto c^{2.31}$ | [<img src="docs/images/ch07_cahn_hilliard.png" width="400" alt="Ch. 07 2D Cahn-Hilliard spinodal morphology and linear growth dispersion">](docs/images/ch07_cahn_hilliard.png)<br>Ch. 07: 2D Cahn–Hilliard spinodal morphology and dispersion peak $q_m$ |
| [<img src="docs/images/ch08_leibler_rpa.png" width="400" alt="Ch. 08 Leibler RPA diblock correlation hole and microphase diagram">](docs/images/ch08_leibler_rpa.png)<br>Ch. 08: Leibler RPA correlation-hole peak and diblock phase map | [<img src="docs/images/ch09_rubber_swelling.png" width="400" alt="Ch. 09 Affine, phantom, Mooney-Rivlin, finite-extensibility rubber and Flory-Rehner swelling">](docs/images/ch09_rubber_swelling.png)<br>Ch. 09: Rubber network models up to $\lambda_{\max} = \sqrt{N}$ and gel swelling |
| [<img src="docs/images/ch10_rouse_zimm.png" width="400" alt="Ch. 10 Rouse Brownian dynamics subdiffusion and Rouse vs Zimm dynamic moduli">](docs/images/ch10_rouse_zimm.png)<br>Ch. 10: Rouse BD $t^{1/2}$ monomer subdiffusion and Zimm $\omega^{2/3}$ moduli | [<img src="docs/images/ch11_tube_reptation.png" width="400" alt="Ch. 11 1D Brownian tube survival vs Doi-Edwards series and M^3.4 melt viscosity">](docs/images/ch11_tube_reptation.png)<br>Ch. 11: 1D tube-escape survival $\psi(t)$ and $M^1 \to M^{3.4}$ melt viscosity |
| [<img src="docs/images/ch12_prony_tts.png" width="400" alt="Ch. 12 Passive Lawson-Hanson NNLS Prony inversion and WLF master curve">](docs/images/ch12_prony_tts.png)<br>Ch. 12: Passive NNLS Prony spectrum and WLF time–temperature master curve | [<img src="docs/images/ch13_glass_fragility.png" width="400" alt="Ch. 13 Angell glass fragility plot and Fox / Gordon-Taylor / Flory-Fox Tg laws">](docs/images/ch13_glass_fragility.png)<br>Ch. 13: Angell fragility steepness plot and blend/plasticizer $T_g$ laws |
| [<img src="docs/images/ch14_crystallization.png" width="400" alt="Ch. 14 Avrami isothermal crystallization and Lauritzen-Hoffman growth bell curve">](docs/images/ch14_crystallization.png)<br>Ch. 14: Avrami crystallization isotherms and Lauritzen–Hoffman bell curve | [<img src="docs/images/ch15_polyelectrolytes.png" width="400" alt="Ch. 15 Manning/OSF electrostatic persistence length and Donnan osmotic pressure">](docs/images/ch15_polyelectrolytes.png)<br>Ch. 15: Manning/OSF electrostatic persistence and multi-constraint design |

---

## Installation

Requires Python 3.9 or later (`polyphys` core has **zero external dependencies**).

```bash
git clone https://github.com/ktwyw/polyphys.git
cd polyphys
pip install -e .               # zero-dependency pure-Python calculation library + CLI
pip install -e ".[notebooks]"  # plus NumPy, SciPy, Matplotlib, Pillow, and notebook tools
pip install -e ".[dev]"        # plus pytest, pytest-cov, and ruff
pip install -e ".[book]"       # plus Jupyter Book 2 (MyST)
pytest -q
```

## Quick start

```python
from polyphys import POLYMERS, FloryHuggins, GeneralizedMaxwell, dynamics, rubber, single_chain
from polyphys.real_chain import polymer_chain_size

ps = POLYMERS["PS"]  # atactic polystyrene: b = 1.8 nm, M_0 = 720 g/mol, C_inf = 9.5
print(round(ps.kuhn_segments(1e5), 1), round(ps.radius_of_gyration(1e5), 2))
# -> 138.9 8.66

swollen = polymer_chain_size(ps, 1e5, chi=0.44)
print(swollen.regime, round(swollen.size, 2), round(swollen.radius_of_gyration, 2))
# -> swollen coil 22.74 9.15

fh = FloryHuggins(N=100, chi=0.7)
print(tuple(round(x, 4) for x in fh.binodal()))
# -> (0.0015, 0.3714)

f_dna = single_chain.wlc_force(extension=8000, contour_length=16400, persistence_length=50, temperature=298)
g_net = rubber.modulus_from_mx(density=0.97, Mx=5000, temperature=298)
melt = dynamics.EntangledMelt(ps, 3e5, temperature=433, zeta=1e-9)
gm = GeneralizedMaxwell([1e5, 1e4], [1.0, 10.0])
print(f"DNA f = {f_dna*1e12:.3f} pN | G = {g_net/1e6:.2f} MPa | Z = {melt.Z:.1f} | eta_0 = {gm.zero_shear_viscosity:.0e} Pa s")
# -> DNA f = 0.097 pN | G = 0.48 MPa | Z = 22.6 | eta_0 = 2e+05 Pa s
```

---

## What's inside

**Part I — Chain Architecture, Statistics & Single-Molecule Elasticity**

| Chapter | Topics | Checked against |
|---|---|---|
| [00. Polymer quantities, units, and molar-mass distributions](notebooks/part1_chains_elasticity/00_polymer_units_and_molar_mass.ipynb) | database lookup, SI/lab unit conversion, $M_n, M_w, M_z, M_v, \mathcal{D}$, Flory/Poisson/Schulz–Zimm/log-normal, SEC traces | Cauchy–Schwarz $M_w \ge M_n$; exact moment identities across $\mathcal{D} \in [1.01, 50]$ |
| [01. Step-growth, chain-growth, copolymer drift, and gelation](notebooks/part1_chains_elasticity/01_polymerization_kinetics_and_gelation.ipynb) | Carothers $X_n(p,r)$, monofunctional stoppers, Flory–Stockmayer $p_c$, Mayo chain transfer, Mayo–Lewis & Skeist ODE | stoichiometric ceiling $(1+r)/(1-r)$; azeotropic feed invariance; mass balance |
| [02. Ideal chain conformations, Kuhn mapping, and semiflexible filaments](notebooks/part1_chains_elasticity/02_ideal_chains_and_architectures.ipynb) | FJC/FRC/RIS bond correlations, Kuhn $(N, b)$, 3D Gaussian $P(\mathbf{R})$, ring/star $g$-factors, Kratky–Porod & Benoit–Doty | Toeplitz double sum; $\int 4\pi R^2 P(R)\ dR = 1$; rigid-rod & coil asymptotes |
| [03. Excluded volume, thermal blobs, and self-avoiding walks](notebooks/part1_chains_elasticity/03_real_chains_blobs_and_saw.ipynb) | Mayer $f$-function, Flory $\alpha^5 - \alpha^3 = \frac{134}{105}z$, thermal blobs $g_T$, Rosenbluth importance-weighted SAW MC | monotone $R_g(N)$ across $N = g_T$; 3D RG exponent $\nu = 0.588$ vs ideal $1/2$ |
| [04. Single-chain entropic elasticity: freely jointed and worm-like chains](notebooks/part1_chains_elasticity/04_single_chain_elasticity_and_wlc.ipynb) | Gaussian spring, exact vs Cohen Padé $\mathcal{L}^{-1}$, Legendre FJC $\Delta F$, Marko–Siggia $\lambda$-DNA, Pincus blobs | force-extension quadrature $\int f\ dx$; $(1 - x/L)^{-2}$ WLC vs $(1 - x/L)^{-1}$ FJC |

**Part II — Solution Thermodynamics, Characterization & Self-Assembly**

| Chapter | Topics | Checked against |
|---|---|---|
| [05. Flory–Huggins lattice thermodynamics and phase equilibria](notebooks/part2_solutions_blends/05_flory_huggins_phase_equilibria.ipynb) | mixing entropy asymmetry, spinodal, critical $(\phi_c, \chi_c)$, log-coordinate common-tangent binodal, PS/cyclohexane UCST | chemical-potential equality $\Delta\mu_s' = \Delta\mu_s''$, $\Delta\mu_p' = \Delta\mu_p''$; lever rule |
| [06. Dilute and semidilute solutions: osmometry, scattering, and viscometry](notebooks/part2_solutions_blends/06_dilute_semidilute_characterization.ipynb) | virial $A_2(\chi)$, overlap $c^{\ast}$, des Cloizeaux $\Pi \propto c^{2.31}$, Debye/Kratky, Zimm SLS, DLS, Huggins/Kraemer | synthetic Zimm $(M_w, R_g, A_2)$ recovery; $M$-independent semidilute collapse |
| [07. Polymer blends, interfacial profiles, and spinodal decomposition](notebooks/part2_solutions_blends/07_blends_interfaces_and_spinodal.ipynb) | $\chi_c = 2/N$, Helfand–Tagami & Broseta interfaces, blend RPA, 2D semi-implicit spectral Cahn–Hilliard solver | exact symmetric binodal; mass conservation $\langle\phi\rangle = \phi_0$; growth peak $q_m$ |
| [08. Block copolymer microphase separation and Leibler RPA](notebooks/part2_solutions_blends/08_block_copolymers_and_leibler_rpa.ipynb) | correlation hole $S(0)=0$, Leibler $F(x,f)$, $(\chi N)_s = 10.495$ vs asymmetric first-order ODT, Semenov $N^{2/3}\chi^{1/6}$ | golden-section $(\chi N)_s(0.5) = 10.495$, $q^{\ast}R_g = 1.946$; $f \leftrightarrow 1-f$ symmetry |

**Part III — Networks, Chain Dynamics & Viscoelastic Rheology**

| Chapter | Topics | Checked against |
|---|---|---|
| [09. Rubber networks, finite extensibility, and gel swelling](notebooks/part3_networks_dynamics/09_rubber_networks_and_swelling.ipynb) | affine vs phantom $(1-2/f)$, Mooney–Rivlin plot, 3-chain Langevin $\lambda_{\max} = \sqrt{N}$, thermoelasticity, Flory–Rehner | incompressible $E = 3G$; log-gap swelling inversion across $\chi \in [0.2, 50]$ |
| [10. Unentangled dynamics: Rouse modes, Brownian simulation, and Zimm hydrodynamics](notebooks/part3_networks_dynamics/10_rouse_zimm_and_brownian_dynamics.ipynb) | discrete sine-mode Rouse matrix, monomer $t^{1/2}$ MSD, Euler–Maruyama bead-spring BD, Zimm $\tau_Z \sim R^3$ & $\omega^{2/3}$ | exact finite-$N$ plateau $2R_g^2$; COM $6 D_R t$; odd-mode $\langle\mathbf{R}(t)\cdot\mathbf{R}(0)\rangle$ |
| [11. Entangled polymer melts: tube confinement and Doi–Edwards reptation](notebooks/part3_networks_dynamics/11_entanglements_and_tube_reptation.ipynb) | Fetters $4/5$ plateau $G_N^0$, $\tau_0 \ll \tau_e \ll \tau_R \ll \tau_{\mathrm{rep}}$, 1D tube-escape MC, $M^3$ vs $M^{3.4}$ viscosity | Doi–Edwards survival series $\psi(t)$; $G_N^0 J_e^0 = 6/5$; Fetters table benchmarks |
| [12. Linear viscoelasticity, passive Prony inversion, and time–temperature superposition](notebooks/part3_networks_dynamics/12_linear_viscoelasticity_prony_and_tts.ipynb) | Maxwell/Zener, Householder-QR Lawson–Hanson NNLS Prony fit, mode-windowed Boltzmann integral, WLF master curve | KKT non-negativity $G_k \ge 0$; Kramers–Kronig sum rule; multi-isotherm WLF collapse |

**Part IV — Glass Transition, Semicrystalline Solids, Polyelectrolytes & Design**

| Chapter | Topics | Checked against |
|---|---|---|
| [13. The glass transition: free volume, fragility, plasticization, and physical ageing](notebooks/part4_transitions_design/13_glass_transition_free_volume_and_ageing.ipynb) | dilatometric $T_g$, cooling-rate shift, Doolittle $\to$ WLF $\leftrightarrow$ VFT, Angell fragility $m$, Flory–Fox/Fox/Gordon–Taylor, KWW | exact WLF–VFT equivalence $T_0 = T_g - C_2$; Fox plasticizer inversion |
| [14. Semicrystalline polymers: lamellar thermodynamics, Avrami, and Lauritzen–Hoffman kinetics](notebooks/part4_transitions_design/14_semicrystalline_polymers_and_kinetics.ipynb) | density vs DSC $X_c$, Avrami $1 - e^{-kt^n}$, Gibbs–Thomson $T_m(l)$, Hoffman–Weeks $T_m^0$, Lauritzen–Hoffman $G(T)$ | exact spherulite $k = \frac{4\pi}{3}N_0 G^3$; double-log Avrami & Hoffman–Weeks recovery |
| [15. Polyelectrolytes and multi-constraint polymer selection capstone](notebooks/part4_transitions_design/15_polyelectrolytes_and_design_capstone.ipynb) | multivalent Manning condensation, OSF $l_p(I)$, Donnan equilibrium, competing-constraint hot-fill film selection + 500-draw MC UQ | DNA $f_{\mathrm{cond}} = 0.762$; Donnan high/zero-salt limits; adverse-tolerance reliability |

Executed worked solutions: [Ch. 00](solutions/part1_chains_elasticity/00_polymer_units_and_molar_mass_solutions.ipynb) · [Ch. 01](solutions/part1_chains_elasticity/01_polymerization_kinetics_and_gelation_solutions.ipynb) · [Ch. 02](solutions/part1_chains_elasticity/02_ideal_chains_and_architectures_solutions.ipynb) · [Ch. 03](solutions/part1_chains_elasticity/03_real_chains_blobs_and_saw_solutions.ipynb) · [Ch. 04](solutions/part1_chains_elasticity/04_single_chain_elasticity_and_wlc_solutions.ipynb) · [Ch. 05](solutions/part2_solutions_blends/05_flory_huggins_phase_equilibria_solutions.ipynb) · [Ch. 06](solutions/part2_solutions_blends/06_dilute_semidilute_characterization_solutions.ipynb) · [Ch. 07](solutions/part2_solutions_blends/07_blends_interfaces_and_spinodal_solutions.ipynb) · [Ch. 08](solutions/part2_solutions_blends/08_block_copolymers_and_leibler_rpa_solutions.ipynb) · [Ch. 09](solutions/part3_networks_dynamics/09_rubber_networks_and_swelling_solutions.ipynb) · [Ch. 10](solutions/part3_networks_dynamics/10_rouse_zimm_and_brownian_dynamics_solutions.ipynb) · [Ch. 11](solutions/part3_networks_dynamics/11_entanglements_and_tube_reptation_solutions.ipynb) · [Ch. 12](solutions/part3_networks_dynamics/12_linear_viscoelasticity_prony_and_tts_solutions.ipynb) · [Ch. 13](solutions/part4_transitions_design/13_glass_transition_free_volume_and_ageing_solutions.ipynb) · [Ch. 14](solutions/part4_transitions_design/14_semicrystalline_polymers_and_kinetics_solutions.ipynb) · [Ch. 15](solutions/part4_transitions_design/15_polyelectrolytes_and_design_capstone_solutions.ipynb).

---

## The package (`polyphys`), CLI & Additional Teaching Materials

| Module / Folder | Capabilities |
|---|---|
| `polyphys.polymers` & `units` | Representative literature database of $C_\infty, b, M_0, \rho, T_g, T_m, M_e$, Mark–Houwink, and $\chi(T)$ plus ~90 unit conversions across 15 dimensions |
| `polyphys.molar_mass` & `polymerization` | $M_n, M_w, M_z, M_v, \mathcal{D}$, Flory/Poisson/Schulz–Zimm/log-normal/GPC distributions, Carothers, Flory–Stockmayer gelation, Mayo, Mayo–Lewis & Skeist |
| `polyphys.ideal_chain`, `real_chain` & `single_chain` | FJC/FRC/RIS/Kuhn/WLC dimensions, excluded volume, Flory $\alpha(z)$, thermal/tension blobs, Gaussian/Langevin/Marko–Siggia force–extension |
| `polyphys.solutions`, `characterization`, `blends` & `scattering` | Log-coordinate Flory–Huggins binodals, osmometry, Zimm SLS, DLS, viscometry, SEC, Helfand/Broseta interfaces, Leibler RPA, Debye/sphere/rod/OZ form factors |
| `polyphys.rubber`, `dynamics` & `viscoelasticity` | Affine/phantom/Mooney–Rivlin/3-chain networks, Flory–Rehner swelling, Rouse/Zimm/reptation, passive Lawson–Hanson NNLS Prony fits, Boltzmann memory, WLF |
| `polyphys.glass_transition`, `crystallization` & `polyelectrolytes` | WLF/VFT/Doolittle/fragility, Fox/Gordon–Taylor/Flory–Fox, Avrami, Gibbs–Thomson, Hoffman–Weeks, Lauritzen–Hoffman, Manning/OSF/Donnan |
| `polyphys.solvers`, `simulation`, `plotting` & `viz` | Pure-Python bisection/Newton/Householder-QR/NNLS/Simpson solvers; optional NumPy chain MC & Rouse BD; lazy-loaded `josey2024` & journal figure styles |
| [`course/`](course/) & [`examples/`](examples/) & [`showcase/`](showcase/) | **150 weekly lecture/lab scripts** for a 15-week semester (`python course/run_all.py`), **50 standalone worked examples** (`python examples/run_all.py`), and **PolyPhys Studio** Streamlit app |

### Command-line calculator

```console
$ polyphys chain -p PS -M 1e5 --chi 0.44
$ polyphys fh -N 100 --chi 0.7 --phi 0.1
$ polyphys rubber --Mx 5000 --stretch 1.5 2 3
$ polyphys melt -p PS -M 3e5
$ polyphys mmd --flory 0.99
$ polyphys convert 2.5 kcal/mol kT
```

## Repository layout

```text
src/polyphys/                 zero-dependency pure-Python library (+ lazy plotting, viz & simulation)
lessons/                      canonical percent-format sources for the 16 book chapters
solution_lessons/             canonical percent-format sources for the 16 worked-solution notebooks
notebooks/part1..part4/       16 executed chapter notebooks (.ipynb)
solutions/part1..part4/       16 executed worked-solution notebooks (.ipynb)
course/                       150 short weekly lecture scripts, 3 labs, and midterm/final reviews
examples/                     50 standalone worked calculation scripts
showcase/                     advanced simulations, GIF animation generators, and PolyPhys Studio app
docs/                         MyST book intro, notation, theory, pedagogy, stratified validation, images
tools/ & scripts/             deterministic notebook builder, fresh-kernel validator, gallery extractor
tests/                        930+ unit, doctest, regression, script-execution, and hygiene checks
myst.yml                      Jupyter Book 2 website configuration
```

## Companion books

Other *Learning by Computing* open books by the same author on [github.com/ktwyw](https://github.com/ktwyw) include [Computational Rheology: Fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals), [Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied), [Computational Rheology: Advanced](https://github.com/ktwyw/computational-rheology-advanced), [Computational Materials Science](https://github.com/ktwyw/computational-materials-science), [Molecular Simulations I: Foundations](https://github.com/ktwyw/molecular-simulations-1-foundations), [Printing Molten Plastic](https://github.com/ktwyw/melt-printing), [Coat-Hanger Sheet Dies](https://github.com/ktwyw/sheet-die-design), and [Dynamics of Polymeric Liquids](https://github.com/ktwyw/dpl).

## Scope and limitations

- `polyphys` targets the mean-field, scaling, and stochastic single-chain/tube foundations of polymer physics: incompressible lattice Flory–Huggins thermodynamics without concentration-dependent $\chi(\phi)$, pure Doi–Edwards reptation alongside empirical $M^{3.4}$ scaling (full contour-length fluctuations, convective constraint release, Rolie-Poly, and Pom-Pom closures are developed in [Computational Rheology: Applied](https://github.com/ktwyw/computational-rheology-applied) and [Advanced](https://github.com/ktwyw/computational-rheology-advanced)), and the Marko–Siggia WLC interpolation (~10% maximum force deviation near intermediate extensions; Bouchiat et al. 1999).
- All synthetic noise realizations in inverse-recovery chapters are explicitly labeled **Tier 2 synthetic teaching datasets**, while database values in `polyphys.polymers` are representative **Tier 3 literature estimates**; consult primary experimental data for engineering design certification.

## Author

**Yanwei Wang** · School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833) · [GitHub @ktwyw](https://github.com/ktwyw)

## Citing

If you use `polyphys` or this book in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) or:

```bibtex
@software{Wang2026polyphys,
  author  = {Wang, Yanwei},
  title   = {Computational Polymer Physics in {Python}},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/ktwyw/polyphys}
}
```

## License

- **Code** (`src/polyphys/`, `lessons/`, `solution_lessons/`, `examples/`, `course/`, `showcase/`, `tools/`, `scripts/`, `tests/`, and notebook code cells): MIT ([`LICENSE`](LICENSE))
- **Text, figures, and notebook outputs** (`docs/`, `notebooks/`, `solutions/`): CC BY 4.0 ([`DATA_LICENSE.md`](DATA_LICENSE.md)); tabulated literature parameters in `src/polyphys/polymers.py` and `docs/validate.py` remain under the conditions of their original sources (see [`DATA_LICENSE.md`](DATA_LICENSE.md) and [`docs/references.md`](docs/references.md))
