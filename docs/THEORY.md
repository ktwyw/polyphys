# Theory reference

The equations implemented in `polyphys`, module by module. Units follow the package convention:
lengths in nm, molar masses in g/mol, temperatures in K, energies in J, moduli and pressures in Pa,
concentrations in kg/m³ (= g/L); dilute-solution viscometry uses [η] in mL/g and c in g/mL.
$k_B$ is Boltzmann's constant, $R = N_A k_B$ the gas constant and $N_A$ Avogadro's number.
"R&C" is Rubinstein & Colby, *Polymer Physics* (2003); section numbers refer to that book.

## Polymer database — `polymers`

Each `Polymer` stores the repeat-unit mass $M_{mon}$, backbone bonds per repeat unit, bond length $l$,
Flory's characteristic ratio $C_\infty$, the Kuhn length $b$ and Kuhn-monomer mass $M_0$ (R&C Table 2.1),
the density $\rho$, $T_g$, $T_m$ and the entanglement molar mass $M_e$ (Fetters et al. 1994). Derived quantities:

| Quantity | Equation |
|---|---|
| Kuhn monomers | $N = M / M_0$ |
| Contour length | $R_{max} = N b$ |
| Ideal mean-square end-to-end distance | $\langle R^2\rangle = C_\infty n l^2 = N b^2$ |
| Ideal radius of gyration | $R_g = R_0/\sqrt 6$ |
| Monomer and Kuhn volumes | $v_{mon} = M_{mon}/(\rho N_A)$, $v_0 = M_0/(\rho N_A)$ |
| Kuhn length from $C_\infty$ (carbon backbone) | $b = C_\infty l / \cos(\theta/2)$, $\theta = 68^\circ$ |
| Kuhn mass from $C_\infty$ | $M_0 = \dfrac{M_{mon}}{n_b}\dfrac{b^2}{C_\infty l^2}$ |
| Entanglement strand, tube diameter | $N_e = M_e/M_0$, $a = b\sqrt{N_e}$ |
| Packing length | $p = v_0 / b^2$ |

Mark–Houwink–Sakurada parameters give $[\eta] = K M^a$; Flory interaction parameters are stored as
$\chi(T) = A + B/T$, so that the theta temperature is $\Theta = B/(1/2 - A)$.

## Molar-mass distributions — `molar_mass`

For number fractions $n_i$, or weight fractions $w_i = n_i M_i/\sum n_j M_j$, of chains of mass $M_i$:

$$M_n = \sum_i n_i M_i = \Big(\sum_i \frac{w_i}{M_i}\Big)^{-1},\qquad
M_w = \frac{\sum n_i M_i^2}{\sum n_i M_i} = \sum_i w_i M_i,\qquad
M_z = \frac{\sum n_i M_i^3}{\sum n_i M_i^2}$$

$$M_v = \Big(\sum_i w_i M_i^{a}\Big)^{1/a},\qquad \mathcal{D} = M_w/M_n \ge 1 .$$

| Model distribution | Number fraction | Averages |
|---|---|---|
| Flory (most probable), extent $p$ | $n_x = (1-p)p^{x-1}$ | $X_n = \frac{1}{1-p}$, $X_w = \frac{1+p}{1-p}$, $\mathcal{D} = 1+p$ |
| Poisson (living), $\nu$ monomers per initiator | $n_x = \dfrac{\nu^{x-1}e^{-\nu}}{(x-1)!}$ | $X_n = \nu + 1$, $\mathcal{D} = 1 + \dfrac{\nu}{(\nu+1)^2}$ |
| Schulz–Zimm, parameter $k$ | $w(M) = \dfrac{(k/M_n)^{k+1}}{\Gamma(k+1)}M^k e^{-kM/M_n}$ | $\mathcal{D} = 1 + 1/k$, $M_z = M_n (k+2)/k$ |
| Log-normal (weight) | $\ln M \sim \mathcal N(\mu, \sigma^2)$, $\sigma^2 = \ln\mathcal{D}$ | $M_w = e^{\mu + \sigma^2/2}$ |

Continuous distributions are sampled on a logarithmic grid; a GPC trace (signal ∝ weight) is treated as a set of $w_i$.

## Polymerisation — `polymerization`

**Step growth** (Carothers 1936; Flory 1953). With extent of reaction $p$ and stoichiometric ratio $r \le 1$:

$$X_n = \frac{1 + r}{1 + r - 2rp} \xrightarrow{r=1} \frac{1}{1-p},\qquad X_n^{max} = \frac{1+r}{1-r}.$$

A monofunctional reagent $B'$ gives $r = N_A/(N_B + 2N_{B'})$. Kinetics: externally catalysed
$1/(1-p) = 1 + k[M]_0 t$; self-catalysed $1/(1-p)^2 = 1 + 2k[M]_0^2 t$.
Weight fraction of $x$-mers: $w_x = x(1-p)^2p^{x-1}$.

**Gelation** (Flory 1941; Stockmayer 1943), for branch units of functionality $f$ carrying a fraction $\rho$ of the A groups:

$$p_c = \frac{1}{\sqrt{r [1 + \rho(f-2)]}},\qquad p_c = \frac{1}{f-1}\ \text{for } A_f \text{ self-condensation}.$$

**Free-radical polymerisation** (steady state):

$$R_p = k_p[M]\left(\frac{f k_d [I]}{k_t}\right)^{1/2},\qquad
\nu = \frac{k_p[M]}{2(f k_d k_t [I])^{1/2}},\qquad X_n = \nu\ \text{(disproportionation)},\ 2\nu\ \text{(combination)}.$$

Mayo equation for chain transfer: $\dfrac{1}{X_n} = \dfrac{1}{X_{n,0}} + C_M + C_S\dfrac{[S]}{[M]} + C_I\dfrac{[I]}{[M]}$.
Initiator half-life $t_{1/2} = \ln 2/k_d$; Arrhenius $k = k_0 e^{-E_a/RT}$.

**Living polymerisation**: $X_n = p[M]_0/[I]_0$ with the Poisson dispersity $\mathcal{D} = 1 + (X_n-1)/X_n^2$ for $X_n \ge 1$.

**Copolymerisation** (Mayo & Lewis 1944):

$$F_1 = \frac{r_1 f_1^2 + f_1 f_2}{r_1 f_1^2 + 2 f_1 f_2 + r_2 f_2^2},\qquad
f_1^{az} = \frac{1 - r_2}{2 - r_1 - r_2},$$

mean sequence lengths $\bar n_1 = 1 + r_1 f_1/f_2$, composition drift from the Skeist equation
$df_1/d\ln M = f_1 - F_1$, and the Alfrey–Price Q–e scheme $r_1 = (Q_1/Q_2) e^{-e_1(e_1-e_2)}$.

## Ideal chains — `ideal_chain`

| Model | Mean-square end-to-end distance |
|---|---|
| Freely jointed | $\langle R^2\rangle = n l^2$ |
| Freely rotating, bond-angle supplement $\theta$ | $C_\infty = \dfrac{1+\cos\theta}{1-\cos\theta}$; finite $n$: $C_n = C_\infty - \dfrac{2\cos\theta}{n}\dfrac{1-\cos^n\theta}{(1-\cos\theta)^2}$ |
| Hindered rotation | $C_\infty = \dfrac{1+\cos\theta}{1-\cos\theta}\cdot\dfrac{1+\langle\cos\phi\rangle}{1-\langle\cos\phi\rangle}$ |
| Rotational isomeric states | $\langle\cos\phi\rangle = x_t + (1-x_t)\cos 120^\circ$, $x_t = [1 + 2e^{-\Delta E/kT}]^{-1}$ |
| Equivalent Kuhn chain | $\langle R^2\rangle = C_\infty n l^2 = N b^2$, $R_{max} = N b$ |
| Worm-like chain (Kratky & Porod 1949) | $\langle R^2\rangle = 2 l_p L - 2 l_p^2\left(1 - e^{-L/l_p}\right)$, $b = 2l_p$ |
| Worm-like $R_g$ (Benoit & Doty 1953) | $\langle R_g^2\rangle = l_p^2\left[\dfrac{x}{3} - 1 + \dfrac{2}{x} - \dfrac{2}{x^2}(1 - e^{-x})\right]$, $x = L/l_p$ |

Radii of gyration of ideal chains: linear $R_g^2 = Nb^2/6$, ring $Nb^2/12$ (Kramers 1946), $f$-arm star
$R_g^2 = \frac{N_{arm}b^2}{6}\left(3 - \frac2f\right)$ (Zimm & Stockmayer 1949). Persistence length
$l_p = \kappa/k_BT$ from the bending rigidity; B-DNA has 0.34 nm per base pair and $l_p \approx 50$ nm.

The end-to-end vector of a long ideal chain is Gaussian (R&C §2.5):

$$P_{3D}(N, \vec R) = \left(\frac{3}{2\pi N b^2}\right)^{3/2}\exp\left(-\frac{3R^2}{2Nb^2}\right),$$

with most probable distance $b\sqrt{2N/3}$, mean $b\sqrt{8N/3\pi}$ and cumulative probability
$\mathrm{erf}(x) - 2x e^{-x^2}/\sqrt\pi$, $x = R\sqrt{3/2Nb^2}$. The entropy $S = -\frac{3k_BR^2}{2Nb^2} + \text{const}$
makes the chain an entropic spring:

$$F(R) = \frac{3 k_B T R^2}{2 N b^2},\qquad f = \frac{3k_BT}{Nb^2}R .$$

## Real chains — `real_chain`

Excluded volume in the lattice model $v = (1 - 2\chi)b^3$, or near the theta point $v \approx b^3(T-\Theta)/T$.
Flory theory (Flory 1949; R&C §3.3) minimises

$$\frac{F}{k_BT} \approx \frac{3R^2}{2Nb^2} + \frac{v N^2}{R^3}
\quad\Rightarrow\quad R_F \approx b\left(\frac{v}{b^3}\right)^{1/5}N^{3/5}.$$

| Regime | Size |
|---|---|
| Theta solvent or melt | $R_0 = bN^{1/2}$ |
| Good solvent | $R \approx b (v/b^3)^{1/5} N^{\nu}$, $\nu = 3/5$ (Flory), $0.588$ (renormalisation group) |
| Poor solvent (globule) | $R_{gl} \approx b (b^3/\lvert v\rvert)^{1/3} N^{1/3}$ |
| Thermal blob | $\xi_T = b^4/\lvert v\rvert$, $g_T = b^6/v^2$; chains with $N < g_T$ are ideal |

Two-parameter theory: $z = (3/2\pi)^{3/2} v N^{1/2}/b^3$ and the (modified) Flory equation for the expansion factor
$\alpha = R/R_0$,

$$\alpha^5 - \alpha^3 = \tfrac{134}{105} z .$$

Stretched real chains (Pincus 1976): tension blob $\xi = k_BT/f$ with $g = (\xi/b)^{1/\nu}$ monomers;
extension $R \approx N b (f b/k_BT)^{1/\nu - 1}$, i.e. $R \sim f^{2/3}$ in a good solvent.

## Single-chain elasticity — `single_chain`

| Model | Force–extension |
|---|---|
| Gaussian spring | $f = \dfrac{3k_BT}{Nb^2}x$ |
| Freely jointed chain (Langevin) | $\dfrac{x}{Nb} = \mathcal L\left(\dfrac{fb}{k_BT}\right)$, $\mathcal L(y) = \coth y - \dfrac1y$ |
| Worm-like chain (Marko & Siggia 1995) | $\dfrac{f l_p}{k_BT} = \dfrac{1}{4(1 - x/L)^2} - \dfrac14 + \dfrac{x}{L}$ |

The inverse Langevin function is found by bisection (Cohen's Padé approximant $y \approx x(3 - x^2)/(1 - x^2)$ is also provided).
Limits: $\mathcal L(y) \to y/3$ for small $y$ and $1 - 1/y$ for large $y$; the WLC is linear,
$x = 2 l_p L f/(3k_BT)$, at low force and approaches $x/L = 1 - [k_BT/(4fl_p)]^{1/2}$ at high force.
The FJC stretching free energy is $\Delta F = \int_0^x f dx' = N k_B T [u\beta - \ln(\sinh\beta/\beta)]$ with $u = x/(Nb)$ and $\beta = \mathcal L^{-1}(u)$, and $k_BT/\ell$ sets the force scale on length $\ell$
(with $k_BT / (1\text{ nm}) = 4.1$ pN at room temperature).

## Polymer solutions — `solutions`

Flory–Huggins free energy of mixing per lattice site (Flory 1942; Huggins 1942), volume fraction $\phi$ of A:

$$\frac{\Delta \bar F_{mix}}{k_BT} = \frac{\phi}{N_A}\ln\phi + \frac{1-\phi}{N_B}\ln(1-\phi) + \chi\phi(1-\phi)$$

(with $N_B = 1$ for a solvent). Exchange chemical potentials of solvent and polymer:

$$\frac{\Delta\mu_s}{k_BT} = \ln(1-\phi) + \left(1 - \frac1N\right)\phi + \chi\phi^2,\qquad
\frac{\Delta\mu_p}{k_BT} = \ln\phi + (1-N)(1-\phi) + \chi N(1-\phi)^2 .$$

| Quantity | Equation |
|---|---|
| Spinodal | $\chi_s = \dfrac12\left[\dfrac{1}{N_A\phi} + \dfrac{1}{N_B(1-\phi)}\right]$ |
| Critical point | $\phi_c = \dfrac{\sqrt{N_B}}{\sqrt{N_A} + \sqrt{N_B}}$, $\chi_c = \dfrac12\left(\dfrac{1}{\sqrt{N_A}} + \dfrac{1}{\sqrt{N_B}}\right)^2$ |
| Binodal | common tangent: $f'(\phi') = f'(\phi'')$, $f(\phi') - \phi' f'(\phi') = f(\phi'') - \phi'' f'(\phi'')$ |
| Symmetric blend binodal | $\chi N = \dfrac{\ln[\phi/(1-\phi)]}{2\phi - 1}$ |
| Lever rule | fraction of the concentrated phase $= (\phi - \phi')/(\phi'' - \phi')$ |
| Osmotic pressure | $\Pi = -\Delta\mu_s/v_s = \dfrac{k_BT}{v_s}\left[-\ln(1-\phi) - \left(1-\dfrac1N\right)\phi - \chi\phi^2\right]$ |

The binodal is solved in log coordinates $\ln\phi'$ and $\ln(1 - \phi'')$ so that both the very dilute branch of long chains and strongly segregated blends with $\chi N \gg 35$ are resolved without floating-point underflow.

**Dilute solutions.** Virial expansion $\Pi = RTc\left(\dfrac1M + A_2c + A_3c^2\right)$ with, in Flory–Huggins theory,
$A_2 = (1/2 - \chi)\bar v^2/V_1$, or from the Kuhn-monomer excluded volume $A_2 = N_A v/(2M_0^2)$.

**Overlap and semidilute solutions** (de Gennes 1979; R&C ch. 5):

$$c^{\ast} = \frac{3M}{4\pi N_A R_g^3},\qquad \phi^{\ast} = \frac{Nb^3}{R^3} \sim N^{1-3\nu},$$

$$\xi = R\left(\frac{\phi}{\phi^{\ast}}\right)^{-\frac{\nu}{3\nu-1}},\qquad
g = N\left(\frac{\phi}{\phi^{\ast}}\right)^{-\frac{1}{3\nu-1}},\qquad
R(\phi) = R\left(\frac{\phi}{\phi^{\ast}}\right)^{-\frac{2\nu-1}{2(3\nu-1)}},\qquad
\Pi \approx \frac{k_BT}{b^3}\phi^{\frac{3\nu}{3\nu-1}} .$$

The osmotic-pressure exponent is 2.31 in a good solvent (des Cloizeaux 1975) and 3 in a theta solvent.

## Characterisation — `characterization`

**Dilute-solution viscometry.** $\eta_r = \eta/\eta_s$, $\eta_{sp} = \eta_r - 1$ and

$$\frac{\eta_{sp}}{c} = [\eta] + k_H[\eta]^2c\ \text{(Huggins)},\qquad
\frac{\ln\eta_r}{c} = [\eta] - k_K[\eta]^2c\ \text{(Kraemer)},\qquad k_H + k_K \approx \tfrac12 .$$

| Relation | Equation |
|---|---|
| Mark–Houwink–Sakurada | $[\eta] = KM^a$, $a = 3\nu - 1$ (0.5 theta, 0.76 good solvent) |
| Flory–Fox (Flory & Fox 1951) | $[\eta] = \Phi\dfrac{\langle R^2\rangle^{3/2}}{M}$, $\Phi = 2.5\times10^{23}$ mol⁻¹ |
| Einstein | $\eta_r = 1 + 2.5\phi$; hydrodynamic volume $V_h = [\eta]M/(2.5N_A)$ |
| Universal calibration (Grubisic, Rempp & Benoit 1967) | $[\eta]_1M_1 = [\eta]_2M_2$ |
| SEC calibration | $\log_{10}M = a - bV_e$ |

**Static light scattering** (Zimm 1948):

$$\frac{Kc}{R_\theta} = \frac{1}{M_w}\left(1 + \frac{q^2R_g^2}{3}\right) + 2A_2c,\qquad
q = \frac{4\pi n}{\lambda}\sin\frac\theta2,\qquad K = \frac{4\pi^2 n^2 (dn/dc)^2}{N_A\lambda^4}.$$

The Zimm analysis extrapolates every concentration to $q = 0$ and every angle to $c = 0$, and averages the two intercepts.

**Dynamic light scattering**: Stokes–Einstein $R_h = k_BT/(6\pi\eta_s D)$, with typical $R_g/R_h$ = 1.5 (ideal coil), 1.78 (swollen coil), 0.775 (sphere).
**Osmometry**: $\Pi/c = RT(1/M_n + A_2c)$. **End groups**: $M_n = m n_{ends}/n_{end\ groups}$.
The Debye function is listed under `scattering`.

## Rubber elasticity — `rubber`

Network of $\nu$ elastically active strands per unit volume, crosslink functionality $f$ (R&C ch. 7; Treloar 1975):

| Quantity | Equation |
|---|---|
| Affine network | $G = \nu k_BT = \dfrac{\rho RT}{M_x}$ |
| Phantom network (James & Guth 1943) | $G = \left(1 - \dfrac2f\right)\nu k_BT$ |
| Uniaxial (neo-Hookean) | $\sigma_{eng} = G\left(\lambda - \dfrac{1}{\lambda^2}\right)$, $\sigma_{true} = G\left(\lambda^2 - \dfrac1\lambda\right)$ |
| Equibiaxial, simple shear | $\sigma = G(\lambda - \lambda^{-5})$, $\sigma = G\gamma$ |
| Strain energy | $W = \dfrac G2\left(\lambda_1^2 + \lambda_2^2 + \lambda_3^2 - 3\right)$; small strain $E = 3G$ |
| Mooney–Rivlin (Mooney 1940; Rivlin 1948) | $\sigma_{eng} = 2\left(C_1 + \dfrac{C_2}{\lambda}\right)\left(\lambda - \dfrac{1}{\lambda^2}\right)$; Mooney plot $\sigma^{\ast} = 2C_1 + 2C_2/\lambda$ |
| Finite extensibility (three-chain model) | $\sigma_{eng} = \dfrac G3\sqrt N\left[\mathcal L^{-1}\left(\dfrac{\lambda}{\sqrt N}\right) - \lambda^{-3/2}\mathcal L^{-1}\left(\dfrac{1}{\sqrt{N\lambda}}\right)\right]$, $\lambda_{max} = \sqrt N$ |
| Thermoelasticity | ideal rubber: $f = T(\partial f/\partial T)_L$; adiabatic heating $\Delta T = W/(\rho c_p)$ |

**Swelling equilibrium** (Flory & Rehner 1943, tetrafunctional $f = 4$ affine network), polymer volume fraction $\phi$ at equilibrium, solvent molar volume $V_1$,
strand density $\nu$ in mol/m³:

$$\ln(1-\phi) + \phi + \chi\phi^2 + V_1\nu\left(\phi^{1/3} - \frac\phi2\right) = 0 ,$$

which is solved for $\phi$, giving swelling ratio $Q = 1/\phi$, or inverted for $\nu$. Scaling estimate in a good solvent
$Q \sim (v/b^3)^{3/5}N^{4/5}$; a swollen gel has $G = G_{dry}\phi^{1/3}$.

## Polymer dynamics — `dynamics`

**Rouse model** (Rouse 1953; R&C ch. 8): $N$ Kuhn monomers of friction $\zeta$, no hydrodynamic interaction.

$$D_R = \frac{k_BT}{N\zeta},\qquad \tau_R = \frac{\zeta b^2 N^2}{3\pi^2 k_BT} = \tau_0N^2,\qquad \tau_p = \frac{\tau_R}{p^2},$$

$$G(t) = \nu_c k_BT\sum_{p=1}^{N}\exp\left(-\frac{2p^2t}{\tau_R}\right),\qquad
\eta = \int_0^\infty G dt = \frac{\pi^2}{12}\nu_c k_BT\tau_R,$$

with $G'$ and $G''$ the corresponding sums of Maxwell modes of time $\tau_p/2$. Continuous three-regime scaling monomer MSD:
$b^2(t/\tau_0)$ for $t<\tau_0$, $b^2(t/\tau_0)^{1/2}$ for $\tau_0 \le t < \tau_R$, and $Nb^2 + 6D_R(t-\tau_R)$ for $t \ge \tau_R$; exact chain-averaged mode sum `monomer_msd_exact`: $6D_Rt + \frac{2Nb^2}{\pi^2}\sum_{p=1}^{N-1}\frac{1 - e^{-tp^2/\tau_R}}{p^2}$, with short-time limit $6(k_BT/\zeta)t$.
The melt friction is recovered from the viscosity of an unentangled melt, $\zeta = 36\eta M/(\rho N_A N^2b^2)$.

**Zimm model** (Zimm 1956; Kirkwood): $D_Z = 0.196 k_BT/(\eta_s R)$ (theta solvent),
$\tau_Z = \eta_sR^3/(\sqrt{3\pi}k_BT)$, $\tau_p = \tau_Z p^{-3\nu}$, $[\eta] \approx 0.425 N_AR^3/M$.

**Reptation** (de Gennes 1971; Doi & Edwards 1986): entanglement strand $N_e$, tube diameter $a = b\sqrt{N_e}$,
primitive path $\langle L\rangle = Nb/\sqrt{N_e}$, $Z = N/N_e$ entanglements.

$$\tau_e = \tau_0N_e^2,\qquad \tau_{rep} = 3\tau_0\frac{N^3}{N_e} = 3Z \tau_R,\qquad D_{rep} = \frac{k_BTN_e}{3\zeta N^2},$$

$$G_N^0 = \frac{4}{5}\frac{\rho RT}{M_e},\qquad
G(t) = G_N^0\frac{8}{\pi^2}\sum_{p\ \text{odd}}\frac{1}{p^2}\exp\left(-\frac{p^2t}{\tau_{rep}}\right),\qquad
\eta_0 = \frac{\pi^2}{12}G_N^0\tau_{rep}\propto N^3 .$$

The plateau modulus uses the 4/5 convention of Fetters et al. (1994) and R&C, consistent with the database $M_e$ values (Ferry's convention, `factor=1`, omits it). The empirical melt viscosity is
$\eta \propto M$ below $M_c \approx 2M_e$ and $\eta \propto M^{3.4}$ above it (Berry & Fox 1968). Constraint release is
estimated as $\tau_{CR} \approx Z\tau_{rep}$ (Graessley 1982).

## Linear viscoelasticity — `viscoelasticity`

| Model | Relaxation / compliance | Dynamic moduli |
|---|---|---|
| Maxwell, modulus $G$ and time $\tau = \eta/G$ | $G(t) = Ge^{-t/\tau}$, $J(t) = \dfrac1G + \dfrac t\eta$ | $G' = G\dfrac{\omega^2\tau^2}{1+\omega^2\tau^2}$, $G'' = G\dfrac{\omega\tau}{1+\omega^2\tau^2}$ |
| Kelvin–Voigt, modulus $G$ and viscosity $\eta$ | $J(t) = \dfrac1G\left(1 - e^{-t/\tau}\right)$ | $G' = G$, $G'' = \eta\omega$ |
| Zener / standard linear solid | $G(t) = G_e + G_1e^{-t/\tau}$; retardation $\tau(G_e+G_1)/G_e$ | Maxwell element plus $G_e$ |
| Generalised Maxwell (Prony series) | $G(t) = G_e + \sum_i G_ie^{-t/\tau_i}$ | sums of Maxwell modes |

$$\eta_0 = \sum_i G_i\tau_i,\qquad J_e^0 = \frac{\sum_i G_i\tau_i^2}{\eta_0^2},\qquad
\tau_w = \eta_0J_e^0,\qquad \tan\delta = \frac{G''}{G'},\qquad \lvert\eta^{\ast}\rvert = \frac{\sqrt{G'^2 + G''^2}}{\lvert\omega\rvert}.$$

(For viscoelastic solids with $G_e > 0$, $\eta_0 = \infty$ and $J_e^0 = 1/G_e$.) Thermodynamically passive Prony coefficients $G_i \ge 0$ on a fixed grid of $\tau_i$ are found by active-set Non-Negative Least Squares (`solvers.nnls`, Lawson and Hanson 1974) via Householder QR;
the continuous spectrum is approximated as $H(\tau_i) \approx G_i/\Delta\ln\tau$. Boltzmann superposition (Ferry 1980) is integrated mode-by-mode over each mode's active memory window $[\max(0, t - 36\tau_i), t]$:

$$\sigma(t) = \int_0^t G(t - t') \dot\gamma(t') dt' .$$

Time–temperature superposition: $a_T$ from WLF (below) or Arrhenius $a_T = \exp\left[\frac{E_a}{R}\left(\frac1T - \frac{1}{T_{ref}}\right)\right]$,
vertical shift $b_T = \rho_{ref}T_{ref}/(\rho T)$; isotherms map to $(\omega a_T, b_TG)$. Cox–Merz rule
$\eta(\dot\gamma) \approx \lvert\eta^{\ast}(\omega = \dot\gamma)\rvert$; Deborah $De = \tau/t_{process}$, Weissenberg $Wi = \tau\dot\gamma$.

## Glass transition — `glass_transition`

| Relation | Equation |
|---|---|
| WLF (Williams, Landel & Ferry 1955) | $\log_{10}a_T = -\dfrac{C_1(T - T_{ref})}{C_2 + T - T_{ref}}$, universal $C_1 = 17.44$, $C_2 = 51.6$ K at $T_{ref} = T_g$ |
| Change of reference | $C_2' = C_2 + T_{new} - T_{ref}$, $C_1' = C_1C_2/C_2'$ |
| VFT | $\eta = \eta_\infty\exp\left(\dfrac{B}{T - T_0}\right)$; equivalent to WLF with $T_0 = T_g - C_2$, $B = 2.303 C_1C_2$ |
| Free volume (Doolittle 1951) | $\eta = Ae^{B/f}$, $f = f_g + \alpha_f(T - T_g)$, $f_g = \dfrac{1}{2.303C_1} \approx 0.025$, $\alpha_f = f_g/C_2 \approx 4.8\times10^{-4}$ K⁻¹ |
| Fragility (Angell) | $m = \left.\dfrac{d\log_{10}\eta}{d(T_g/T)}\right\rvert_{T_g} = \dfrac{C_1T_g}{C_2} = \dfrac{BT_g}{2.303(T_g - T_0)^2}$ |
| Fox (1956) | $\dfrac{1}{T_g} = \sum_i\dfrac{w_i}{T_{g,i}}$ |
| Gordon–Taylor (1952) | $T_g = \dfrac{w_1T_{g1} + kw_2T_{g2}}{w_1 + kw_2}$ |
| Flory–Fox (1950) | $T_g = T_{g,\infty} - K/M_n$ |
| Cooling rate | $\dfrac{1}{T_g} = \dfrac{1}{T_{g,ref}} - \dfrac{R}{E_a}\ln\dfrac{q}{q_{ref}}$ |

Dilatometric $T_g$ is the intersection of straight lines fitted to $V(T)$ below and above the transition.

## Crystallisation — `crystallization`

| Relation | Equation |
|---|---|
| Crystallinity from density | $X_c = \dfrac{\rho_c}{\rho}\dfrac{\rho - \rho_a}{\rho_c - \rho_a}$ (mass), $\dfrac{\rho - \rho_a}{\rho_c - \rho_a}$ (volume) |
| Crystallinity from DSC | $X_c = \dfrac{\Delta H_m - \Delta H_{cc}}{\Delta H_m^0(1 - w_{filler})}$ (with $\Delta H_m^0 = 293$ J/g for PE) |
| Avrami (1939–41) | $X(t) = 1 - \exp(-kt^n)$, $t_{1/2} = (\ln2/k)^{1/n}$, fit $\ln[-\ln(1-X)] = \ln k + n\ln t$ |
| Spherulites, athermal nucleation | $k = \frac{4\pi}{3}N_0G^3$, with exponent $n = 3$ |
| Gibbs–Thomson | $T_m = T_m^0\left(1 - \dfrac{2\sigma_e}{\Delta h_f l}\right)$ |
| Kinetic lamellar thickness | $l^{\ast} = \dfrac{2\sigma_eT_m^0}{\Delta h_f \Delta T} + \delta l$ |
| Hoffman–Weeks (1962) | $T_m = T_m^0\left(1 - \dfrac1\gamma\right) + \dfrac{T_c}{\gamma}$ |
| Lauritzen–Hoffman growth | $G = G_0\exp\left[-\dfrac{U^{\ast}}{R(T - T_\infty)}\right]\exp\left[-\dfrac{K_g}{T \Delta T f}\right]$, $f = \dfrac{2T}{T + T_m^0}$, $T_\infty = T_g - 30$ K |
| Nucleation constant | $K_g = \dfrac{j b_0\sigma\sigma_eT_m^0}{\Delta h_f k_B}$, $j = 4$ (regimes I, III), 2 (regime II) |
| Flory diluent depression | $\dfrac{1}{T_m} - \dfrac{1}{T_m^0} = \dfrac{RV_u}{\Delta H_uV_1}\left(\phi_1 - \chi\phi_1^2\right)$ |
| Flory copolymer depression | $\dfrac{1}{T_m} - \dfrac{1}{T_m^0} = -\dfrac{R}{\Delta H_u}\ln X_A$ |
| Chain-end depression | $\dfrac{1}{T_m} - \dfrac{1}{T_m^0} = \dfrac{2R}{\Delta H_u}\dfrac{M_0}{M_n}$ |
| Long period | $L = l_c/X_c$ |

## Blends and block copolymers — `blends`

Blends use the Flory–Huggins expressions above with $N_A, N_B \gg 1$; $\chi_c \approx 2/N$ for a symmetric blend, so
most polymer pairs are immiscible. With $\chi(T) = A + B/T$ the critical temperature is $T_c = B/(\chi_c - A)$
for $B > 0$ (UCST) and $B < 0$ (LCST). A composition inside the binodal is metastable if $f''(\phi) > 0$ and unstable
(spinodal decomposition) if $f''(\phi) < 0$, with $f'' = \frac{1}{N_A\phi} + \frac{1}{N_B(1-\phi)} - 2\chi$.

Random-phase approximation for a blend (de Gennes 1979):

$$\frac{1}{S(q)} = \frac{1}{\phi N_AP_A(q)} + \frac{1}{(1-\phi)N_BP_B(q)} - 2\chi .$$

**Interfaces** (Helfand & Tagami 1972): $w = \dfrac{2b}{\sqrt{6\chi}}$, $\gamma = \dfrac{bk_BT}{v}\sqrt{\dfrac\chi6}$; finite chains broaden
the interface, $w_N = w\left[1 - \dfrac{2\ln2}{\chi N}\right]^{-1/2}$ for $\chi N > 2\ln 2$ (Broseta et al. 1990).

**Diblock copolymers** (Leibler 1980). With $x = q^2R_g^2$ and $g_1(f, x) = 2[fx + e^{-fx} - 1]/x^2$:

$$\frac{N}{S(q)} = F(x, f) - 2\chi N,\qquad
F(x,f) = \frac{g_1(1,x)}{g_1(f,x) g_1(1-f,x) - \frac14\left[g_1(1,x) - g_1(f,x) - g_1(1-f,x)\right]^2}.$$

The RPA spinodal is $(\chi N)_s = \tfrac12\min_xF(x,f)$: $10.495$ at $f = 1/2$, where the scattering peak sits at $q^{\ast}R_g = 1.946$.
At symmetric composition $f = 1/2$, the mean-field order–disorder transition coincides with the spinodal, $(\chi N)_{\mathrm{ODT}} = (\chi N)_s = 10.495$; for asymmetric $f \ne 1/2$, a cubic vertex drives a weak first-order transition to BCC spheres slightly below $(\chi N)_s(f)$.
Strong-segregation lamellar period $d \approx 1.1 bN^{2/3}\chi^{1/6}$ (Semenov 1985); near the ODT $d = 2\pi/q^{\ast}$.
Morphology by minority fraction: spheres < 0.17, cylinders 0.17–0.28, gyroid 0.28–0.34, lamellae 0.34–0.50.

## Scattering — `scattering`

| Quantity | Equation |
|---|---|
| Scattering vector, Bragg spacing | $q = \dfrac{4\pi n}{\lambda}\sin\dfrac\theta2$, $d = 2\pi/q$ |
| Guinier | $P(q) \approx \exp(-q^2R_g^2/3)$ for $qR_g \lesssim 1$; Zimm form $1/P \approx 1 + q^2R_g^2/3$ |
| Debye (Gaussian coil, Debye 1947) | $P(x) = \dfrac{2(e^{-x} - 1 + x)}{x^2}$, $x = q^2R_g^2$; Kratky plateau $(qR_g)^2P \to 2$ |
| Fractal regime | $P(q) \approx (qR_g)^{-1/\nu}$ for $1/R_g < q < 1/b$ |
| Homogeneous sphere | $P(q) = \left[\dfrac{3(\sin x - x\cos x)}{x^3}\right]^2$, $x = qR$, $R_g = \sqrt{3/5}R$ |
| Thin rod | $P(q) = \dfrac{2 \mathrm{Si}(x)}{x} - \left[\dfrac{2\sin(x/2)}{x}\right]^2$, $x = qL$, $R_g = L/\sqrt{12}$ |
| Ornstein–Zernike | $S(q) = S(0)/(1 + q^2\xi^2)$ |
| Porod | $I(q) \propto 2\pi(S/V) q^{-4}$ |
| Lamellar Bragg peaks | $q_k = 2\pi k/d$ |
| Neutron contrast | $\propto (b_D - b_H)^2$ |

## Polyelectrolytes — `polyelectrolytes`

| Quantity | Equation |
|---|---|
| Bjerrum length | $l_B = \dfrac{e^2}{4\pi\varepsilon_0\varepsilon_rk_BT}$ (0.71 nm in water at 25 °C) |
| Ionic strength | $I = \tfrac12\sum_ic_iz_i^2$ |
| Debye length | $\kappa^{-1} = (8\pi l_BN_AI)^{-1/2} \approx 0.304/\sqrt{I[\text{M}]}$ nm |
| Manning parameter (Manning 1969) | $\xi = l_B/A$; if $z\xi > 1$ a fraction $1 - 1/(z\xi)$ of counterions condenses (DNA: $\xi = 4.2$, 76 %) |
| Odijk–Skolnick–Fixman | $l_{OSF} = \dfrac{l_B}{4\kappa^2A^2}$ with $A \ge l_B$ after condensation; $l_p = l_0 + l_{OSF}$ |
| Electrostatic blob (salt-free) | $g_e = \min[(uf^2)^{-2/3}, N]$, $\xi_e = bg_e^{1/2}$, $u = l_B/b$; chain $R = \min[(N/g_e)\xi_e, Nb]$ (Dobrynin & Rubinstein 2005) |
| Donnan equilibrium | salt partition $\dfrac{\sqrt{c_p^2 + 4c_s^2} - c_p}{2c_s}$, $\Pi = RT\left(\sqrt{c_p^2 + 4c_s^2} - 2c_s\right)$ |

## Simulations — `simulation` (numpy)

* **Freely jointed chain**: $N$ bonds of length $b$ in uniformly random directions.
* **Worm-like chain**: successive bond directions with $P(\cos\theta) \propto \exp(\kappa\cos\theta)$, $\kappa = l_p/l$,
  sampled exactly by inverse transform, $\cos\theta = 1 + \ln[u + (1-u)e^{-2\kappa}]/\kappa$.
* **Self-avoiding walk**: Rosenbluth–Rosenbluth (1955) growth on the cubic lattice with weight $W = (m_1/z)\prod_{i=2}^{N} m_i/(z-1)$
  where $z = 6$ and $m_i$ is the number of free neighbours at step $i$, so that averages are $\langle A\rangle = \sum WA/\sum W$.
* **Ensemble statistics**: $\langle R^2\rangle$, $\langle R_g^2\rangle$ with standard errors; exponent $\nu$ from a fit of $\ln R$ vs $\ln N$.
* **Rouse Brownian dynamics** (Euler–Maruyama), springs $k = 3k_BT/b^2$:

$$\vec r_i(t + \Delta t) = \vec r_i + \frac{\Delta t}{\zeta}k\left(\vec r_{i+1} + \vec r_{i-1} - 2\vec r_i\right) + \sqrt{\frac{2k_BT\Delta t}{\zeta}} \vec\eta_i ,$$

  with $\tau_R = \zeta N^2b^2/(3\pi^2k_BT)$, centre-of-mass MSD and the end-to-end autocorrelation $\langle\vec R(t)\cdot\vec R(0)\rangle/\langle R^2\rangle$.

## Units and numerical tools — `units`, `solvers`

`units.convert` multiplies by tabulated factors to the SI unit of each quantity (length, molar mass, energy including
kJ/mol, kcal/mol and $k_BT$ at 298.15 K, force, pressure, viscosity, intrinsic viscosity, concentration, time,
frequency, diffusivity, volume, second virial coefficient, surface tension) and handles K/°C/°F offsets.
`solvers` provides bisection (with automatic bracketing of a positive root), Newton's method, Gaussian elimination
with partial pivoting, least-squares polynomial and straight-line fits, Simpson integration and golden-section minimisation.

## References

- Avrami, M. (1939–1941). Kinetics of phase change I–III. *J. Chem. Phys.* 7, 1103; 8, 212; 9, 177.
- Benoit, H. & Doty, P. (1953). Light scattering from non-Gaussian chains. *J. Phys. Chem.* 57, 958.
- Berry, G. C. & Fox, T. G. (1968). The viscosity of polymers and their concentrated solutions. *Adv. Polym. Sci.* 5, 261.
- Brandrup, J., Immergut, E. H. & Grulke, E. A. (eds.) (1999). *Polymer Handbook*, 4th ed. Wiley.
- Broseta, D., Fredrickson, G. H., Helfand, E. & Leibler, L. (1990). Molecular weight and polydispersity effects at polymer–polymer interfaces. *Macromolecules* 23, 132.
- Carothers, W. H. (1936). Polymers and polyfunctionality. *Trans. Faraday Soc.* 32, 39.
- de Gennes, P.-G. (1971). Reptation of a polymer chain in the presence of fixed obstacles. *J. Chem. Phys.* 55, 572.
- de Gennes, P.-G. (1979). *Scaling Concepts in Polymer Physics*. Cornell University Press.
- des Cloizeaux, J. (1975). The Lagrangian theory of polymer solutions at intermediate concentrations. *J. Phys. (Paris)* 36, 281.
- Debye, P. (1947). Molecular-weight determination by light scattering. *J. Phys. Colloid Chem.* 51, 18.
- Dobrynin, A. V. & Rubinstein, M. (2005). Theory of polyelectrolytes in solutions and at surfaces. *Prog. Polym. Sci.* 30, 1049.
- Doi, M. & Edwards, S. F. (1986). *The Theory of Polymer Dynamics*. Oxford University Press.
- Doolittle, A. K. (1951). Studies in Newtonian flow II. *J. Appl. Phys.* 22, 1471.
- Ferry, J. D. (1980). *Viscoelastic Properties of Polymers*, 3rd ed. Wiley.
- Fetters, L. J., Lohse, D. J., Richter, D., Witten, T. A. & Zirkel, A. (1994). Connection between polymer molecular weight, density, chain dimensions, and melt viscoelastic properties. *Macromolecules* 27, 4639.
- Flory, P. J. (1941). Molecular size distribution in three dimensional polymers. *J. Am. Chem. Soc.* 63, 3083.
- Flory, P. J. (1942). Thermodynamics of high polymer solutions. *J. Chem. Phys.* 10, 51.
- Flory, P. J. (1949). The configuration of real polymer chains. *J. Chem. Phys.* 17, 303.
- Flory, P. J. (1953). *Principles of Polymer Chemistry*. Cornell University Press.
- Flory, P. J. (1969). *Statistical Mechanics of Chain Molecules*. Interscience.
- Flory, P. J. & Fox, T. G. (1951). Treatment of intrinsic viscosities. *J. Am. Chem. Soc.* 73, 1904.
- Flory, P. J. & Rehner, J. (1943). Statistical mechanics of cross-linked polymer networks II. Swelling. *J. Chem. Phys.* 11, 521.
- Fox, T. G. (1956). Influence of diluent and of copolymer composition on the glass temperature of a polymer system. *Bull. Am. Phys. Soc.* 1, 123.
- Fox, T. G. & Flory, P. J. (1950). Second-order transition temperatures and related properties of polystyrene. *J. Appl. Phys.* 21, 581.
- Gordon, M. & Taylor, J. S. (1952). Ideal copolymers and the second-order transitions of synthetic rubbers. *J. Appl. Chem.* 2, 493.
- Graessley, W. W. (1982). Entangled linear, branched and network polymer systems. *Adv. Polym. Sci.* 47, 67.
- Grubisic, Z., Rempp, P. & Benoit, H. (1967). A universal calibration for gel permeation chromatography. *J. Polym. Sci. B* 5, 753.
- Helfand, E. & Tagami, Y. (1972). Theory of the interface between immiscible polymers II. *J. Chem. Phys.* 56, 3592.
- Hiemenz, P. C. & Lodge, T. P. (2007). *Polymer Chemistry*, 2nd ed. CRC Press.
- Hoffman, J. D. & Lauritzen, J. I. (1961). Crystallization of bulk polymers with chain folding. *J. Res. Natl. Bur. Stand.* 65A, 297.
- Hoffman, J. D. & Weeks, J. J. (1962). Melting process and the equilibrium melting temperature of polychlorotrifluoroethylene. *J. Res. Natl. Bur. Stand.* 66A, 13.
- Huggins, M. L. (1942). Some properties of solutions of long-chain compounds. *J. Phys. Chem.* 46, 151.
- Israelachvili, J. N. (2011). *Intermolecular and Surface Forces*, 3rd ed. Academic Press.
- James, H. M. & Guth, E. (1943). Theory of the elastic properties of rubber. *J. Chem. Phys.* 11, 455.
- Kramers, H. A. (1946). The behavior of macromolecules in inhomogeneous flow. *J. Chem. Phys.* 14, 415.
- Kratky, O. & Porod, G. (1949). Röntgenuntersuchung gelöster Fadenmoleküle. *Recl. Trav. Chim. Pays-Bas* 68, 1106.
- Lauritzen, J. I. & Hoffman, J. D. (1960). Theory of formation of polymer crystals with folded chains in dilute solution. *J. Res. Natl. Bur. Stand.* 64A, 73.
- Leibler, L. (1980). Theory of microphase separation in block copolymers. *Macromolecules* 13, 1602.
- Manning, G. S. (1969). Limiting laws and counterion condensation in polyelectrolyte solutions I. *J. Chem. Phys.* 51, 924.
- Manning, G. S. (1978). The molecular theory of polyelectrolyte solutions with applications to the electrostatic properties of polynucleotides. *Q. Rev. Biophys.* 11, 179.
- Marko, J. F. & Siggia, E. D. (1995). Stretching DNA. *Macromolecules* 28, 8759.
- Mayo, F. R. & Lewis, F. M. (1944). Copolymerization I. *J. Am. Chem. Soc.* 66, 1594.
- Mooney, M. (1940). A theory of large elastic deformation. *J. Appl. Phys.* 11, 582.
- Odijk, T. (1977). Polyelectrolytes near the rod limit. *J. Polym. Sci. Polym. Phys.* 15, 477; Skolnick, J. & Fixman, M. (1977). *Macromolecules* 10, 944.
- Pincus, P. (1976). Excluded volume effects and stretched polymer chains. *Macromolecules* 9, 386.
- Rivlin, R. S. (1948). Large elastic deformations of isotropic materials IV. *Phil. Trans. R. Soc. A* 241, 379.
- Rosenbluth, M. N. & Rosenbluth, A. W. (1955). Monte Carlo calculation of the average extension of molecular chains. *J. Chem. Phys.* 23, 356.
- Rouse, P. E. (1953). A theory of the linear viscoelastic properties of dilute solutions of coiling polymers. *J. Chem. Phys.* 21, 1272.
- Rubinstein, M. & Colby, R. H. (2003). *Polymer Physics*. Oxford University Press.
- Semenov, A. N. (1985). Contribution to the theory of microphase layering in block-copolymer melts. *Sov. Phys. JETP* 61, 733.
- Stockmayer, W. H. (1943). Theory of molecular size distribution and gel formation in branched-chain polymers. *J. Chem. Phys.* 11, 45.
- Strobl, G. (2007). *The Physics of Polymers*, 3rd ed. Springer.
- Treloar, L. R. G. (1975). *The Physics of Rubber Elasticity*, 3rd ed. Oxford University Press.
- Williams, M. L., Landel, R. F. & Ferry, J. D. (1955). The temperature dependence of relaxation mechanisms in amorphous polymers and other glass-forming liquids. *J. Am. Chem. Soc.* 77, 3701.
- Zimm, B. H. (1948). The scattering of light and the radial distribution function of high polymer solutions. *J. Chem. Phys.* 16, 1093.
- Zimm, B. H. (1956). Dynamics of polymer molecules in dilute solution. *J. Chem. Phys.* 24, 269.
- Zimm, B. H. & Stockmayer, W. H. (1949). The dimensions of chain molecules containing branches and rings. *J. Chem. Phys.* 17, 1301.
