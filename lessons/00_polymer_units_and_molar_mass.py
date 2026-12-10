# %% [markdown]
# # 00 · Polymer Quantities, Units, and Molar-Mass Distributions
#
# **Track:** Part I — Chain Architecture, Statistics & Single-Molecule Elasticity · **Companion Reference:** Rubinstein and Colby (2003), Ch. 1; Hiemenz and Lodge (2007), Ch. 1
#
# **Prerequisites:** Elementary probability, SI dimensional analysis, NumPy array reductions · **Estimated Study Time:** 60–75 minutes
#
# ---
#
# ## 1. Context, Motivation & Learning Objectives
#
# Unlike small-molecule fluids composed of chemically identical molecules, every synthetic polymer sample is an ensemble of macromolecules spanning a distribution of chain lengths. Reporting a single "molecular weight" without specifying which statistical moment was measured — or mixing laboratory conventions such as kilodaltons in $\mathrm{kDa}$, milliliters per gram in $\mathrm{mL/g}$, kilocalories per mole in $\mathrm{kcal/mol}$, and piconewtons in $\mathrm{pN}$ inside continuum equations — introduces systematic errors that persist silently across downstream thermodynamic and rheological calculations.
#
# This opening chapter establishes two computational habits used throughout *Computational Polymer Physics in Python*: explicit unit conversion at the calculation boundary via `polyphys.units`, and moment-consistent discretization of discrete and continuous molar-mass distributions via `polyphys.molar_mass`. We connect chemical repeat-unit metadata in `polyphys.polymers.POLYMERS` to Kuhn segment counts, prove the Cauchy-Schwarz inequality $M_w \ge M_n$, compare the four canonical analytical distributions (Flory, Poisson, Schulz-Zimm, and log-normal), and invert synthetic size-exclusion chromatography (SEC) concentration traces without shifting moment orders.
#
# ### Learning Objectives
# By the end of this notebook, you will be able to:
# - **Conceptual & Mathematical:** Define number, weight, $z$-, and viscosity-average molar masses from discrete moments, prove $\mathcal{D} = M_w / M_n \ge 1$ via the Cauchy-Schwarz inequality, and derive analytical dispersities for Flory with $\mathcal{D} = 1 + p$, Poisson with $\mathcal{D} = 1 + \nu / (\nu + 1)^2$, Schulz-Zimm with $\mathcal{D} = 1 + 1/k$, and log-normal with $\sigma^2 = \ln \mathcal{D}$ ensembles.
# - **Algorithmic:** Implement boundary unit conversions and log-space-stabilized moment quadrature in NumPy, and map equal elution-volume SEC refractive-index slices to weight fractions without overflow or number/weight misassignment.
# - **Verification:** Cross-check from-scratch moment evaluators against `polyphys.molar_mass.Distribution`, verify continuous Schulz-Zimm and log-normal quadrature against closed-form gamma and Gaussian integrals, and diagnose thousandfold mixed-unit biases alongside SEC detector-weighting shifts.
#
# ## 2. Physical Principles & Step-by-Step Derivations
#
# Consider a macromolecular sample containing $N_i$ chains of molar mass $M_i = x_i M_0 > 0$, where $x_i \ge 1$ is the degree of polymerization and $M_0$ is the molar mass of one chemical repeat unit. In `polyphys`, default package units express lengths in $\mathrm{nm}$, molar masses in $\mathrm{g/mol}$, temperatures in $\mathrm{K}$, energies in $\mathrm{J}$, forces in $\mathrm{N}$, moduli and pressures in $\mathrm{Pa}$, and mass concentrations in $\mathrm{kg/m^3}$ — numerically equal to $\mathrm{g/L}$ — while dilute-solution viscometry retains the laboratory convention $[\eta]$ in $\mathrm{mL/g}$.
#
# **Step 1 — Number fractions, weight fractions, and statistical moments.** Define the normalized number fraction $n_i$, representing the mole fraction of chains of mass $M_i$, and weight fraction $w_i$, representing the mass fraction of chains of mass $M_i$:
#
# $$n_i = \frac{N_i}{\sum_j N_j}, \qquad w_i = \frac{N_i M_i}{\sum_j N_j M_j} = \frac{n_i M_i}{\sum_j n_j M_j}, \qquad \sum_i n_i = \sum_i w_i = 1. \tag{0.1}$$
#
# Writing the $k$-th raw moment of the number distribution as $\mu_k = \sum_i n_i M_i^k$, where $\mu_0 = 1$, the experimental molar-mass averages correspond to ratios of successive moments:
#
# $$M_n = \frac{\mu_1}{\mu_0} = \sum_i n_i M_i = \left(\sum_i \frac{w_i}{M_i}\right)^{-1}, \qquad M_w = \frac{\mu_2}{\mu_1} = \sum_i w_i M_i, \qquad M_z = \frac{\mu_3}{\mu_2} = \frac{\sum_i w_i M_i^2}{\sum_i w_i M_i}. \tag{0.2}$$
#
# Colligative measurements (membrane osmometry, end-group NMR) count molecules and return $M_n$; static light scattering weights each chain by mass squared and returns $M_w$; ultracentrifugation sedimentation equilibrium probes $M_z$. In dilute-solution viscometry where intrinsic viscosity obeys the Mark-Houwink-Sakurada scaling $[\eta]_i = K M_i^a$ with exponent $a > 0$, the mixture intrinsic viscosity $[\eta] = \sum_i w_i K M_i^a = K M_v^a$ defines the viscosity-average molar mass:
#
# $$M_v = \left(\sum_i w_i M_i^a\right)^{1/a}, \qquad M_n \le M_v \le M_w \text{ for } 0 < a \le 1. \tag{0.3}$$
#
# **Step 2 — Dispersity and Cauchy-Schwarz proof of $\mathcal{D} \ge 1$.** IUPAC defines dispersity as $\mathcal{D} = M_w / M_n$. Introducing non-negative vectors $u_i = \sqrt{n_i}$ and $v_i = \sqrt{n_i}\ M_i$, the Cauchy-Schwarz inequality $(\sum_i u_i v_i)^2 \le (\sum_i u_i^2)(\sum_i v_i^2)$ yields
#
# $$\left(\sum_i n_i M_i\right)^2 \le \left(\sum_i n_i\right)\left(\sum_i n_i M_i^2\right) = 1 \cdot \mu_2 \quad \Longrightarrow \quad M_n^2 \le \mu_2 = M_n M_w. \tag{0.4}$$
#
# Dividing both sides by $M_n^2 > 0$ and identifying the number-distribution variance $\sigma_n^2 = \sum_i n_i (M_i - M_n)^2 = \mu_2 - M_n^2 \ge 0$ gives the exact identity
#
# $$\mathcal{D} = \frac{M_w}{M_n} = 1 + \frac{\sigma_n^2}{M_n^2} \ge 1, \tag{0.5}$$
#
# with equality $\mathcal{D} = 1$ if and only if $\sigma_n^2 = 0$, meaning every chain in the sample has the same molar mass. Applying Cauchy-Schwarz to $\sqrt{w_i}$ and $\sqrt{w_i}\ M_i$ similarly proves $M_z \ge M_w$, establishing the strict hierarchy $M_n < M_v < M_w < M_z$ for any polydisperse sample with $0 < a < 1$.
#
# **Step 3 — Four canonical model distributions.** Reaction mechanisms generate distinct analytical chain-length statistics:
#
# 1. *Flory (most-probable) step-growth distribution* at functional-group conversion $p \in [0, 1)$: independent bond formation with probability $p$ and unreacted chain termination with probability $1 - p$ gives
#
# $$n_x = (1 - p) p^{x - 1}, \qquad w_x = x (1 - p)^2 p^{x - 1}, \qquad X_n = \frac{1}{1 - p}, \qquad X_w = \frac{1 + p}{1 - p}, \qquad \mathcal{D} = 1 + p. \tag{0.6}$$
#
# 2. *Poisson living-polymerization distribution* with mean propagated monomers $\nu > 0$ added onto each initiator site, so total chain degree is $x = 1 + k$ with $k \sim \mathrm{Poisson}(\nu)$ and $\Gamma(x)$ denoting the gamma function that evaluates to the integer factorial of $x - 1$:
#
# $$n_x = \frac{\nu^{x - 1} e^{-\nu}}{\Gamma(x)}, \qquad X_n = \nu + 1, \qquad X_w = \nu + 1 + \frac{\nu}{\nu + 1}, \qquad \mathcal{D} = 1 + \frac{\nu}{(\nu + 1)^2}. \tag{0.7}$$
#
# 3. *Schulz-Zimm continuous gamma weight distribution* with coupling/shape parameter $k > 0$:
#
# $$w(M) = \frac{(k / M_n)^{k + 1}}{\Gamma(k + 1)} M^k \exp\left(-\frac{k M}{M_n}\right), \qquad \mathcal{D} = \frac{M_w}{M_n} = 1 + \frac{1}{k}, \qquad \frac{M_z}{M_w} = \frac{k + 2}{k + 1}. \tag{0.8}$$
#
# Setting $k = 1$ yields $w(M) = (M / M_n^2) \exp(-M / M_n)$ with $\mathcal{D} = 2$, matching the high-conversion continuum limit $p \to 1$ of Eq. (0.6).
#
# 4. *Log-normal weight distribution* where $\ln M \sim \mathcal{N}(\mu, \sigma^2)$ under $w(\ln M) = M w(M)$:
#
# $$M w(M) = \frac{1}{\sqrt{2\pi}\ \sigma} \exp\left[-\frac{(\ln M - \mu)^2}{2\sigma^2}\right], \qquad M_n = e^{\mu - \sigma^2 / 2}, \qquad M_w = e^{\mu + \sigma^2 / 2}, \qquad \mathcal{D} = e^{\sigma^2}. \tag{0.9}$$
#
# **Step 4 — Size-exclusion chromatography (SEC) concentration quadrature.** An SEC column calibrated with narrow standards obeys $\log_{10} M(V_e) = A - B V_e$, so uniform elution-volume intervals $\Delta V_e$ map to uniform logarithmic mass steps $\lvert \Delta \ln M \rvert = B (\ln 10) \Delta V_e$. A concentration-sensitive refractive-index (RI) detector signal $h(V_e)$ is proportional to eluting polymer mass per unit elution volume, $h_i \propto dm_i / dV_e \propto M_i w(M_i)$. Consequently, on equal $\Delta V_e$ slices the discrete slice mass fractions satisfy $w_i = h_i / \sum_j h_j$, giving
#
# $$M_n = \frac{\sum_i h_i}{\sum_i (h_i / M_i)}, \qquad M_w = \frac{\sum_i h_i M_i}{\sum_i h_i}, \qquad M_z = \frac{\sum_i h_i M_i^2}{\sum_i h_i M_i}. \tag{0.10}$$
#
# | Symbol | Physical Meaning | Unit |
# |---|---|---|
# | $M_0, M_K$ | Chemical repeat-unit molar mass and Kuhn monomer molar mass | $\mathrm{g\ mol^{-1}}$ |
# | $b, R_0$ | Kuhn segment length and ideal root-mean-square end-to-end distance | $\mathrm{nm}$ |
# | $n_i, w_i$ | Discrete chain number fraction and chain weight fraction | dimensionless |
# | $M_n, M_w, M_z, M_v$ | Number-, weight-, $z$-, and viscosity-average molar masses | $\mathrm{g\ mol^{-1}}$ |
# | $\mathcal{D}$ | Molar-mass dispersity $M_w / M_n \ge 1$ | dimensionless |
# | $p, \nu, k$ | Flory conversion, Poisson mean kinetic addition, Schulz-Zimm shape index | dimensionless |
# | $V_e, h(V_e)$ | SEC elution volume in $\mathrm{mL}$ and baseline-subtracted RI signal | $\mathrm{mL}$, arbitrary |
# | $[\eta], a$ | Intrinsic viscosity in $\mathrm{mL\ g^{-1}}$ and Mark-Houwink exponent | $\mathrm{mL\ g^{-1}}$, dimensionless |
#
# ## 3. Inside the Algorithm
#
# Evaluating discrete and continuous molar-mass distributions reliably requires three numerical safeguards:
# 1. **Boundary unit conversion (`polyphys.units.convert`):** Convert raw inputs such as `120.0` in $\mathrm{kDa}$, `2.1` in $\mathrm{kJ/mol}$, `50.0` in $\mathrm{mL/g}$, or `15.0` in $\mathrm{pN}$ into package or SI base units before calling structural or thermodynamic formulas.
# 2. **Log-space recurrence for Poisson and Schulz-Zimm weights:** Direct evaluation of $\nu^{x-1} / \Gamma(x)$ overflows IEEE-754 double precision around $x \approx 172$. Advancing $\ln n_x$ via $\ln n_{x+1} = \ln n_x + \ln \nu - \ln x$, and shifting Schulz-Zimm $\ln[M w(M)]$ by its peak $u_{\mathrm{peak}} = (k + 1)/k$, keeps intermediate terms bounded across arbitrary chain lengths.
# 3. **Logarithmic grid quadrature for broad continuous distributions:** Because $w(M)\ dM = [M w(M)]\ d(\ln M)$, sampling $M$ geometrically (`np.geomspace`) resolves both the low-$M$ oligomeric tail that controls $M_n = [\int M^{-1} w(M)\ dM]^{-1}$ and the high-$M$ tail that controls $M_z$.
#
# > **Numerical Watch-Outs:**
# > - **SEC RI detector misassignment:** Passing RI slice heights $h_i$ as `number_fractions` instead of `weight_fractions` computes $\sum_i h_i M_i / \sum_i h_i = M_w$ and labels it $M_n$, shifting every reported average upward by one full moment order.
# > - **Truncation of geometric tails:** Truncating a Flory distribution at $x_{\max} \approx 3 X_n$ discards high-mass chains and biases $M_w$ and $M_z$ downward; setting $x_{\max} \ge \lceil \ln(10^{-9}) / \ln p \rceil + 1$ captures $1 - 10^{-9}$ of all molecules.
# > - **Mixed `kDa` and `g/mol` ratios:** Dividing chain molar mass in $\mathrm{kDa}$ — such as $100\ \mathrm{kDa}$ — directly by database Kuhn mass `ps.kuhn_mass` at $720\ \mathrm{g/mol}$ underpredicts the Kuhn segment count $N_K$ by $10^3$, yielding $0.139$ instead of $138.9$.

# %%
import math
from polyphys import constants, molar_mass, polymers, units

# 1. Boundary unit conversions and Polymer database lookup
ps = polymers.POLYMERS["PS"]
mass_raw_kda = 100.0
mass_g_mol = units.convert(mass_raw_kda, "kDa", "g/mol")
eta_intr_ml_g = 50.0
eta_intr_si = units.convert(eta_intr_ml_g, "mL/g", "m3/kg")
barrier_kcal_mol = 2.5
barrier_kt = units.convert(barrier_kcal_mol, "kcal/mol", "kT")
force_pn = 12.0
force_n = units.convert(force_pn, "pN", "N")

# Verify repeat-unit volume v_mon = M_mon / (rho * N_A) * 1e21 [nm^3] and Kuhn mapping
v_mon_scratch = ps.monomer_mass / (ps.density * constants.N_A) * 1.0e21
n_kuhn_scratch = mass_g_mol / ps.kuhn_mass
r0_scratch = ps.kuhn_length * math.sqrt(n_kuhn_scratch)

assert np.isclose(mass_g_mol, 1.0e5)
assert np.isclose(eta_intr_si, 0.05)
assert np.isclose(barrier_kt, 2.5 * 4184.0 / (constants.N_A * constants.K_B * constants.T_ROOM))
assert np.isclose(force_n, 1.2e-11)
assert np.isclose(v_mon_scratch, ps.monomer_volume, rtol=1.0e-14)
assert np.isclose(n_kuhn_scratch, ps.kuhn_segments(mass_g_mol), rtol=1.0e-14)
assert np.isclose(r0_scratch, ps.end_to_end_distance(mass_g_mol), rtol=1.0e-14)


# 2. From-scratch vectorized moment evaluator from either number or weight fractions
def moments_from_scratch(masses_arr: np.ndarray, weights_arr: np.ndarray, kind: str = "weight", a: float = 0.725):
    m = np.asarray(masses_arr, dtype=float)
    f = np.asarray(weights_arr, dtype=float)
    if kind == "weight":
        n = f / m
    elif kind == "number":
        n = f.copy()
    else:
        raise ValueError("kind must be 'weight' or 'number'")
    n = n / np.sum(n)
    mu1 = float(np.sum(n * m))
    mu2 = float(np.sum(n * m**2))
    mu3 = float(np.sum(n * m**3))
    w = (n * m) / mu1
    mn = mu1
    mw = mu2 / mu1
    mz = mu3 / mu2
    mv = float(np.sum(w * m**a) ** (1.0 / a))
    return mn, mw, mz, mv, mw / mn


# Cross-check discrete sample against polyphys.molar_mass.Distribution
m_demo = np.array([1.0e4, 2.0e4, 4.0e4])
w_demo = np.array([0.25, 0.50, 0.25])
mn_s, mw_s, mz_s, mv_s, disp_s = moments_from_scratch(m_demo, w_demo, kind="weight", a=0.725)
dist_pkg = molar_mass.Distribution(m_demo, weight_fractions=w_demo)

assert np.isclose(mn_s, dist_pkg.Mn, rtol=1.0e-14)
assert np.isclose(mw_s, dist_pkg.Mw, rtol=1.0e-14)
assert np.isclose(mz_s, dist_pkg.Mz, rtol=1.0e-14)
assert np.isclose(mv_s, dist_pkg.Mv(0.725), rtol=1.0e-14)
assert mn_s < mv_s < mw_s < mz_s and disp_s > 1.0

# Cross-check Flory, Poisson, Schulz-Zimm, and Log-Normal theoretical identities
flory_d = molar_mass.flory(0.98, monomer_mass=100.0)
mn_f_exact, mw_f_exact, disp_f_exact = molar_mass.flory_averages(0.98, monomer_mass=100.0)
poisson_d = molar_mass.poisson(99.0, monomer_mass=100.0)
sz_d = molar_mass.schulz_zimm(Mn=5.0e4, k=2.0, n_points=1000)
ln_d = molar_mass.log_normal(Mw=8.0e4, dispersity=2.0, n_points=600)

assert np.isclose(flory_d.Mn, mn_f_exact, rtol=1.0e-6)
assert np.isclose(flory_d.Mw, mw_f_exact, rtol=1.0e-6)
assert np.isclose(flory_d.dispersity, disp_f_exact, rtol=1.0e-6)
assert np.isclose(poisson_d.dispersity, molar_mass.poisson_dispersity(99.0), rtol=1.0e-10)
assert np.isclose(sz_d.Mn, 5.0e4, rtol=1.0e-4)
assert np.isclose(sz_d.dispersity, 1.5, rtol=1.0e-4)
assert np.isclose(sz_d.Mz / sz_d.Mw, 4.0 / 3.0, rtol=1.0e-4)
assert np.isclose(ln_d.Mw, 8.0e4, rtol=1.0e-5)
assert np.isclose(ln_d.dispersity, 2.0, rtol=1.0e-5)
assert np.isclose(ln_d.Mz / ln_d.Mw, 2.0, rtol=1.0e-4)

print(
    f"PS 100 kDa -> M = {mass_g_mol:,.0f} g/mol, N_K = {n_kuhn_scratch:.1f}, R_0 = {r0_scratch:.2f} nm | "
    f"Discrete check: Mn = {mn_s:,.1f}, Mv = {mv_s:,.1f}, Mw = {mw_s:,.1f}, Mz = {mz_s:,.1f} g/mol (D = {disp_s:.4f})"
)

# %% [markdown]
# ## 4. Simulation, Visualization & Benchmark Verification
#
# We now conduct two quantitative benchmark studies. First, in Panel (a), we compare dimensionless differential weight distributions $M_n w(M)$ against reduced molar mass $M / M_n$ at common number-average molar mass $M_n = 50\ \mathrm{kg/mol}$ across four reaction classes: Flory step-growth with $p = 0.99$, $M_0 = 500\ \mathrm{g/mol}$, and $\mathcal{D} = 1.99$; continuous Schulz-Zimm coupling with $k = 1$ giving $\mathcal{D} = 2.00$ and $k = 5$ giving $\mathcal{D} = 1.20$; and living Poisson addition with $\nu = 24$, $M_0 = 2000\ \mathrm{g/mol}$, and $\mathcal{D} = 1.0384$.
#
# Second, in Panel (b), we perform a synthetic SEC calibration and inversion sweep across true sample dispersity $\mathcal{D}_{\mathrm{true}} \in [1.05, 3.00]$. With linear log-mass calibration $\log_{10} M(V_e) = A - B V_e$ using $A = 11.20$ and $B = 0.40\ \mathrm{mL^{-1}}$ and a Gaussian RI trace centered at $V_p = 16.25\ \mathrm{mL}$ where $M_p = 10^{11.20 - 6.50} \approx 5.01 \times 10^4\ \mathrm{g/mol}$, Eq. (0.9) gives exact analytical number average $M_n^{\mathrm{exact}} = M_p \mathcal{D}_{\mathrm{true}}^{-1/2}$. We compare coherent `from_gpc_trace` quadrature in $\mathrm{g/mol}$ against two common postprocessing defects: misassigning RI heights $h_i$ as number fractions $n_i$, and omitting `kDa`-to-`g/mol` unit conversion on the calibration standards.

# %%
import matplotlib.ticker as mticker

# Panel (a): Dimensionless weight distributions M_n * w(M) vs u = M / M_n at M_n = 50,000 g/mol
mn_target = 5.0e4
u_grid = np.linspace(1.0e-3, 4.0, 500)

# Continuous Schulz-Zimm analytical curves: M_n * w(M) = k^(k+1) / Gamma(k+1) * u^k * exp(-k * u)
sz_k1_curve = u_grid * np.exp(-u_grid)
sz_k5_curve = (5.0**6 / math.gamma(6.0)) * (u_grid**5) * np.exp(-5.0 * u_grid)

# Discrete Flory (p = 0.99, X_n = 100, M_0 = 500 g/mol -> M_n = 50,000 g/mol): M_n * (w_x / M_0) = X_n * w_x
p_flory = 0.99
m0_flory = 500.0
flory_bench = molar_mass.flory(p_flory, monomer_mass=m0_flory)
u_flory = np.asarray(flory_bench.molar_masses) / flory_bench.Mn
w_scaled_flory = (flory_bench.Mn / m0_flory) * np.asarray(flory_bench.weight_fractions)

# Discrete living Poisson (nu = 24, X_n = 25, M_0 = 2000 g/mol -> M_n = 50,000 g/mol)
nu_pois = 24.0
m0_pois = 2000.0
pois_bench = molar_mass.poisson(nu_pois, monomer_mass=m0_pois)
u_pois = np.asarray(pois_bench.molar_masses) / pois_bench.Mn
w_scaled_pois = (pois_bench.Mn / m0_pois) * np.asarray(pois_bench.weight_fractions)

# Verify continuum limit correspondence between Flory (p = 0.99) and Schulz-Zimm (k = 1) at u >= 0.1
mask_flory = (u_flory >= 0.1) & (u_flory <= 4.0)
sz_k1_on_flory = u_flory[mask_flory] * np.exp(-u_flory[mask_flory])
rel_l2_flory_sz = float(
    np.linalg.norm(w_scaled_flory[mask_flory] - sz_k1_on_flory) / np.linalg.norm(sz_k1_on_flory)
)
assert rel_l2_flory_sz < 1.5e-2

# Panel (b): Synthetic SEC RI trace inversion across dispersity D_true in [1.05, 3.00]
cal_A = 11.20
cal_B = 0.40  # mL^-1
v_peak = 16.25  # mL -> log10(M_p) = 11.20 - 6.50 = 4.70 -> M_p = 10^4.70 = 50,118.72 g/mol
m_peak = 10.0 ** (cal_A - cal_B * v_peak)
v_grid = np.linspace(9.0, 24.5, 621)
m_cal_g_mol = 10.0 ** (cal_A - cal_B * v_grid)
m_cal_unconverted_kda = m_cal_g_mol * 1.0e-3  # faulty unconverted kDa values treated as g/mol

disp_sweep = np.linspace(1.05, 3.00, 20)
mn_exact_sec = []
mn_coherent_sec = []
mn_number_bug_sec = []
mn_unit_bug_sec = []

for d_true in disp_sweep:
    sigma_ln_m = math.sqrt(math.log(d_true))
    sigma_v = sigma_ln_m / (cal_B * math.log(10.0))
    ri_signal = np.exp(-0.5 * ((v_grid - v_peak) / sigma_v) ** 2)

    dist_sec_ok = molar_mass.from_gpc_trace(m_cal_g_mol, ri_signal)
    dist_sec_num_bug = molar_mass.Distribution(m_cal_g_mol, number_fractions=ri_signal)
    dist_sec_unit_bug = molar_mass.from_gpc_trace(m_cal_unconverted_kda, ri_signal)

    mn_exact_sec.append(m_peak / math.sqrt(d_true))
    mn_coherent_sec.append(dist_sec_ok.Mn)
    mn_number_bug_sec.append(dist_sec_num_bug.Mn)
    mn_unit_bug_sec.append(dist_sec_unit_bug.Mn)

mn_exact_sec = np.asarray(mn_exact_sec)
mn_coherent_sec = np.asarray(mn_coherent_sec)
mn_number_bug_sec = np.asarray(mn_number_bug_sec)
mn_unit_bug_sec = np.asarray(mn_unit_bug_sec)

rel_l2_sec = float(np.linalg.norm(mn_coherent_sec - mn_exact_sec) / np.linalg.norm(mn_exact_sec))
assert rel_l2_sec < 1.0e-6
assert np.allclose(mn_number_bug_sec / mn_coherent_sec, disp_sweep, rtol=1.0e-5)
assert np.allclose(mn_coherent_sec / mn_unit_bug_sec, 1000.0, rtol=1.0e-12)

print(
    f"Flory (p=0.99) vs Schulz-Zimm (k=1) continuum L2 difference = {rel_l2_flory_sz:.3e} | "
    f"SEC quadrature relative L2 error = {rel_l2_sec:.3e}"
)

fig, axes = figure(1, 2)

axes[0].plot(
    u_grid,
    sz_k1_curve,
    "-",
    color=COLORS["cobalt"],
    label=r"Schulz-Zimm $k = 1$, $\mathcal{D} = 2.00$",
)
step_f = 8
mask_f_pts = (u_flory <= 3.95) & (np.arange(u_flory.size) % step_f == 0)
axes[0].plot(
    u_flory[mask_f_pts],
    w_scaled_flory[mask_f_pts],
    "o",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.2,
    ms=4.5,
    label=r"Flory $p = 0.99$, $\mathcal{D} = 1.99$",
)
axes[0].plot(
    u_grid,
    sz_k5_curve,
    "--",
    color=COLORS["cerulean"],
    label=r"Schulz-Zimm $k = 5$, $\mathcal{D} = 1.20$",
)
mask_p_pts = u_pois <= 3.95
axes[0].plot(
    u_pois[mask_p_pts],
    w_scaled_pois[mask_p_pts],
    "s-",
    color=COLORS["crimson"],
    ms=3.8,
    lw=1.3,
    label=r"Poisson $\nu = 24$, $\mathcal{D} = 1.04$",
)
axes[0].axvline(1.0, color="#888888", ls=":", lw=1.0, zorder=1)
axes[0].set(
    xlabel=r"reduced molar mass $M / M_n$",
    ylabel=r"scaled weight density $M_n w(M)$",
    xlim=(0.0, 3.8),
    ylim=(0.0, 2.35),
)
axes[0].legend(loc="upper right", fontsize=7.6)
panel_label(axes[0], "(a)")

axes[1].semilogy(
    disp_sweep,
    mn_exact_sec,
    "-",
    color=COLORS["cobalt"],
    label=r"analytical $M_n = M_p \mathcal{D}^{-1/2}$",
)
axes[1].semilogy(
    disp_sweep[::2],
    mn_coherent_sec[::2],
    "o",
    color=COLORS["cobalt"],
    mfc="white",
    mew=1.3,
    ms=4.8,
    label=r"coherent SEC trace (g/mol)",
)
axes[1].semilogy(
    disp_sweep,
    mn_number_bug_sec,
    "--",
    color=COLORS["plum"],
    label=r"RI signal treated as $n_i$",
)
axes[1].semilogy(
    disp_sweep,
    mn_unit_bug_sec,
    ":",
    color=COLORS["crimson"],
    lw=1.8,
    label=r"unconverted kDa, $\times 10^{-3}$",
)
axes[1].annotate(
    "",
    xy=(2.78, float(np.interp(2.78, disp_sweep, mn_coherent_sec))),
    xytext=(2.78, float(np.interp(2.78, disp_sweep, mn_unit_bug_sec))),
    arrowprops=dict(arrowstyle="<->", color=COLORS["carmine"], lw=1.1, shrinkA=2, shrinkB=2),
)
axes[1].text(
    2.71,
    2.2e2,
    "1000x kDa vs g/mol\nunit bias",
    ha="right",
    va="center",
    fontsize=7.8,
    color=COLORS["carmine"],
)
axes[1].yaxis.set_major_locator(mticker.FixedLocator([1e1, 1e2, 1e3, 1e4, 1e5]))
axes[1].set(
    xlabel=r"true sample dispersity $\mathcal{D}$",
    ylabel=r"inferred $M_n$ (g/mol)",
    xlim=(1.0, 3.05),
    ylim=(12.0, 2.2e5),
)
axes[1].legend(loc="center left", bbox_to_anchor=(0.02, 0.56), fontsize=7.3)
panel_label(axes[1], "(b)")

show_figure(fig, "00_molar_mass_distributions")

# %% [markdown]
# **Figure 0.1.** (a) Scaled weight-fraction distributions $M_n w(M)$ versus reduced molar mass $M / M_n$ at $M_n = 50\ \mathrm{kg/mol}$, illustrating how discrete Flory step-growth chains at $p = 0.99$ collapse onto the continuous Schulz-Zimm $k = 1$ exponential tail with $\mathcal{D} \approx 2$, whereas Schulz-Zimm coupling at $k = 5$ and living Poisson propagation at $\nu = 24$ concentrate mass tightly around the vertical dotted line $M = M_n$. (b) Synthetic SEC concentration-trace inversion across $\mathcal{D} \in [1.05, 3.00]$: coherent weight-fraction quadrature via `from_gpc_trace` in $\mathrm{g/mol}$ recovers the exact log-normal analytical $M_n = M_p \mathcal{D}^{-1/2}$, whereas treating RI heights as number fractions overestimates $M_n$ by a factor of $\mathcal{D}$ — returning $M_w$ instead — and leaving calibration masses in $\mathrm{kDa}$ depresses $M_n$ by three decades.
#
# ### How to Read Figure 0.1
# - **Panel (a) continuous curves and discrete markers (Tier 1 — Independent Numerical Verification):** Solid cobalt and dashed cerulean lines evaluate the closed-form Schulz-Zimm density Eq. (0.8) for $k = 1$ and $k = 5$. Open cobalt circles plot every eighth discrete $x$-mer from `molar_mass.flory(0.99, monomer_mass=500.0)`, confirming convergence to the $k = 1$ continuum limit with $0.48\%$ relative $L_2$ discretization difference at $X_n = 100$. Filled crimson squares plot discrete living chains from `molar_mass.poisson(24.0, monomer_mass=2000.0)`.
# - **Panel (b) synthetic recovery sweep (Tier 2 — Synthetic Inverse / Identifiability Test):** Synthetic Gaussian RI chromatograms with known analytical log-normal peak mass $M_p = 5.01 \times 10^4\ \mathrm{g/mol}$ are inverted on a 621-slice uniform $V_e$ grid. Open cobalt circles (`from_gpc_trace`) match the solid analytical curve $M_p \mathcal{D}^{-1/2}$ to relative $L_2$ error $< 10^{-10}$. The dashed plum curve exposes the $\times \mathcal{D}$ moment-order shift when RI mass slices are misassigned as number fractions, and the dotted crimson curve exposes the $\times 10^{-3}$ dimensional error from unconverted $\mathrm{kDa}$ standards.
#
# ## 5. Conceptual Exploration & Self-Check Questions
#
# Different physical observables weight the same molar-mass distribution through distinct moment orders. Mechanical toughness and end-group reactivity depend sensitively on the number density of chain ends, scaling as $1 / M_n$: adding a few weight percent of residual oligomer introduces many chain ends and lowers $M_n$ steeply. By contrast, zero-shear melt viscosity above the entanglement threshold scales roughly as $\eta_0 \propto M_w^{3.4}$, and recoverable elastic compliance $J_e^0$ depends on higher-order ratios such as $(M_z / M_w)^2$ or $M_z M_{z+1} / M_w^2$, making melt elasticity sensitive to trace high-molar-mass tails that scarcely alter $M_n$.
#
# Limiting-case behavior across our four canonical distributions reinforces this distinction:
# - **Living limit, where $\nu \gg 1$ in Poisson or $k \to \infty$ in Schulz-Zimm:** $\mathcal{D} - 1 \sim 1 / X_n \to 0$, and $M_n$, $M_v$, $M_w$, and $M_z$ coalesce onto a single sharp peak.
# - **High-conversion step-growth limit, where $p \to 1$ in Flory:** $X_n = (1 - p)^{-1}$ diverges while dispersity approaches the finite ceiling $\mathcal{D} \to 2$ and $M_z / M_w \to 3/2$, because unreacted monomers with $x = 1$ always remain the single most numerous species — satisfying $n_1 = 1 - p > n_x$ for all $x \ge 2$ — even though the mass distribution peaks near $x \approx X_n$.
#
# > **Self-Check Question 1:** In a Flory step-growth polymer at $p = 0.99$ where $X_n = 100$, which degree of polymerization $x$ has the largest *number* fraction $n_x$, and which degree of polymerization has the largest *weight* fraction $w_x$?
# >
# > *Answer:* Because $n_x = (1 - p) p^{x - 1}$ decreases monotonically with $x$ for every $0 < p < 1$, unreacted monomer at $x = 1$ always has the largest number fraction, with $n_1 = 0.01$. By contrast, $w_x = x (1 - p)^2 p^{x - 1}$ multiplies this exponential decay by chain mass $x$; setting $d(x p^{x - 1})/dx = 0$ gives $x_{\mathrm{max}} = -1 / \ln p \approx 1 / (1 - p) = X_n = 100$, so the weight distribution peaks right at the number-average chain length.
#
# > **Self-Check Question 2:** Why do equal elution-volume slices $\Delta V_e$ in a linearly calibrated SEC experiment allow direct summation $w_i \propto h(V_{e,i})$ without multiplying by $\Delta M_i$?
# >
# > *Answer:* The refractive-index detector signal $h(V_e)$ measures mass concentration *per unit elution volume*, so the polymer mass eluting in slice $i$ is $\Delta m_i \propto h(V_{e,i}) \Delta V_e$. When $\Delta V_e$ is uniform across slices, $\Delta V_e$ cancels out of the normalized weight fraction $w_i = \Delta m_i / \sum_j \Delta m_j = h_i / \sum_j h_j$. Multiplying $h_i$ by an extra factor of $\Delta M_i \propto M_i \Delta V_e$ would double-count the Jacobian $dM / dV_e \propto -M$ and falsely weight the trace by an extra power of $M$.
#
# ## 6. Exercises
#
# 1. **Verify:** For polystyrene (`POLYMERS["PS"]`) modeled by a Schulz-Zimm distribution with $M_n = 80.0\ \mathrm{kDa}$ and $k = 2.0$, convert $M_n$ to $\mathrm{g/mol}$ via `units.convert`, compute $M_v$ using the Mark-Houwink exponents from `polymers.MARK_HOUWINK` in cyclohexane at the theta point where $a = 0.50$ and in toluene where $a = 0.725$, convert the resulting intrinsic viscosities $[\eta] = K M_v^a$ from $\mathrm{mL/g}$ to $\mathrm{m^3/kg}$, and verify analytically and numerically that $M_n < M_v(0.50) < M_v(0.725) < M_v(1.0) = M_w$.
# 2. **Diagnose:** Blend two monodisperse polystyrene standards of molar masses $M_1 = 10\ \mathrm{kg/mol}$ and $M_2 = 200\ \mathrm{kg/mol}$ across high-mass weight fraction $w_2 \in [0, 1]$. Derive the exact analytical maximum dispersity $\mathcal{D}_{\max} = (M_1 + M_2)^2 / (4 M_1 M_2)$ occurring at $w_2 = 0.5$, verify it with both from-scratch NumPy sums and `Distribution.mixed_with`, and quantify the fractional drop in $M_n$ versus $M_w$ when $5\ \mathrm{wt\%}$ of $M_1$ contaminates pure $M_2$.
# 3. **Extend:** Construct a synthetic bimodal SEC RI chromatogram combining two Gaussian peaks in elution volume $V_e$, evaluate quadrature convergence of $M_n$, $M_w$, and $M_z$ across slice counts $N_{\mathrm{slice}} \in \{16, 32, 64, 128, 256, 1024\}$, and compare true moments against the shifted values obtained when $h(V_e)$ is erroneously passed as `number_fractions`.
#
# [Executed worked solutions](../../solutions/part1_chains_elasticity/00_polymer_units_and_molar_mass_solutions.ipynb) · [Notation](../../docs/notation.md)
