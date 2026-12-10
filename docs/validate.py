"""Compare polyphys against published reference values and exact solutions.

Usage:  python docs/validate.py        (rewrites docs/VALIDATION.md)

Every row is (group, quantity, reference value, polyphys value, source, relative tolerance).
Reference values are either exact analytical results (evaluated independently here, not by
calling the function under test) or published data quoted to the precision of the source.
"""

import math
from pathlib import Path

from polyphys import (
    POLYMERS,
    GeneralizedMaxwell,
    Maxwell,
    blends,
    characterization,
    crystallization,
    dynamics,
    glass_transition,
    ideal_chain,
    molar_mass,
    polyelectrolytes,
    polymerization,
    real_chain,
    rubber,
    scattering,
    single_chain,
    solutions,
    viscoelasticity,
)
from polyphys.constants import K_B, R_GAS

CASES = []


def case(group, quantity, reference, computed, source, tol=0.01, tier="Tier 1"):
    CASES.append((group, quantity, reference, computed, source, tol, tier))


def _bisect(f, lo, hi, n=200):
    """Independent bisection used to evaluate reference solutions."""
    flo = f(lo)
    for _ in range(n):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if (fm > 0) == (flo > 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _log_integral(f, t_lo, t_hi, n=4000):
    """Integral of f(t) dt on a logarithmic grid (trapezoid in ln t)."""
    a, b = math.log(t_lo), math.log(t_hi)
    h = (b - a) / n
    s = 0.0
    for k in range(n + 1):
        t = math.exp(a + k * h)
        w = 0.5 if k in (0, n) else 1.0
        s += w * f(t) * t
    return s * h


RC = "R&C Table 2.1"

# --- Polymer database consistency (Tier 3 literature parameters) -------------
case(
    "Polymer database",
    "PE Kuhn length from C_inf l / cos(theta/2) [nm]",
    1.4,
    ideal_chain.kuhn_length(POLYMERS["PE"].characteristic_ratio),
    RC + " (b = 1.4 nm)",
    0.03,
    tier="Tier 3",
)
ps = POLYMERS["PS"]
case(
    "Polymer database",
    "PS consistency C_inf n l^2 / (N_K b^2)",
    1.0,
    ps.characteristic_ratio * ps.backbone_bonds(1e5) * ps.bond_length**2 / ps.mean_square_end_to_end(1e5),
    "R&C eq. 2.17: C_inf n l^2 = N b^2",
    0.05,
    tier="Tier 3",
)

# --- Molar mass ---------------------------------------------------------------
p = 0.99
f = molar_mass.flory(p, monomer_mass=100.0)
case("Molar mass", "Flory distribution M_n, p = 0.99", 100 / (1 - p), f.Mn, "exact, X_n = 1/(1-p)", 1e-6)
case("Molar mass", "Flory distribution M_w, p = 0.99", 100 * (1 + p) / (1 - p), f.Mw, "exact, X_w = (1+p)/(1-p)", 1e-6)
case(
    "Molar mass",
    "Flory distribution M_z, p = 0.99",
    100 * (1 + 4 * p + p**2) / (1 - p**2),
    f.Mz,
    "exact, X_z = (1+4p+p^2)/(1-p^2)",
    1e-5,
)
nu = 99.0
case(
    "Molar mass",
    "Poisson dispersity, nu = 99",
    1 + nu / (nu + 1) ** 2,
    molar_mass.poisson(nu).dispersity,
    "exact, D = 1 + nu/(nu+1)^2 (Flory 1940)",
    1e-9,
)
for k in (1.0, 4.0):
    sz = molar_mass.schulz_zimm(1e5, k)
    case("Molar mass", f"Schulz-Zimm M_w/M_n, k = {k:g}", 1 + 1 / k, sz.dispersity, "exact, D = 1 + 1/k", 2e-3)
    case("Molar mass", f"Schulz-Zimm M_z/M_w, k = {k:g}", (k + 2) / (k + 1), sz.Mz / sz.Mw, "exact, (k+2)/(k+1)", 2e-3)
case(
    "Molar mass",
    "Schulz-Zimm M_n, narrow standard k = 400 [g/mol]",
    1e5,
    molar_mass.schulz_zimm(1e5, 400.0).Mn,
    "exact, narrow standard D = 1.0025",
    1e-4,
)
ln = molar_mass.log_normal(1e5, 2.0)
case("Molar mass", "Log-normal M_z/M_w = D, D = 2", 2.0, ln.Mz / ln.Mw, "exact, sigma^2 = ln D", 2e-3)
d = molar_mass.Distribution([1e4, 2e4, 4e4], weight_fractions=[0.25, 0.5, 0.25])
case(
    "Molar mass",
    "M_n of a three-component blend [g/mol]",
    1 / (0.25 / 1e4 + 0.5 / 2e4 + 0.25 / 4e4),
    d.Mn,
    "exact, M_n = 1 / sum(w_i/M_i)",
    1e-12,
)

# --- Polymerisation -----------------------------------------------------------
case("Polymerisation", "Carothers X_n at p = 0.99", 100.0, polymerization.carothers(0.99), "Carothers (1936)", 1e-9)
case(
    "Polymerisation",
    "Limiting X_n at r = 0.98, p = 1",
    1.98 / 0.02,
    polymerization.step_growth_limit(0.98),
    "exact, (1+r)/(1-r)",
    1e-9,
)
case(
    "Polymerisation",
    "Gel point A_2 + B_3, r = 1",
    1 / math.sqrt(2),
    polymerization.gel_point(3),
    "Flory-Stockmayer, p_c = 1/sqrt(f-1)",
    1e-12,
)
case(
    "Polymerisation",
    "Gel point A_4 + B_2, r = 0.8",
    1 / math.sqrt(0.8 * 3),
    polymerization.gel_point(4, r=0.8),
    "Flory (1953), p_c = [r(f-1)]^-1/2",
    1e-12,
)
case("Polymerisation", "Gel point of A_3 self-condensation", 0.5, polymerization.gel_point_af(3), "Flory (1941)", 1e-12)
case(
    "Polymerisation",
    "Mayo-Lewis F_1, r_1 = 2, r_2 = 0.5, f_1 = 0.5",
    2.0 / 3.0,
    polymerization.mayo_lewis(0.5, 2.0, 0.5),
    "ideal copolymerisation, F_1 = r_1 f_1/(r_1 f_1 + f_2)",
    1e-12,
)

# --- Chain statistics ---------------------------------------------------------
cos68 = math.cos(math.radians(68.0))
case(
    "Chain statistics",
    "Freely rotating C_inf, theta = 68 deg",
    (1 + cos68) / (1 - cos68),
    ideal_chain.freely_rotating_characteristic_ratio(68.0),
    "Flory (1969), (1+cos)/(1-cos)",
    1e-12,
)
case(
    "Chain statistics",
    "Freely rotating C_n -> C_inf (n = 10^6)",
    (1 + cos68) / (1 - cos68),
    ideal_chain.characteristic_ratio_finite(1e6),
    "Flory (1969), large-n limit",
    1e-5,
)
L, lp = 1e5, 50.0
case(
    "Chain statistics",
    "Kratky-Porod <R^2>/(2 l_p L), L = 2000 l_p",
    1.0,
    ideal_chain.wlc_mean_square_end_to_end(L, lp) / (2 * lp * L),
    "flexible limit, b = 2 l_p",
    1e-3,
)
case(
    "Chain statistics",
    "Kratky-Porod <R^2>/L^2, L = l_p/1000",
    1.0,
    ideal_chain.wlc_mean_square_end_to_end(0.05, lp) / 0.05**2,
    "rigid-rod limit",
    1e-3,
)
case(
    "Chain statistics",
    "Benoit-Doty <R_g^2>/(l_p L/3), L = 2000 l_p",
    1.0,
    ideal_chain.wlc_radius_of_gyration_squared(L, lp) / (lp * L / 3),
    "flexible limit",
    2e-3,
)
case(
    "Chain statistics",
    "Benoit-Doty <R_g^2>/(L^2/12), L = l_p/1000",
    1.0,
    ideal_chain.wlc_radius_of_gyration_squared(0.05, lp) / (0.05**2 / 12),
    "rigid-rod limit",
    1e-3,
)
case(
    "Chain statistics",
    "Benoit-Doty <R_g^2>/(L^2/12), L = l_p/10^4",
    1.0 - 1e-4 / 5.0,
    ideal_chain.wlc_radius_of_gyration_squared(5e-3, lp) / (5e-3**2 / 12),
    "Benoit & Doty (1953), 1 - L/(5 l_p)",
    1e-8,
)
case(
    "Chain statistics",
    "R_g^2(ring) / R_g^2(linear)",
    0.5,
    (ideal_chain.radius_of_gyration_ring(1000, 1) / ideal_chain.radius_of_gyration_ideal(1000, 1)) ** 2,
    "Kramers (1946), exact 1/2",
    1e-12,
)
case(
    "Chain statistics",
    "Star g-factor, f = 4 arms",
    (3 * 4 - 2) / 4**2,
    (ideal_chain.radius_of_gyration_star(250, 1, 4) / ideal_chain.radius_of_gyration_ideal(1000, 1)) ** 2,
    "Zimm & Stockmayer (1949), (3f-2)/f^2",
    1e-12,
)
N, b = 100.0, 1.0
norm = _log_integral(lambda r: ideal_chain.end_to_end_radial_pdf(r, N, b), 1e-3, 100.0)
case("Chain statistics", "Gaussian radial distribution normalisation", 1.0, norm, "exact, integral = 1", 1e-4)
second = _log_integral(lambda r: r**2 * ideal_chain.end_to_end_radial_pdf(r, N, b), 1e-3, 100.0)
case("Chain statistics", "Gaussian <R^2> / (N b^2)", 1.0, second / (N * b**2), "exact second moment", 1e-4)

# --- Real chains --------------------------------------------------------------
r1, r2 = real_chain.flory_radius(1e4, 1.0, 0.5), real_chain.flory_radius(1e6, 1.0, 0.5)
case(
    "Real chains", "Flory exponent from R_F(N)", 0.6, math.log(r2 / r1) / math.log(100), "Flory (1949), nu = 3/5", 1e-9
)
g1, g2 = real_chain.globule_size(1e4, 1.0, -0.5), real_chain.globule_size(1e6, 1.0, -0.5)
case(
    "Real chains",
    "Globule exponent from R(N)",
    1 / 3,
    math.log(g2 / g1) / math.log(100),
    "space filling, nu = 1/3",
    1e-9,
)
z = 1e4
case(
    "Real chains",
    "Expansion factor alpha^5 at z = 10^4",
    134 / 105 * z,
    real_chain.expansion_factor(z) ** 5 - real_chain.expansion_factor(z) ** 3,
    "modified Flory equation, alpha^5 - alpha^3 = (134/105) z",
    1e-6,
)
case(
    "Real chains",
    "Semidilute Pi ~ phi^x, good solvent",
    1.764 / 0.764,
    solutions.osmotic_pressure_exponent(0.588),
    "des Cloizeaux (1975), 3nu/(3nu-1) = 2.31",
    1e-9,
)
case(
    "Real chains",
    "Semidilute Pi ~ phi^x, theta solvent",
    3.0,
    solutions.osmotic_pressure_exponent(0.5),
    "de Gennes (1979), exponent 3",
    1e-12,
)
case(
    "Real chains",
    "Mark-Houwink exponent, good solvent",
    0.764,
    characterization.mark_houwink_exponent_from_flory(0.588),
    "a = 3 nu - 1 (Flory-Fox)",
    1e-9,
)

# --- Single chain -------------------------------------------------------------
case(
    "Single chain",
    "Langevin L(y) / (y/3), y = 10^-3",
    1.0,
    single_chain.langevin(1e-3) / (1e-3 / 3),
    "small-y limit",
    1e-6,
)
case("Single chain", "Langevin L(y), y = 50", 1 - 1 / 50, single_chain.langevin(50.0), "large-y limit, 1 - 1/y", 1e-12)
case(
    "Single chain",
    "Inverse Langevin round trip, x = 0.95",
    0.95,
    single_chain.langevin(single_chain.inverse_langevin(0.95)),
    "identity",
    1e-9,
)
T = 298.0
case(
    "Single chain",
    "k_B T at 298 K [pN nm]",
    4.11,
    single_chain.thermal_force_scale(1.0, T) * 1e12,
    "R&C / Phillips et al., 4.1 pN nm",
    2e-3,
)
f_lo = 1e-16
case(
    "Single chain",
    "FJC low-force extension / Gaussian",
    1.0,
    single_chain.fjc_extension(f_lo, 100, 1.0, T) / single_chain.gaussian_extension(f_lo, 100, 1.0, T),
    "linear response, x = N b^2 f / 3kT",
    1e-6,
)
Ldna, lpdna = 16400.0, 50.0
case(
    "Single chain",
    "WLC low-force extension, f = 10^-5 pN",
    single_chain.wlc_low_force_extension(1e-17, Ldna, lpdna, T),
    single_chain.wlc_extension(1e-17, Ldna, lpdna, T),
    "Marko & Siggia (1995), x = 2 l_p L f / 3kT",
    1e-3,
)
case(
    "Single chain",
    "WLC extension at 50 pN (lambda-DNA) [nm]",
    Ldna * (1 - math.sqrt(K_B * T / (4 * 50e-12 * lpdna * 1e-9))),
    single_chain.wlc_extension(50e-12, Ldna, lpdna, T),
    "Marko & Siggia (1995), 1 - (kT/4 f l_p)^1/2",
    1e-4,
)

# --- Solutions ----------------------------------------------------------------
for n in (100, 1e4):
    phi_c, chi_c = solutions.critical_point(n)
    case("Solutions", f"Critical phi_c, N = {n:g}", 1 / (1 + math.sqrt(n)), phi_c, "Flory (1953), 1/(1+N^1/2)", 1e-12)
    case(
        "Solutions",
        f"Critical chi_c, N = {n:g}",
        0.5 + 1 / math.sqrt(n) + 0.5 / n,
        chi_c,
        "Flory (1953), 1/2 + N^-1/2 + 1/2N",
        1e-12,
    )
for n, chi in [(1, 2.5), (100, 0.03)]:
    # symmetric blend: phi' solves ln((1-phi)/phi) = chi N (1 - 2 phi)
    exact = _bisect(lambda x, n=n, chi=chi: math.log((1 - x) / x) - chi * n * (1 - 2 * x), 1e-12, 0.5 - 1e-12)
    computed = solutions.binodal(n, chi, n)[0]  # general common-tangent solver
    case(
        "Solutions",
        f"Symmetric binodal phi', chi N = {chi * n:g}",
        exact,
        computed,
        "exact, ln((1-phi)/phi) = chi N (1-2phi)",
        1e-6,
    )
case(
    "Solutions",
    "Strong-segregation symmetric binodal phi', chi N = 50",
    math.exp(-50.0),
    solutions.binodal(1000, 0.05, 1000)[0],
    "asymptotic exp(-chi N)",
    1e-6,
)
phi = 1e-5
v_site = 0.1793
case(
    "Solutions",
    "FH osmotic pressure, dilute limit [Pa]",
    K_B * 298.15 * phi / (1000 * v_site * 1e-27),
    solutions.osmotic_pressure_fh(phi, 1000, 0.5, 298.15, v_site),
    "van 't Hoff, Pi = kT phi/(N v)",
    1e-3,
)
case(
    "Solutions",
    "van 't Hoff Pi, 10 g/L of 100 kg/mol [Pa]",
    R_GAS * 298.15 * 10 / 100,
    solutions.virial_osmotic_pressure(10.0, 1e5, 298.15),
    "exact, Pi = cRT/M",
    1e-12,
)
case(
    "Solutions",
    "Theta temperature PS/cyclohexane [degC]",
    34.5,
    solutions.theta_temperature(0.2035, 91.2) - 273.15,
    "Brandrup & Immergut; Fox & Flory (1951)",
    0.01,
)
nb, chi_b = 100, 0.7
lo, hi = solutions.binodal(nb, chi_b)
case(
    "Solutions",
    "Binodal: equal solvent chemical potential",
    solutions.solvent_chemical_potential(hi, nb, chi_b),
    solutions.solvent_chemical_potential(lo, nb, chi_b),
    "common tangent, N = 100, chi = 0.7",
    1e-6,
)

# --- Characterisation ---------------------------------------------------------
case(
    "Characterisation",
    "Flory-Fox [eta], PS 100 kg/mol, R_0 = 26.9 nm [mL/g]",
    2.5e23 * (26.9e-7) ** 3 / 1e5,
    characterization.flory_fox(1e5, 26.9),
    "Flory & Fox (1951), Phi = 2.5e23 /mol",
    1e-12,
)
case("Characterisation", "Debye P(x), x -> 0", 1 - 1e-3 / 3, characterization.debye(1e-3), "Guinier, 1 - x/3", 1e-6)
case("Characterisation", "Debye P(x) x/2, x = 10^4", 1.0, characterization.debye(1e4) * 1e4 / 2, "asymptote 2/x", 1e-3)
case(
    "Characterisation",
    "Kratky plateau (q R_g)^2 P, q R_g = 100",
    2.0,
    scattering.kratky(100.0, 1.0),
    "Gaussian coil, plateau 2",
    1e-3,
)
case(
    "Characterisation",
    "Rod form factor, small qL",
    1 - 0.1**2 / 36,
    scattering.rod_form_factor(0.1, 1.0),
    "Guinier, R_g^2 = L^2/12",
    1e-5,
)
case(
    "Characterisation",
    "Rod form factor asymptote (qL / pi) P(q), qL = 10^4",
    1.0,
    scattering.rod_form_factor(1.0, 1e4) * 1e4 / math.pi,
    "Neugebauer (1943), P -> pi/(qL)",
    1e-3,
)
mw0, rg0, a20 = 1.0e6, 40.0, 4.0e-4
concs = [0.0005, 0.001, 0.0015, 0.002]
angles = [30, 45, 60, 75, 90, 105, 120, 135]
data = [
    [characterization.zimm(c, characterization.scattering_vector(a, 632.8, 1.496), mw0, rg0, a20) for a in angles]
    for c in concs
]
mw, rg, a2 = characterization.fit_zimm(concs, angles, data, 632.8, 1.496)
case("Characterisation", "Zimm round trip M_w [g/mol]", mw0, mw, "synthetic Zimm grid", 1e-9, tier="Tier 2")
case("Characterisation", "Zimm round trip R_g [nm]", rg0, rg, "synthetic Zimm grid", 1e-9, tier="Tier 2")
case("Characterisation", "Zimm round trip A_2 [mol mL/g^2]", a20, a2, "synthetic Zimm grid", 1e-6, tier="Tier 2")
case(
    "Characterisation",
    "Stokes-Einstein R_h [nm]",
    K_B * 298.15 / (6 * math.pi * 0.89e-3 * 2e-11) * 1e9,
    characterization.stokes_einstein_radius(2e-11, 298.15, 0.89e-3),
    "Einstein (1905)",
    1e-12,
)

# --- Rubber -------------------------------------------------------------------
case(
    "Rubber",
    "Affine modulus rho R T / M_x [MPa]",
    970 * R_GAS * 300 / 5.0 / 1e6,
    rubber.modulus_from_mx(0.97, 5000.0, 300.0) / 1e6,
    "James & Guth / Flory (1953)",
    1e-12,
)
case(
    "Rubber",
    "Phantom / affine modulus, f = 4",
    0.5,
    rubber.phantom_modulus(1e26, 300, 4) / rubber.affine_modulus(1e26, 300),
    "James & Guth (1943), 1 - 2/f",
    1e-12,
)
eps = 1e-6
G = 4e5
young = (rubber.uniaxial_stress(1 + eps, G) - rubber.uniaxial_stress(1 - eps, G)) / (2 * eps)
case("Rubber", "Small-strain Young's modulus E / G", 3.0, young / G, "incompressible, E = 3G", 1e-6)
case(
    "Rubber",
    "Finite extensibility -> neo-Hookean (N = 10^6)",
    rubber.uniaxial_stress(2.0, G),
    rubber.finite_extensibility_stress(2.0, G, 1e6),
    "Treloar (1975), N -> infinity",
    1e-4,
)
sw = rubber.equilibrium_swelling(0.4, 100.0, 1e-4)
case(
    "Rubber",
    "Flory-Rehner round trip nu [mol/m3]",
    100.0,
    rubber.crosslink_density_from_swelling(sw.volume_fraction, 0.4, 1e-4),
    "synthetic Flory-Rehner inversion",
    1e-6,
    tier="Tier 2",
)
lams = [1.2, 1.5, 2.0, 2.5]
c1, c2 = rubber.fit_mooney_rivlin(lams, [rubber.mooney_rivlin_stress(x, 1.5e5, 0.5e5) for x in lams])
case("Rubber", "Mooney-Rivlin fit C_1 [Pa]", 1.5e5, c1, "synthetic Mooney-Rivlin grid", 1e-9, tier="Tier 2")
case("Rubber", "Mooney-Rivlin fit C_2 [Pa]", 0.5e5, c2, "synthetic Mooney-Rivlin grid", 1e-9, tier="Tier 2")

# --- Dynamics -----------------------------------------------------------------
zeta, T = 1e-11, 300.0
case(
    "Dynamics",
    "Rouse tau_R(2N) / tau_R(N)",
    4.0,
    dynamics.rouse_time(200, 1, zeta, T) / dynamics.rouse_time(100, 1, zeta, T),
    "Rouse (1953), tau ~ N^2",
    1e-12,
)
tau0 = dynamics.monomer_time(1.0, zeta, T)
case(
    "Dynamics",
    "tau_rep / tau_R at N/N_e = 20",
    60.0,
    dynamics.reptation_time(tau0, 1000, 50) / dynamics.rouse_time(1000, 1, zeta, T),
    "Doi & Edwards (1986), 3 N/N_e",
    1e-12,
)
case(
    "Dynamics",
    "D_rep(2N) / D_rep(N)",
    0.25,
    dynamics.reptation_diffusion(2000, 50, zeta, T) / dynamics.reptation_diffusion(1000, 50, zeta, T),
    "de Gennes (1971), D ~ N^-2",
    1e-12,
)
tau_r, nu_ch = 1e-3, 1e24
eta_num = _log_integral(lambda t: dynamics.rouse_modulus(t, tau_r, nu_ch, T, 2000), 1e-12, 1.0)
case(
    "Dynamics",
    "Rouse viscosity = integral of G(t) [Pa s]",
    eta_num,
    dynamics.rouse_viscosity(nu_ch, T, tau_r),
    "Rouse (1953), (pi^2/12) nu kT tau_R",
    1e-3,
)
eta_rep = _log_integral(lambda t: dynamics.reptation_modulus(t, 1e5, 1.0, 400), 1e-8, 100.0)
case(
    "Dynamics",
    "Doi-Edwards viscosity = integral of G(t) [Pa s]",
    eta_rep,
    dynamics.reptation_viscosity(1e5, 1.0),
    "Doi & Edwards (1986), (pi^2/12) G_N tau_d",
    2e-3,
)
case(
    "Dynamics",
    "Doi-Edwards G(0) / G_N^0",
    1.0,
    dynamics.reptation_modulus(0.0, 1.0, 1.0, 20000),
    "(8/pi^2) sum 1/p^2 (odd p) = 1",
    1e-4,
)
pe_ = POLYMERS["PE"]
case(
    "Dynamics",
    "Plateau modulus PE, 413 K [MPa]",
    2.6,
    dynamics.plateau_modulus(pe_.density, pe_.entanglement_mass, pe_.density_temperature) / 1e6,
    "Fetters et al. (1994) Table",
    0.10,
    tier="Tier 3",
)
pi_ = POLYMERS["PI"]
case(
    "Dynamics",
    "Plateau modulus 1,4-PI, 413 K [MPa]",
    0.35,
    dynamics.plateau_modulus(pi_.density, pi_.entanglement_mass, pi_.density_temperature) / 1e6,
    "Fetters et al. (1994) Table",
    0.10,
    tier="Tier 3",
)
for abbr, g_ref in (("PS", 0.20), ("PDMS", 0.20), ("PB", 1.15)):
    poly = POLYMERS[abbr]
    case(
        "Dynamics",
        f"Plateau modulus {abbr}, 413 K [MPa]",
        g_ref,
        dynamics.plateau_modulus(poly.density, poly.entanglement_mass, poly.density_temperature) / 1e6,
        "Fetters et al. (1994) Table",
        0.10,
        tier="Tier 3",
    )

# --- Viscoelasticity ----------------------------------------------------------
m = Maxwell(G=1e5, tau=0.1)
case("Viscoelasticity", "Maxwell G' = G'' at omega tau = 1 [Pa]", 5e4, m.storage_modulus(10.0), "exact, G/2", 1e-12)
case(
    "Viscoelasticity",
    "Maxwell crossover frequency, tau = 0.25 s [rad/s]",
    4.0,
    GeneralizedMaxwell([1e5], [0.25]).crossover_frequency(),
    "exact, omega_c = 1/tau",
    1e-6,
)
gm = GeneralizedMaxwell([1e5, 1e4], [1.0, 10.0])
case(
    "Viscoelasticity", "Zero-shear viscosity sum G_i tau_i [Pa s]", 2e5, gm.zero_shear_viscosity, "Ferry (1980)", 1e-12
)
ts = [10 ** (k / 8) for k in range(-16, 25)]
fit = viscoelasticity.fit_prony(ts, [gm.relaxation_modulus(t) for t in ts], [1.0, 10.0])
case("Viscoelasticity", "Passive NNLS Prony fit round trip G_1 [Pa]", 1e5, fit.moduli[0], "synthetic Prony grid", 1e-6, tier="Tier 2")
gm_fast = GeneralizedMaxwell([1e5], [1e-4])
case(
    "Viscoelasticity",
    "Mode-windowed Boltzmann startup (t = 1e5 tau_min) [Pa]",
    10.0,
    gm_fast.stress_history([10.0], lambda _t: 1.0)[0],
    "exact steady eta_0 * gdot",
    1e-6,
    tier="Tier 1",
)
rate = 2.0
hist = gm.stress_history([5.0], lambda t: rate)[0]
exact = sum(g * tau * rate * (1 - math.exp(-5.0 / tau)) for g, tau in zip(gm.moduli, gm.times))
case(
    "Viscoelasticity",
    "Boltzmann superposition, start-up stress [Pa]",
    exact,
    hist,
    "exact, sum eta_i gdot (1 - e^-t/tau_i)",
    1e-4,
)

# --- Glass transition ---------------------------------------------------------
case(
    "Glass transition",
    "WLF log10 a_T at T_g + 50 K",
    -17.44 * 50 / (51.6 + 50),
    glass_transition.wlf_log_shift(423.15, 373.15),
    "Williams, Landel & Ferry (1955)",
    1e-12,
)
case(
    "Glass transition",
    "Free-volume fraction at T_g",
    0.025,
    glass_transition.free_volume_fraction_at_tg(),
    "Ferry (1980), f_g = 0.025",
    0.01,
)
case(
    "Glass transition",
    "Free-volume expansion alpha_f [1/K]",
    4.8e-4,
    glass_transition.free_volume_expansion(),
    "Ferry (1980), alpha_f = 4.8e-4",
    0.01,
)
B, T0 = glass_transition.wlf_to_vft(373.15)
case(
    "Glass transition",
    "VFT = WLF viscosity at T_g + 30 K",
    glass_transition.wlf_viscosity(403.15, 373.15),
    glass_transition.vft_viscosity(403.15, 1e12 * math.exp(-B / (373.15 - T0)), B, T0),
    "exact equivalence, T_0 = T_g - C_2",
    1e-9,
)
case(
    "Glass transition",
    "Fox equation, 50/50 PS/PPO-like [K]",
    1 / (0.5 / 373 + 0.5 / 483),
    glass_transition.fox_equation([0.5, 0.5], [373, 483]),
    "Fox (1956)",
    1e-12,
)

# --- Crystallisation ----------------------------------------------------------
av = crystallization.Avrami(k=1e-3, n=3.0)
case(
    "Crystallisation",
    "Avrami half-time, k = 1e-3, n = 3 [s]",
    (math.log(2) / 1e-3) ** (1 / 3),
    av.half_time,
    "Avrami (1939)",
    1e-12,
)
fa = crystallization.fit_avrami([2, 5, 8, 12, 16], [av.fraction(t) for t in (2, 5, 8, 12, 16)])
case("Crystallisation", "Avrami fit round trip n", 3.0, fa.n, "synthetic Avrami isotherm", 1e-9, tier="Tier 2")
tm = crystallization.gibbs_thomson(10.0, 418.7, 0.09, 2.8e8)
case(
    "Crystallisation",
    "Gibbs-Thomson round trip l [nm]",
    10.0,
    crystallization.lamellar_thickness_from_tm(tm, 418.7, 0.09, 2.8e8),
    "synthetic Gibbs-Thomson inversion",
    1e-9,
    tier="Tier 2",
)
tcs = [380.0, 385.0, 390.0, 395.0]
tm0, _gam = crystallization.fit_hoffman_weeks(tcs, [crystallization.hoffman_weeks(t, 418.7) for t in tcs])
case("Crystallisation", "Hoffman-Weeks extrapolated T_m^0 [K]", 418.7, tm0, "synthetic Hoffman-Weeks series", 1e-9, tier="Tier 2")

# --- Blends and block copolymers ---------------------------------------------
case("Blends/copolymers", "Leibler (chi N)_s, f = 1/2", 10.495, blends.leibler_spinodal(0.5), "Leibler (1980)", 1e-4)
case(
    "Blends/copolymers",
    "Leibler peak `q* R_g`, f = 1/2",
    1.946,
    math.sqrt(blends.leibler_peak_position(0.5)),
    "Leibler (1980)",
    1e-3,
)
case(
    "Blends/copolymers",
    "Symmetric blend chi_c N",
    2.0,
    blends.critical_chi(1000, 1000) * 1000,
    "Flory-Huggins",
    1e-12,
)
case(
    "Blends/copolymers",
    "Helfand-Tagami width, chi = 0.04, b = 0.7 nm [nm]",
    2 * 0.7 / math.sqrt(6 * 0.04),
    blends.interfacial_width(0.04, 0.7),
    "Helfand & Tagami (1972)",
    1e-12,
)
case(
    "Blends/copolymers",
    "Broseta finite-chain width w(N)/w_inf, chi N = 4",
    1.0 / math.sqrt(1.0 - 0.5 * math.log(2.0)),
    blends.finite_chain_interfacial_width(0.04, 0.7, 100.0) / blends.interfacial_width(0.04, 0.7),
    "Broseta et al. (1990), Eq. 3.16",
    1e-12,
)

# --- Polyelectrolytes ---------------------------------------------------------
case(
    "Polyelectrolytes",
    "Bjerrum length, water 25 degC [nm]",
    0.71,
    polyelectrolytes.bjerrum_length(298.15),
    "standard value for water, eps_r = 78.4",
    0.01,
)
case(
    "Polyelectrolytes",
    "Debye length, 1 M 1:1 salt [nm]",
    0.304,
    polyelectrolytes.debye_length(1.0),
    "Israelachvili (2011), 0.304/sqrt(I)",
    0.005,
)
case(
    "Polyelectrolytes",
    "Debye length, 1 mM 1:1 salt [nm]",
    9.6,
    polyelectrolytes.debye_length(1e-3),
    "Israelachvili (2011), 9.6 nm",
    0.01,
)
case(
    "Polyelectrolytes",
    "Manning parameter of DNA, A = 0.17 nm",
    4.2,
    polyelectrolytes.manning_parameter(0.17),
    "Manning (1969, 1978), xi = 4.2",
    0.01,
)
case(
    "Polyelectrolytes",
    "Condensed counterion fraction on DNA",
    0.76,
    polyelectrolytes.condensed_fraction(0.17),
    "Manning (1978), 1 - 1/xi = 0.76",
    0.01,
)


def main() -> int:
    tier_counts = {}
    for *_, tier in CASES:
        tier_counts[tier] = tier_counts.get(tier, 0) + 1
    lines = [
        "# Verification Record and Evidentiary Tiers",
        "",
        "**Release 1.0.0 · December 2026** — generated deterministically by `python docs/validate.py`.",
        "",
        "Every check below is stratified by evidentiary tier so mathematical/numerical verification is never conflated with experimental material validation:",
        f"- **Tier 1 — Independent Analytical & Quadrature Verification ({tier_counts.get('Tier 1', 0)} checks):** Closed-form thermodynamic limits, conservation identities, root-finding brackets, and independent quadratures.",
        f"- **Tier 2 — Synthetic Inverse Recovery ({tier_counts.get('Tier 2', 0)} checks):** Forward-generated synthetic observations inverted to recover known generating parameters.",
        f"- **Tier 3 — Tabulated Literature Reference Benchmarks ({tier_counts.get('Tier 3', 0)} checks):** Representative experimental parameters from primary handbooks and papers within experimental scatter.",
        "",
    ]
    failures = 0
    group = None
    for grp, quantity, ref, comp, source, tol, tier in CASES:
        if grp != group:
            lines += [
                "",
                f"## {grp}",
                "",
                "| Quantity | Tier | Reference | polyphys | Error | Tol. | Source | |",
                "|---|---|---:|---:|---:|---:|---|:-:|",
            ]
            group = grp
        err = abs(comp - ref) / abs(ref)
        ok = err <= tol
        failures += not ok
        lines.append(
            f"| {quantity} | {tier} | {ref:.5g} | {comp:.5g} | {err:.2%} | {tol:.1%} | {source} | {'PASS' if ok else 'FAIL'} |"
        )
    lines += ["", f"**{len(CASES) - failures} of {len(CASES)} stratified checks pass.**", ""]
    Path(__file__).with_name("VALIDATION.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"{len(CASES) - failures}/{len(CASES)} checks passed")
    for grp, quantity, ref, comp, _src, tol, _tier in CASES:
        if abs(comp - ref) / abs(ref) > tol:
            print(f"  FAIL {grp}: {quantity}: ref {ref}, got {comp}")
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
