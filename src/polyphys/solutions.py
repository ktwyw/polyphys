"""Polymer solutions: Flory-Huggins theory, osmotic pressure, virial coefficients and semidilute scaling.

Flory-Huggins free energy of mixing per lattice site, in units of k_B T, for a polymer of
N sites in a solvent of 1 site (volume fraction phi of polymer):

    f(phi) = (phi / N) ln phi + (1 - phi) ln(1 - phi) + chi phi (1 - phi)

Derived quantities
    solvent chemical potential  dmu_s/kT = ln(1 - phi) + (1 - 1/N) phi + chi phi^2
    osmotic pressure            Pi = -dmu_s / v_s = (kT / v_s) [-ln(1 - phi) - (1 - 1/N) phi - chi phi^2]
    spinodal                    chi_s(phi) = 1/2 [1/(N phi) + 1/(1 - phi)]
    critical point              phi_c = 1/(1 + sqrt N),  chi_c = 1/2 (1 + 1/sqrt N)^2
    binodal                     common tangent (equal chemical potentials), solved numerically

Dilute solutions obey the virial expansion Pi = R T c (1/M + A_2 c + ...), with
A_2 = (1/2 - chi) v_bar^2 / V_1 in Flory-Huggins theory. Above the overlap concentration
c* the chains interpenetrate; in this *semidilute* regime the correlation length
xi ~ R (phi/phi*)^(-nu/(3 nu - 1)) and the osmotic pressure Pi ~ (kT / b^3) phi^(3 nu /(3 nu - 1))
(des Cloizeaux law, exponent 2.31 in good solvent) are independent of chain length.

Units: concentrations c in kg/m^3 (= g/L = mg/mL), molar masses in g/mol, lengths in nm,
temperature in K, pressures in Pa. Second virial coefficients in mol m^3/kg^2 (numerically
equal to the lab unit mol mL/g^2).

Examples
--------
>>> round(spinodal_chi(0.1, 100), 4)
0.6056
>>> phi_c, chi_c = critical_point(100)
>>> round(phi_c, 4), round(chi_c, 4)
(0.0909, 0.605)
>>> lo, hi = binodal(100, 0.7)
>>> round(lo, 5), round(hi, 4)
(0.0015, 0.3714)
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ._solvers import bisect
from .constants import FLORY_EXPONENT_GOOD, K_B, N_A, R_GAS


# ---------------------------------------------------------------------------- Flory-Huggins (general N_A, N_B)
def free_energy_of_mixing(phi: float, N_A: float, chi: float, N_B: float = 1.0) -> float:
    """Flory-Huggins free energy of mixing per site in units of k_B T (phi = fraction of A)."""
    if not 0.0 < phi < 1.0:
        raise ValueError("phi must lie strictly between 0 and 1.")
    return phi / N_A * math.log(phi) + (1.0 - phi) / N_B * math.log(1.0 - phi) + chi * phi * (1.0 - phi)


def _df(phi: float, N_A: float, chi: float, N_B: float) -> float:
    """First derivative of the free energy per site with respect to phi."""
    return (math.log(phi) + 1.0) / N_A - (math.log(1.0 - phi) + 1.0) / N_B + chi * (1.0 - 2.0 * phi)


def _d2f(phi: float, N_A: float, chi: float, N_B: float) -> float:
    return 1.0 / (N_A * phi) + 1.0 / (N_B * (1.0 - phi)) - 2.0 * chi


def solvent_chemical_potential(phi: float, N: float, chi: float) -> float:
    """Exchange chemical potential of the solvent, (mu_s - mu_s0) / k_B T.

    >>> round(solvent_chemical_potential(0.1, 100, 0.5), 5)
    -0.00136
    """
    return math.log(1.0 - phi) + (1.0 - 1.0 / N) * phi + chi * phi**2


def polymer_chemical_potential(phi: float, N: float, chi: float) -> float:
    """Exchange chemical potential of the polymer per chain, (mu_p - mu_p0) / k_B T."""
    return math.log(phi) + (1.0 - N) * (1.0 - phi) + chi * N * (1.0 - phi) ** 2


def spinodal_chi(phi: float, N_A: float, N_B: float = 1.0) -> float:
    """chi on the spinodal at composition phi."""
    return 0.5 * (1.0 / (N_A * phi) + 1.0 / (N_B * (1.0 - phi)))


def _spinodal_gaps(N_A: float, chi: float, N_B: float = 1.0) -> tuple[float, float] | None:
    """Return (phi_s1, 1 - phi_s2) without catastrophic cancellation near 0, 1 or chi_c."""
    _, chi_c = critical_point(N_A, N_B)
    if chi <= chi_c:
        return None
    chi_minus = 0.5 * (1.0 / math.sqrt(N_A) - 1.0 / math.sqrt(N_B)) ** 2
    sqrt_disc = math.sqrt(max(0.0, 4.0 * (chi - chi_c) * (chi - chi_minus)))
    q_a = 0.5 * (2.0 * chi + 1.0 / N_A - 1.0 / N_B + sqrt_disc)
    q_b = 0.5 * (2.0 * chi + 1.0 / N_B - 1.0 / N_A + sqrt_disc)
    return (1.0 / N_A) / q_a, (1.0 / N_B) / q_b


def spinodal_compositions(N_A: float, chi: float, N_B: float = 1.0) -> tuple[float, float] | None:
    """The two spinodal compositions for a given chi (None below the critical point)."""
    gaps = _spinodal_gaps(N_A, chi, N_B)
    if gaps is None:
        return None
    phi_s1, psi_s2 = gaps
    return phi_s1, 1.0 - psi_s2


def critical_point(N_A: float, N_B: float = 1.0) -> tuple[float, float]:
    """(phi_c, chi_c) of the Flory-Huggins model: phi_c = sqrt(N_B)/(sqrt(N_A)+sqrt(N_B)), chi_c = (1/sqrt(N_A) + 1/sqrt(N_B))^2 / 2."""
    sa, sb = math.sqrt(N_A), math.sqrt(N_B)
    return sb / (sa + sb), 0.5 * (1.0 / sa + 1.0 / sb) ** 2


def binodal(N_A: float, chi: float, N_B: float = 1.0) -> tuple[float, float] | None:
    """Coexisting compositions (phi', phi'') by the common-tangent construction (None if miscible).

    Works for polymer solutions (N_B = 1) and polymer blends (N_A, N_B > 1). Both the dilute branch
    phi' and the upper gap 1 - phi'' are parametrised in log coordinates so strongly segregated
    systems (e.g. chi * N >> 35) never suffer floating-point underflow near 0 or 1.
    """
    if N_A == N_B:
        return binodal_symmetric(N_A, chi)
    if N_B > N_A:
        swapped = binodal(N_B, chi, N_A)
        if swapped is None:
            return None
        lo = max(1.0 - swapped[1], math.nextafter(0.0, 1.0))
        hi = min(1.0 - swapped[0], math.nextafter(1.0, 0.0))
        return lo, hi

    gaps = _spinodal_gaps(N_A, chi, N_B)
    if gaps is None:
        return None
    phi_s1, psi_s2 = gaps
    phi_s2 = 1.0 - psi_s2
    if phi_s2 - phi_s1 < 1e-5 * min(phi_s1, psi_s2):
        # Within a tiny relative fraction of the critical point, common-tangent equations become
        # numerically ill-conditioned. Use the Landau expansion: the binodal is sqrt(3) times wider
        # than the spinodal about phi_c, while remaining strictly inside (0, 1).
        mid, half = 0.5 * (phi_s1 + phi_s2), 0.5 * (phi_s2 - phi_s1)
        return mid - math.sqrt(3.0) * half, mid + math.sqrt(3.0) * half

    # Parametrise the dilute branch by u = ln(phi') < 0 and the concentrated branch by v = ln(1 - phi'') < 0
    # so neither branch hits the 1.0 - 1e-16 IEEE-754 precision wall at strong segregation.
    def df_log(u: float) -> float:
        phi = math.exp(u)
        return (u + 1.0) / N_A - (math.log1p(-phi) + 1.0) / N_B + chi * (1.0 - 2.0 * phi)

    def df_upper(v: float) -> float:
        psi = math.exp(v)
        return (math.log1p(-psi) + 1.0) / N_A - (v + 1.0) / N_B + chi * (2.0 * psi - 1.0)

    def intercept_lower(u: float) -> float:
        phi = math.exp(u)
        return math.log1p(-phi) / N_B + phi * (1.0 / N_B - 1.0 / N_A) + chi * phi * phi

    def intercept_upper(v: float) -> float:
        phi = -math.expm1(v)
        return v / N_B + phi * (1.0 / N_B - 1.0 / N_A) + chi * phi * phi

    v_s2 = math.log(psi_s2)

    def upper_v(slope: float) -> float:
        v_floor = min(v_s2 - 1.0, -1.0)
        while df_upper(v_floor) < slope:
            v_floor *= 2.0
            if v_floor < -1e12:
                raise RuntimeError("Could not bracket the concentrated binodal branch.")
        return bisect(lambda v: df_upper(v) - slope, v_floor, v_s2)

    def residual(u: float) -> float:
        return intercept_upper(upper_v(df_log(u))) - intercept_lower(u)

    target_lo = df_upper(v_s2)  # smallest slope reachable on the concentrated branch
    u_hi = math.log(phi_s1)
    u_floor = min(u_hi - 1.0, -1.0)
    while df_log(u_floor) > target_lo:  # df_log ~ u / N_A at very negative u: widen until bracketed
        u_floor *= 2.0
        if u_floor < -1e12:
            raise RuntimeError("Could not bracket the binodal.")
    # u_min: the dilute composition whose slope equals that of the upper spinodal point
    u_min = bisect(lambda u: df_log(u) - target_lo, u_floor, u_hi)
    eps_lo, eps_hi = 1e-9 * max(1.0, abs(u_min)), 1e-12
    r_lo, r_hi = residual(u_min + eps_lo), residual(u_hi - eps_hi)
    if r_lo * r_hi > 0:  # scan for a sign change (rare, badly conditioned cases)
        prev_u, prev_r = u_min + eps_lo, r_lo
        for k in range(1, 200):
            u = u_min + (u_hi - u_min) * k / 200
            r = residual(u)
            if prev_r * r <= 0:
                u_min, u_hi = prev_u, u
                eps_lo = eps_hi = 0.0
                break
            prev_u, prev_r = u, r
        else:
            raise RuntimeError("Could not bracket the binodal.")
    u = bisect(residual, u_min + eps_lo, u_hi - eps_hi)
    v = upper_v(df_log(u))
    return math.exp(u), -math.expm1(v)


def binodal_symmetric(N: float, chi: float) -> tuple[float, float] | None:
    """Exact binodal of a symmetric blend (N_A = N_B = N): chi N = ln(phi/(1-phi)) / (2 phi - 1).

    Solved in v = ln(1 - phi'') so arbitrarily strong segregation (chi * N >> 35) is handled cleanly.

    >>> round(binodal_symmetric(100, 0.025)[1], 4)
    0.8552
    """
    chi_n = chi * N
    if chi_n <= 2.0:
        return None
    if chi_n - 2.0 < 1e-8:
        delta = math.sqrt(0.75 * (chi_n - 2.0))
        return 0.5 - delta, 0.5 + delta

    def eq(v: float) -> float:
        psi = math.exp(v)
        return (math.log1p(-psi) - v) / (1.0 - 2.0 * psi) - chi_n

    psi_s2 = 1.0 / (chi_n * (1.0 + math.sqrt(1.0 - 2.0 / chi_n)))
    v_hi = math.log(psi_s2)
    v_lo = min(-chi_n - 2.0, v_hi - 1.0)
    while eq(v_lo) < 0.0:
        v_lo *= 2.0
    v = bisect(eq, v_lo, v_hi)
    return math.exp(v), -math.expm1(v)


@dataclass(frozen=True)
class FloryHuggins:
    """Flory-Huggins polymer solution (N sites per chain, interaction parameter chi)."""

    N: float
    chi: float

    def free_energy(self, phi: float) -> float:
        return free_energy_of_mixing(phi, self.N, self.chi)

    def solvent_chemical_potential(self, phi: float) -> float:
        return solvent_chemical_potential(phi, self.N, self.chi)

    def osmotic_pressure(self, phi: float, temperature: float, site_volume: float) -> float:
        """Pi = -(mu_s - mu_s0) / v_s [Pa] with the lattice-site (solvent) volume in nm^3."""
        return osmotic_pressure_fh(phi, self.N, self.chi, temperature, site_volume)

    @property
    def critical_point(self) -> tuple[float, float]:
        return critical_point(self.N)

    @property
    def is_miscible(self) -> bool:
        return self.chi <= self.critical_point[1]

    def spinodal(self) -> tuple[float, float] | None:
        return spinodal_compositions(self.N, self.chi)

    def binodal(self) -> tuple[float, float] | None:
        return binodal(self.N, self.chi)

    def phase_fractions(self, phi_overall: float) -> tuple[float, float, float, float] | None:
        """Lever rule: (phi', phi'', fraction of dilute phase, fraction of concentrated phase)."""
        b = self.binodal()
        if b is None or not b[0] < phi_overall < b[1]:
            return None
        lo, hi = b
        w_hi = (phi_overall - lo) / (hi - lo)
        return lo, hi, 1.0 - w_hi, w_hi


def osmotic_pressure_fh(phi: float, N: float, chi: float, temperature: float, site_volume: float) -> float:
    """Flory-Huggins osmotic pressure [Pa]; ``site_volume`` is the solvent molecule volume in nm^3."""
    return -solvent_chemical_potential(phi, N, chi) * K_B * temperature / (site_volume * 1e-27)


def site_volume_from_molar_volume(molar_volume: float) -> float:
    """Lattice-site volume [nm^3] from a solvent molar volume [cm^3/mol].

    >>> round(site_volume_from_molar_volume(108.0), 4)   # cyclohexane
    0.1793
    """
    return molar_volume / N_A * 1e21


# ---------------------------------------------------------------------------- virial expansion
def virial_osmotic_pressure(c: float, molar_mass: float, temperature: float, A2: float = 0.0, A3: float = 0.0) -> float:
    """Pi = R T c (1/M + A_2 c + A_3 c^2) [Pa]; c in kg/m^3, M in g/mol, A_2 in mol m^3/kg^2.

    >>> round(virial_osmotic_pressure(10.0, 1.0e5, 298.15), 2)   # ideal, 10 g/L of 100 kg/mol
    247.9
    """
    m_kg = molar_mass * 1e-3
    return R_GAS * temperature * c * (1.0 / m_kg + A2 * c + A3 * c**2)


def reduced_osmotic_pressure(c: float, molar_mass: float, temperature: float, A2: float = 0.0) -> float:
    """Pi / (R T c) = 1/M + A_2 c [mol/kg] (the quantity plotted in osmometry)."""
    return 1.0 / (molar_mass * 1e-3) + A2 * c


def second_virial_fh(chi: float, specific_volume: float, solvent_molar_volume: float) -> float:
    """A_2 = (1/2 - chi) v_bar^2 / V_1 [mol m^3/kg^2].

    ``specific_volume`` of the polymer in m^3/kg (1/density), ``solvent_molar_volume`` in m^3/mol.

    >>> round(second_virial_fh(0.44, 1 / 1050.0, 106.3e-6) * 1e4, 3)   # PS in toluene ~ 5e-4
    5.12
    """
    return (0.5 - chi) * specific_volume**2 / solvent_molar_volume


def second_virial_from_excluded_volume(v: float, kuhn_mass: float) -> float:
    """Mean-field A_2 = N_A v / (2 M_K^2) from the Kuhn-monomer excluded volume v [nm^3], M_K [g/mol]."""
    return N_A * v * 1e-27 / (2.0 * (kuhn_mass * 1e-3) ** 2)


def fit_virial(concentrations: list[float], pressures: list[float], temperature: float) -> tuple[float, float]:
    """Fit Pi/(R T c) = 1/M + A_2 c; returns (M [g/mol], A_2 [mol m^3/kg^2])."""
    from ._solvers import linear_fit

    y = [p / (R_GAS * temperature * c) for c, p in zip(concentrations, pressures)]
    slope, intercept, _ = linear_fit(concentrations, y)
    if intercept <= 0:
        raise ValueError("Fit gives a non-positive intercept; check the data.")
    return 1e3 / intercept, slope


# ---------------------------------------------------------------------------- overlap and semidilute scaling
def overlap_concentration(molar_mass: float, radius_of_gyration: float) -> float:
    """c* = 3 M / (4 pi N_A R_g^3) [kg/m^3], one chain per sphere of radius R_g (R_g in nm).

    >>> round(overlap_concentration(1.0e5, 10.0), 2)
    39.64
    """
    return 3.0 * molar_mass * 1e-3 / (4.0 * math.pi * N_A * (radius_of_gyration * 1e-9) ** 3)


def overlap_volume_fraction(N: float, b: float, radius: float) -> float:
    """phi* = N b^3 / R^3 (monomer volume b^3)."""
    return N * b**3 / radius**3


def overlap_volume_fraction_scaling(N: float, nu: float = FLORY_EXPONENT_GOOD) -> float:
    """phi* ~ N^(1 - 3 nu): 0.0 ... N^-0.76 in good solvent, N^-1/2 in theta solvent."""
    return N ** (1.0 - 3.0 * nu)


def concentration_regime(c: float, c_star: float, c_double_star: float | None = None) -> str:
    """'dilute', 'semidilute' or 'concentrated' (c** marks the end of semidilute scaling)."""
    if c < c_star:
        return "dilute"
    if c_double_star is not None and c > c_double_star:
        return "concentrated"
    return "semidilute"


def correlation_length(phi: float, phi_star: float, radius: float, nu: float = FLORY_EXPONENT_GOOD) -> float:
    """Semidilute correlation length xi = R (phi / phi*)^(-nu/(3 nu - 1)) [nm].

    >>> round(correlation_length(0.1, 0.01, 20.0), 2)   # good solvent: exponent -0.77
    3.4
    """
    if phi <= phi_star:
        return radius
    return radius * (phi / phi_star) ** (-nu / (3.0 * nu - 1.0))


def monomers_per_blob(phi: float, phi_star: float, N: float, nu: float = FLORY_EXPONENT_GOOD) -> float:
    """g = N (phi / phi*)^(-1/(3 nu - 1)) monomers per correlation blob."""
    if phi <= phi_star:
        return N
    return N * (phi / phi_star) ** (-1.0 / (3.0 * nu - 1.0))


def semidilute_chain_size(phi: float, phi_star: float, radius: float, nu: float = FLORY_EXPONENT_GOOD) -> float:
    """Chain size in a semidilute solution, R(phi) = R (phi/phi*)^(-(2nu-1)/(2(3nu-1))) [nm].

    Chains shrink from the swollen size at c* to the ideal size in the melt (exponent -0.12).
    """
    if phi <= phi_star:
        return radius
    return radius * (phi / phi_star) ** (-(2.0 * nu - 1.0) / (2.0 * (3.0 * nu - 1.0)))


def semidilute_osmotic_pressure(
    phi: float, b: float, temperature: float, nu: float = FLORY_EXPONENT_GOOD, prefactor: float = 1.0
) -> float:
    """Scaling osmotic pressure Pi ~ (k T / b^3) phi^(3 nu / (3 nu - 1)) [Pa] (des Cloizeaux).

    Independent of N: the solution behaves as a melt of correlation blobs with k T per blob.
    """
    return prefactor * K_B * temperature / (b * 1e-9) ** 3 * phi ** (3.0 * nu / (3.0 * nu - 1.0))


def osmotic_pressure_exponent(nu: float = FLORY_EXPONENT_GOOD) -> float:
    """3 nu / (3 nu - 1): 2.31 in good solvent, 3 in theta solvent.

    >>> round(osmotic_pressure_exponent(), 2)
    2.31
    """
    return 3.0 * nu / (3.0 * nu - 1.0)


def volume_fraction(c: float, polymer_density: float) -> float:
    """Volume fraction phi = c / rho with c in kg/m^3 and polymer density in g/cm^3."""
    return c / (polymer_density * 1000.0)


def mass_concentration(phi: float, polymer_density: float) -> float:
    """c = phi rho [kg/m^3] with density in g/cm^3."""
    return phi * polymer_density * 1000.0


def theta_temperature(A: float, B: float) -> float:
    """Theta temperature of chi(T) = A + B/T, where chi = 1/2 [K].

    UCST systems have A < 1/2 and B > 0; LCST systems have A > 1/2 and B < 0.

    >>> round(theta_temperature(0.2035, 91.2), 1), round(theta_temperature(0.9, -120.0), 1)
    (307.6, 300.0)
    """
    if A == 0.5:
        raise ValueError("chi = 1/2 is never reached when A = 1/2 (unless B = 0).")
    theta = B / (0.5 - A)
    if theta <= 0.0:
        raise ValueError("chi(T) = A + B/T never equals 1/2 at a positive temperature.")
    return theta
