"""Polymer dynamics: Rouse and Zimm models of unentangled chains, and reptation of entangled melts.

Rouse model (unentangled melts; monomer friction zeta, no hydrodynamic interaction)
    D_R      = k T / (N zeta)
    tau_R    = zeta N^2 b^2 / (3 pi^2 k T)            longest relaxation time (tau_0 N^2)
    tau_p    = tau_R / p^2                            mode p relaxation time
    G(t)     = (nu_chain k T) sum_p exp(-2 p^2 t / tau_R) ~ t^(-1/2) for tau_0 < t < tau_R
    eta      = (pi^2 / 12) nu_chain k T tau_R  ~ N     (zero-shear viscosity)

Zimm model (dilute solutions; hydrodynamic interaction)
    D_Z      = 0.196 k T / (eta_s R)                  (Kirkwood, theta solvent; R = rms end-to-end)
    tau_Z    = eta_s R^3 / (sqrt(3 pi) k T) ~ 0.325 eta_s R^3 / k T

Reptation (entangled melts; entanglement strand N_e, tube diameter a = b sqrt(N_e))
    tau_e    = tau_0 N_e^2                            entanglement time
    tau_rep  = 3 tau_R N / N_e = 3 tau_0 N^3 / N_e        (Doi-Edwards, pure reptation)
    D_rep    = k T N_e / (3 zeta N^2) ~ N^-2
    G_N^0    = (4/5) rho R T / M_e                    plateau modulus (Fetters / Doi-Edwards convention)
    eta_0    = (pi^2/12) G_N^0 tau_rep ~ N^3          (experiment: N^3.4)

Units: lengths in nm, temperature in K, time in s, viscosity in Pa s, friction in kg/s (N s/m).

Examples
--------
>>> rouse = Rouse(N=100, b=1.0, zeta=1e-11, temperature=300.0)
>>> round(rouse.tau_R * 1e9, 3), round(rouse.D * 1e12, 3)
(815.407, 4.142)
>>> round(zimm_diffusion(30.0, 1.0e-3, 300.0) * 1e12, 2)   # 30 nm coil in a 1 mPa s solvent
27.06
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import K_B, R_GAS
from .polymers import Polymer


# ---------------------------------------------------------------------------- Rouse model
def rouse_diffusion(N: float, zeta: float, temperature: float) -> float:
    """D_R = k T / (N zeta) [m^2/s]."""
    return K_B * temperature / (N * zeta)


def rouse_time(N: float, b: float, zeta: float, temperature: float) -> float:
    """tau_R = zeta N^2 b^2 / (3 pi^2 k T) [s] (b in nm)."""
    return zeta * N**2 * (b * 1e-9) ** 2 / (3.0 * math.pi**2 * K_B * temperature)


def monomer_time(b: float, zeta: float, temperature: float) -> float:
    """tau_0 = zeta b^2 / (3 pi^2 k T) [s]: tau_R = tau_0 N^2."""
    return rouse_time(1.0, b, zeta, temperature)


def rouse_mode_time(p: int, tau_R: float) -> float:
    """tau_p = tau_R / p^2."""
    return tau_R / p**2


def rouse_modulus(t: float, tau_R: float, chain_density: float, temperature: float, N: int = 1000) -> float:
    """Stress relaxation modulus G(t) = nu k T sum_{p=1}^{N} exp(-2 p^2 t / tau_R) [Pa].

    ``chain_density`` nu in chains per m^3. Set N to the number of monomers (modes).
    """
    g = 0.0
    for p in range(1, N + 1):
        term = math.exp(-2.0 * p**2 * t / tau_R)
        g += term
        if term < 1e-12:
            break
    return chain_density * K_B * temperature * g


def rouse_viscosity(chain_density: float, temperature: float, tau_R: float) -> float:
    """eta = (pi^2 / 12) nu k T tau_R [Pa s] (sum of all modes).

    >>> round(rouse_viscosity(1e25, 300.0, 1e-6), 5)
    0.03407
    """
    return math.pi**2 / 12.0 * chain_density * K_B * temperature * tau_R


def rouse_storage_modulus(
    omega: float, tau_R: float, chain_density: float, temperature: float, N: int = 1000
) -> tuple[float, float]:
    """(G', G'') of the Rouse model at angular frequency omega [rad/s]."""
    gp = gpp = 0.0
    for p in range(1, N + 1):
        tp = tau_R / (2.0 * p**2)  # the stress relaxes with tau_p / 2
        x = omega * tp
        gp += x**2 / (1.0 + x**2)
        gpp += x / (1.0 + x**2)
    return chain_density * K_B * temperature * gp, chain_density * K_B * temperature * gpp


def monomer_friction_from_viscosity(solvent_viscosity: float, b: float) -> float:
    """Stokes-like estimate zeta ~ 3 pi eta_s b [kg/s] (b in nm; a bead of diameter b)."""
    return 3.0 * math.pi * solvent_viscosity * b * 1e-9


def monomer_friction_from_melt_viscosity(eta: float, molar_mass: float, polymer: Polymer, temperature: float) -> float:
    """Invert the Rouse viscosity of an unentangled melt for the Kuhn-monomer friction zeta [kg/s].

    eta = (pi^2/12) nu k T tau_R with nu = rho N_A / M and tau_R = zeta N^2 b^2 / (3 pi^2 k T)
    gives zeta = 36 eta M / (rho N_A N^2 b^2).
    """
    from .constants import N_A

    N = polymer.kuhn_segments(molar_mass)
    nu = polymer.density * 1e3 * N_A / (molar_mass * 1e-3)
    return 36.0 * eta / (nu * N**2 * (polymer.kuhn_length * 1e-9) ** 2)


@dataclass(frozen=True)
class Rouse:
    """A Rouse chain of N Kuhn monomers (length b [nm], friction zeta [kg/s]) at temperature T."""

    N: float
    b: float
    zeta: float
    temperature: float

    @property
    def D(self) -> float:
        return rouse_diffusion(self.N, self.zeta, self.temperature)

    @property
    def tau_R(self) -> float:
        return rouse_time(self.N, self.b, self.zeta, self.temperature)

    @property
    def tau_0(self) -> float:
        return monomer_time(self.b, self.zeta, self.temperature)

    def tau_p(self, p: int) -> float:
        return rouse_mode_time(p, self.tau_R)

    def mean_square_displacement(self, t: float) -> float:
        """Continuous three-regime scaling MSD [nm^2]: b^2 (t/tau_0) -> b^2 (t/tau_0)^(1/2) -> N b^2 + 6 D (t - tau_R)."""
        if t < self.tau_0:
            return self.b**2 * (t / self.tau_0)
        if t < self.tau_R:
            return self.b**2 * math.sqrt(t / self.tau_0)
        return self.b**2 * math.sqrt(self.tau_R / self.tau_0) + 6.0 * self.D * (t - self.tau_R) * 1e18

    def monomer_msd_exact(self, t: float) -> float:
        """Continuum Rouse chain-averaged monomer MSD [nm^2]: 6 D_R t + (2 N b^2 / pi^2) sum_{p=1}^{N-1} (1 - exp(-t p^2 / tau_R)) / p^2."""
        if t <= 0.0:
            return 0.0
        n_modes = max(0, int(round(self.N)) - 1)
        s = 0.0
        for p in range(1, n_modes + 1):
            s += -math.expm1(-t * p * p / self.tau_R) / (p * p)
        return 6.0 * self.D * t * 1e18 + (2.0 * self.N * self.b**2 / math.pi**2) * s

    def monomer_msd_discrete(self, t: float) -> float:
        """Exact discrete N-bead Rouse monomer MSD [nm^2] using sine eigenvalues lambda_p = 4 sin^2(p pi / (2 N)).

        Recovers 6 (k_B T / zeta) t at short times and 6 D_R t + 2 R_g^2 = 6 D_R t + (N^2 - 1) b^2 / (3 N) at long times.
        """
        if t <= 0.0:
            return 0.0
        n_beads = max(1, int(round(self.N)))
        if n_beads == 1:
            return 6.0 * self.D * t * 1e18
        rate_base = 3.0 * K_B * self.temperature / (self.zeta * (self.b * 1e-9) ** 2)
        s = 0.0
        for p in range(1, n_beads):
            lam_p = 4.0 * math.sin(p * math.pi / (2.0 * n_beads)) ** 2
            s += -math.expm1(-rate_base * lam_p * t) / lam_p
        return 6.0 * self.D * t * 1e18 + (2.0 * self.b**2 / n_beads) * s

    def relaxation_modulus(self, t: float, chain_density: float) -> float:
        return rouse_modulus(t, self.tau_R, chain_density, self.temperature, max(1, int(round(self.N))))


# ---------------------------------------------------------------------------- Zimm model
def zimm_diffusion(end_to_end: float, solvent_viscosity: float, temperature: float, prefactor: float = 0.196) -> float:
    """D_Z = prefactor k T / (eta_s R) [m^2/s]; 0.196 (Kirkwood, theta) or 0.203 (good solvent). R in nm."""
    return prefactor * K_B * temperature / (solvent_viscosity * end_to_end * 1e-9)


def zimm_time(end_to_end: float, solvent_viscosity: float, temperature: float) -> float:
    """tau_Z = eta_s R^3 / (sqrt(3 pi) k T) [s] (R in nm).

    >>> round(zimm_time(30.0, 1.0e-3, 300.0) * 1e6, 3)   # microseconds
    2.123
    """
    return solvent_viscosity * (end_to_end * 1e-9) ** 3 / (math.sqrt(3.0 * math.pi) * K_B * temperature)


def zimm_mode_time(p: int, tau_Z: float, nu: float = 0.5) -> float:
    """tau_p = tau_Z / p^(3 nu): p^-1.5 (theta), p^-1.76 (good solvent)."""
    return tau_Z / p ** (3.0 * nu)


def zimm_intrinsic_viscosity(end_to_end: float, molar_mass: float, prefactor: float = 0.425) -> float:
    """[eta] = prefactor N_A R^3 / M [mL/g] (Zimm theta-solvent prefactor ~ 0.425, i.e. Flory-Fox Phi).

    >>> round(zimm_intrinsic_viscosity(26.9, 1.0e5), 1)
    49.8
    """
    from .constants import N_A

    return prefactor * N_A * (end_to_end * 1e-7) ** 3 / molar_mass


def diffusion_scaling(N: float, model: str = "zimm", nu: float = 0.588) -> float:
    """Exponent-only scaling: D ~ N^-1 (Rouse), N^-nu (Zimm) or N^-2 (reptation); returns the N dependence."""
    if model == "rouse":
        return N**-1.0
    if model == "zimm":
        return N**-nu
    if model == "reptation":
        return N**-2.0
    raise ValueError("model must be 'rouse', 'zimm' or 'reptation'.")


# ---------------------------------------------------------------------------- reptation
def entanglement_time(tau_0: float, N_e: float) -> float:
    """tau_e = tau_0 N_e^2 [s]."""
    return tau_0 * N_e**2


def reptation_time(tau_0: float, N: float, N_e: float) -> float:
    """tau_rep = 3 tau_0 N^3 / N_e [s] (Doi-Edwards).

    >>> round(reptation_time(1e-10, 1000.0, 50.0), 3)
    0.006
    """
    return 3.0 * tau_0 * N**3 / N_e


def reptation_diffusion(N: float, N_e: float, zeta: float, temperature: float) -> float:
    """D_rep = k T N_e / (3 zeta N^2) [m^2/s]."""
    return K_B * temperature * N_e / (3.0 * zeta * N**2)


def tube_diameter(b: float, N_e: float) -> float:
    """a = b sqrt(N_e) [nm]."""
    return b * math.sqrt(N_e)


ENTANGLEMENT_FACTOR = 0.8
"""Prefactor in G_N^0 = (4/5) rho R T / M_e (Fetters et al. 1994; Rubinstein & Colby).

The 4/5 accounts for the stress lost when the chains retract along their tubes after a step strain
(Doi-Edwards). Ferry's older convention omits it (factor 1), giving M_e values 25 % larger for the
same measured plateau modulus. The M_e values in :mod:`polyphys.polymers` use the 4/5 convention.
"""


def plateau_modulus(density: float, Me: float, temperature: float, factor: float = ENTANGLEMENT_FACTOR) -> float:
    """G_N^0 = (4/5) rho R T / M_e [Pa] (density in g/cm^3, M_e in g/mol); ``factor=1`` gives Ferry's form.

    >>> round(plateau_modulus(0.969, 13300.0, 413.15) / 1e6, 3)   # PS at 140 degC (measured 0.20 MPa)
    0.2
    """
    return factor * density * 1e3 * R_GAS * temperature / (Me * 1e-3)


def entanglement_mass_from_plateau(
    density: float, plateau: float, temperature: float, factor: float = ENTANGLEMENT_FACTOR
) -> float:
    """M_e = (4/5) rho R T / G_N^0 [g/mol] (``factor=1`` for Ferry's convention)."""
    return factor * density * 1e3 * R_GAS * temperature / plateau * 1e3


def reptation_viscosity(plateau: float, tau_rep: float) -> float:
    """eta_0 = (pi^2 / 12) G_N^0 tau_rep [Pa s] (Doi-Edwards)."""
    return math.pi**2 / 12.0 * plateau * tau_rep


def reptation_modulus(t: float, plateau: float, tau_rep: float, n_modes: int = 200) -> float:
    """Doi-Edwards G(t) = G_N^0 (8/pi^2) sum_{p odd} exp(-p^2 t / tau_rep) / p^2 [Pa]."""
    g = 0.0
    for p in range(1, 2 * n_modes, 2):
        g += math.exp(-(p**2) * t / tau_rep) / p**2
    return plateau * 8.0 / math.pi**2 * g


def viscosity_molar_mass_scaling(molar_mass: float, Mc: float, eta_c: float, exponent: float = 3.4) -> float:
    """Empirical melt viscosity: eta ~ M below M_c (~ 2 M_e) and M^3.4 above, continuous at M_c.

    >>> round(viscosity_molar_mass_scaling(2.0e5, 3.0e4, 100.0))
    63283
    """
    if molar_mass <= Mc:
        return eta_c * molar_mass / Mc
    return eta_c * (molar_mass / Mc) ** exponent


def number_of_entanglements(N: float, N_e: float) -> float:
    """Z = N / N_e entanglements per chain."""
    return N / N_e


def tube_length(N: float, N_e: float, b: float) -> float:
    """Primitive-path length <L> = N b / sqrt(N_e) = a Z [nm]."""
    return N * b / math.sqrt(N_e)


def constraint_release_time(tau_rep: float, Z: float) -> float:
    """Rough Rouse-like tube relaxation time by constraint release, tau_rep Z (Graessley 1982 estimate)."""
    return tau_rep * Z


def stokes_einstein_diffusion(radius: float, viscosity: float, temperature: float) -> float:
    """D = k T / (6 pi eta R) [m^2/s] with R in nm."""
    return K_B * temperature / (6.0 * math.pi * viscosity * radius * 1e-9)


@dataclass(frozen=True)
class EntangledMelt:
    """Reptation estimates for ``polymer`` of molar mass M at temperature T with Kuhn friction zeta."""

    polymer: Polymer
    molar_mass: float
    temperature: float
    zeta: float

    @property
    def N(self) -> float:
        return self.polymer.kuhn_segments(self.molar_mass)

    @property
    def N_e(self) -> float:
        if self.polymer.entanglement_segments is None:
            raise ValueError(f"No entanglement data for {self.polymer.abbreviation}.")
        return self.polymer.entanglement_segments

    @property
    def Z(self) -> float:
        return self.N / self.N_e

    @property
    def tau_0(self) -> float:
        return monomer_time(self.polymer.kuhn_length, self.zeta, self.temperature)

    @property
    def tau_e(self) -> float:
        return entanglement_time(self.tau_0, self.N_e)

    @property
    def tau_R(self) -> float:
        return rouse_time(self.N, self.polymer.kuhn_length, self.zeta, self.temperature)

    @property
    def tau_rep(self) -> float:
        return reptation_time(self.tau_0, self.N, self.N_e)

    @property
    def D(self) -> float:
        return reptation_diffusion(self.N, self.N_e, self.zeta, self.temperature)

    @property
    def plateau_modulus(self) -> float:
        if self.polymer.entanglement_mass is None:
            raise ValueError(f"No entanglement data for {self.polymer.abbreviation}.")
        return plateau_modulus(self.polymer.density, self.polymer.entanglement_mass, self.temperature)

    @property
    def viscosity(self) -> float:
        return reptation_viscosity(self.plateau_modulus, self.tau_rep)

    @property
    def is_entangled(self) -> bool:
        return self.Z > 2.0

    def relaxation_modulus(self, t: float) -> float:
        return reptation_modulus(t, self.plateau_modulus, self.tau_rep)

    def summary(self) -> str:
        return (
            f"{self.polymer.abbreviation} M = {self.molar_mass:,.0f} g/mol at {self.temperature:.0f} K: "
            f"N = {self.N:.0f}, N_e = {self.N_e:.0f}, Z = {self.Z:.1f}, "
            f"tau_e = {self.tau_e:.3g} s, tau_R = {self.tau_R:.3g} s, tau_rep = {self.tau_rep:.3g} s, "
            f"G_N = {self.plateau_modulus / 1e6:.3f} MPa, eta_0 = {self.viscosity:.3g} Pa s"
        )
