"""Linear viscoelasticity: spring-dashpot models, dynamic moduli, Boltzmann superposition and
time-temperature superposition.

Maxwell element (spring G in series with dashpot eta, tau = eta / G)
    G(t)   = G exp(-t / tau)
    G'(w)  = G w^2 tau^2 / (1 + w^2 tau^2),   G''(w) = G w tau / (1 + w^2 tau^2)
    J(t)   = 1/G + t/eta                                 (creep)

Kelvin-Voigt element (spring and dashpot in parallel)
    J(t)   = (1/G)(1 - exp(-t / tau))                    (retarded creep)

Generalised Maxwell model (Prony series): G(t) = G_e + sum_i G_i exp(-t / tau_i)
    eta_0  = sum_i G_i tau_i,     J_e^0 = sum_i G_i tau_i^2 / eta_0^2

Boltzmann superposition: sigma(t) = integral_0^t G(t - t') (d gamma / d t') dt'

Time-temperature superposition: a_T from WLF (see :mod:`glass_transition`) or Arrhenius.

Units: moduli in Pa, times in s, frequencies in rad/s, viscosities in Pa s.

Examples
--------
>>> m = Maxwell(G=1e5, tau=0.1)
>>> round(m.storage_modulus(10.0)), round(m.loss_modulus(10.0))
(50000, 50000)
>>> gm = GeneralizedMaxwell([1e5, 1e4], [1.0, 10.0])
>>> round(gm.zero_shear_viscosity), round(gm.terminal_time, 3)
(200000, 5.5)
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ._solvers import bisect, integrate


@dataclass(frozen=True)
class Maxwell:
    """Single Maxwell element with modulus G [Pa] and relaxation time tau [s]."""

    G: float
    tau: float

    @property
    def viscosity(self) -> float:
        return self.G * self.tau

    def relaxation_modulus(self, t: float) -> float:
        return self.G * math.exp(-t / self.tau)

    def storage_modulus(self, omega: float) -> float:
        x = omega * self.tau
        return self.G * x**2 / (1.0 + x**2)

    def loss_modulus(self, omega: float) -> float:
        x = omega * self.tau
        return self.G * x / (1.0 + x**2)

    def tan_delta(self, omega: float) -> float:
        return math.inf if omega == 0.0 else 1.0 / (omega * self.tau)

    def creep_compliance(self, t: float) -> float:
        return 1.0 / self.G + t / self.viscosity

    def stress_relaxation(self, t: float, strain: float) -> float:
        """Stress after a step strain."""
        return strain * self.relaxation_modulus(t)

    def constant_rate_stress(self, t: float, strain_rate: float) -> float:
        """Stress growth at constant strain rate: eta gdot (1 - exp(-t/tau))."""
        return self.viscosity * strain_rate * (1.0 - math.exp(-t / self.tau))


@dataclass(frozen=True)
class KelvinVoigt:
    """Kelvin-Voigt element: spring G [Pa] parallel to dashpot eta [Pa s]."""

    G: float
    eta: float

    @property
    def retardation_time(self) -> float:
        return self.eta / self.G

    def creep_compliance(self, t: float) -> float:
        return (1.0 - math.exp(-t / self.retardation_time)) / self.G

    def creep_recovery(self, t: float, t_unload: float, stress: float) -> float:
        """Strain during creep (t < t_unload) and recovery (t >= t_unload) under a constant stress."""
        if t < t_unload:
            return stress * self.creep_compliance(t)
        return stress * self.creep_compliance(t_unload) * math.exp(-(t - t_unload) / self.retardation_time)

    def storage_modulus(self, omega: float) -> float:
        return self.G

    def loss_modulus(self, omega: float) -> float:
        return self.eta * omega


@dataclass(frozen=True)
class StandardLinearSolid:
    """Zener model: spring G_e parallel to a Maxwell element (G_1, tau)."""

    G_e: float
    G_1: float
    tau: float

    def relaxation_modulus(self, t: float) -> float:
        return self.G_e + self.G_1 * math.exp(-t / self.tau)

    def storage_modulus(self, omega: float) -> float:
        return self.G_e + Maxwell(self.G_1, self.tau).storage_modulus(omega)

    def loss_modulus(self, omega: float) -> float:
        return Maxwell(self.G_1, self.tau).loss_modulus(omega)

    def tan_delta(self, omega: float) -> float:
        sm = self.storage_modulus(omega)
        if sm == 0.0:
            return math.inf
        return self.loss_modulus(omega) / sm

    @property
    def retardation_time(self) -> float:
        """Creep retardation time tau (G_e + G_1) / G_e > tau (infinite when G_e = 0)."""
        if self.G_e == 0.0:
            return math.inf
        return self.tau * (self.G_e + self.G_1) / self.G_e

    def creep_compliance(self, t: float) -> float:
        if self.G_e == 0.0:
            return Maxwell(self.G_1, self.tau).creep_compliance(t)
        g_inf = self.G_e
        g0 = self.G_e + self.G_1
        return 1.0 / g_inf - (1.0 / g_inf - 1.0 / g0) * math.exp(-t / self.retardation_time)

    def loss_peak_frequency(self) -> float:
        """Frequency of the tan(delta) maximum, sqrt(G_e / (G_e + G_1)) / tau = 1 / sqrt(tau tau_ret).

        tan(delta) = G_1 x / (G_e + (G_e + G_1) x^2) with x = omega tau peaks at x^2 = G_e / (G_e + G_1),
        the geometric mean of the relaxation (1/tau) and retardation (1/tau_ret) rates.
        """
        return math.sqrt(self.G_e / (self.G_e + self.G_1)) / self.tau


@dataclass(frozen=True)
class GeneralizedMaxwell:
    """Prony series G(t) = G_e + sum G_i exp(-t / tau_i)."""

    moduli: tuple[float, ...]
    times: tuple[float, ...]
    G_e: float = 0.0

    def __init__(self, moduli: Sequence[float], times: Sequence[float], G_e: float = 0.0):
        if len(moduli) != len(times) or not moduli:
            raise ValueError("moduli and times must have the same non-zero length.")
        if any(t <= 0 for t in times):
            raise ValueError("relaxation times must be positive.")
        object.__setattr__(self, "moduli", tuple(float(g) for g in moduli))
        object.__setattr__(self, "times", tuple(float(t) for t in times))
        object.__setattr__(self, "G_e", float(G_e))

    def relaxation_modulus(self, t: float) -> float:
        return self.G_e + sum(g * math.exp(-t / tau) for g, tau in zip(self.moduli, self.times))

    def storage_modulus(self, omega: float) -> float:
        return self.G_e + sum(Maxwell(g, tau).storage_modulus(omega) for g, tau in zip(self.moduli, self.times))

    def loss_modulus(self, omega: float) -> float:
        return sum(Maxwell(g, tau).loss_modulus(omega) for g, tau in zip(self.moduli, self.times))

    def tan_delta(self, omega: float) -> float:
        sm = self.storage_modulus(omega)
        if sm == 0.0:
            return math.inf
        return self.loss_modulus(omega) / sm

    def complex_viscosity(self, omega: float) -> float:
        """|eta*| = sqrt(G'^2 + G''^2) / |omega| [Pa s] (equals zero_shear_viscosity at omega = 0)."""
        w = abs(omega)
        if w == 0.0:
            return self.zero_shear_viscosity
        return math.hypot(self.storage_modulus(w), self.loss_modulus(w)) / w

    @property
    def zero_shear_viscosity(self) -> float:
        """eta_0 = sum G_i tau_i (infinite if G_e > 0)."""
        return math.inf if self.G_e > 0 else sum(g * t for g, t in zip(self.moduli, self.times))

    @property
    def steady_state_compliance(self) -> float:
        """J_e^0 = sum G_i tau_i^2 / eta_0^2 for liquids (G_e = 0), or 1 / G_e for solids (G_e > 0) [1/Pa]."""
        if self.G_e > 0:
            return 1.0 / self.G_e
        eta0 = self.zero_shear_viscosity
        if eta0 <= 0.0:
            raise ValueError("steady_state_compliance is undefined when all Prony moduli and G_e are zero.")
        return sum(g * t**2 for g, t in zip(self.moduli, self.times)) / eta0**2

    @property
    def terminal_time(self) -> float:
        """Weight-average relaxation time tau_w = sum G_i tau_i^2 / sum G_i tau_i (= eta_0 J_e^0 when G_e = 0)."""
        denom = sum(g * t for g, t in zip(self.moduli, self.times))
        if denom <= 0.0:
            raise ValueError("terminal_time is undefined when all Prony mode moduli are zero.")
        return sum(g * t**2 for g, t in zip(self.moduli, self.times)) / denom

    @property
    def instantaneous_modulus(self) -> float:
        return self.G_e + sum(self.moduli)

    def crossover_frequency(self) -> float | None:
        """Lowest omega where G' = G'' (None if they never cross in 1e-6 .. 1e6 rad/s)."""
        f = lambda w: self.storage_modulus(w) - self.loss_modulus(w)  # noqa: E731
        grid = [10 ** (k / 10.0) for k in range(-60, 61)]
        for lo, hi in zip(grid[:-1], grid[1:]):
            f_lo, f_hi = f(lo), f(hi)
            if abs(f_lo) <= 1e-12 * self.instantaneous_modulus:  # a grid point sits on the crossover
                return lo
            if f_lo * f_hi < 0:
                return bisect(f, lo, hi)
        return None

    def stress_history(self, times: Sequence[float], strain_rate: Callable[[float], float]) -> list[float]:
        """Boltzmann superposition for an arbitrary strain-rate history, integrated mode-by-mode via Simpson's rule.

        Each Prony mode ``(G_i, tau_i)`` is integrated across its active memory window
        ``[max(0, t - 36 tau_i), t]`` with at least 40 intervals per ``tau_i``, avoiding short-mode
        aliasing even when ``t >> tau_min`` spans many decades.
        """
        out = []
        for t in times:
            if t <= 0.0:
                out.append(0.0)
                continue
            total = 0.0
            if self.G_e > 0.0:
                total += self.G_e * integrate(strain_rate, 0.0, t, n=400)
            for g_i, tau_i in zip(self.moduli, self.times):
                if g_i == 0.0:
                    continue
                a_i = max(0.0, t - 36.0 * tau_i)
                span_tau = (t - a_i) / tau_i
                n_i = max(200, 2 * int(math.ceil(20.0 * span_tau)))
                total += g_i * integrate(
                    lambda tp, t_now=t, tau=tau_i: math.exp(-(t_now - tp) / tau) * strain_rate(tp),
                    a_i,
                    t,
                    n=n_i,
                )
            out.append(total)
        return out


def fit_prony(
    times: Sequence[float],
    moduli: Sequence[float],
    relaxation_times: Sequence[float],
    G_e: float = 0.0,
    *,
    l2_penalty: float = 0.0,
) -> GeneralizedMaxwell:
    """Constrained non-negative least-squares (Lawson-Hanson NNLS) Prony fit of G(t) on a fixed tau grid.

    Enforces thermodynamic passivity ``G_i >= 0`` directly via active-set Householder QR rather than
    post-hoc clipping of unconstrained normal-equation solutions.
    """
    from ._solvers import nnls

    rows = [[math.exp(-t / tau) for tau in relaxation_times] for t in times]
    rhs = [g - G_e for g in moduli]
    coeffs = nnls(rows, rhs, l2_penalty=l2_penalty)
    return GeneralizedMaxwell(coeffs, list(relaxation_times), G_e)


def relaxation_spectrum_approx(gm: GeneralizedMaxwell, tau: float) -> float:
    """Continuous spectrum H(tau) approximated by G_i / ln(tau_{i+1}/tau_i) at the nearest mode."""
    i = min(range(len(gm.times)), key=lambda k: abs(math.log(gm.times[k] / tau)))
    if len(gm.times) < 2:
        return gm.moduli[0]
    j = i + 1 if i + 1 < len(gm.times) else i - 1
    return gm.moduli[i] / abs(math.log(gm.times[j] / gm.times[i]))


# ---------------------------------------------------------------------------- shift factors
def arrhenius_shift(temperature: float, reference: float, activation_energy: float) -> float:
    """a_T = exp[(E_a / R)(1/T - 1/T_ref)] with E_a in J/mol.

    >>> round(arrhenius_shift(320.0, 300.0, 50e3), 4)
    0.2857
    """
    from .constants import R_GAS

    return math.exp(activation_energy / R_GAS * (1.0 / temperature - 1.0 / reference))


def wlf_shift(temperature: float, reference: float, C1: float = 17.44, C2: float = 51.6) -> float:
    """WLF shift factor log10 a_T = -C_1 (T - T_ref) / (C_2 + T - T_ref). Defaults: universal constants with T_ref = T_g.

    >>> round(math.log10(wlf_shift(423.15, 373.15)), 2)   # PS 50 K above Tg
    -8.58
    """
    dt = temperature - reference
    if C2 + dt <= 0:
        raise ValueError("Temperature is below the WLF divergence T_ref - C2.")
    return 10 ** (-C1 * dt / (C2 + dt))


def shift_curve(
    frequencies: Sequence[float], values: Sequence[float], a_T: float, b_T: float = 1.0
) -> list[tuple[float, float]]:
    """Shift an isotherm onto a master curve: (omega a_T, G b_T)."""
    return [(w * a_T, g * b_T) for w, g in zip(frequencies, values)]


def vertical_shift(temperature: float, reference: float, density: float, density_ref: float) -> float:
    """b_T = rho_ref T_ref / (rho T) (modulus scaling for entropic elasticity)."""
    return density_ref * reference / (density * temperature)


def cox_merz_viscosity(gm: GeneralizedMaxwell, shear_rate: float) -> float:
    """Cox-Merz rule: eta(gamma_dot) ~ |eta*(omega = gamma_dot)|."""
    return gm.complex_viscosity(shear_rate)


def deborah_number(relaxation_time: float, process_time: float) -> float:
    """De = tau / t_process; De << 1 liquid-like, De >> 1 solid-like."""
    return relaxation_time / process_time


def weissenberg_number(relaxation_time: float, strain_rate: float) -> float:
    """Wi = tau gamma_dot; nonlinear effects appear for Wi > 1."""
    return relaxation_time * strain_rate
