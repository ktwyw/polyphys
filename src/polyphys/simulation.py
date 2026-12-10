"""Small simulations of single chains (optional; requires numpy).

The rest of polyphys has no dependencies; this module imports numpy only when used.

* :func:`freely_jointed_chain` - random-walk conformations, the simplest ideal chain.
* :func:`worm_like_chain` - a Kratky-Porod chain with persistence length l_p.
* :func:`self_avoiding_walk` - Rosenbluth-weighted self-avoiding walks on a cubic lattice (real chains).
* :func:`rouse_dynamics` - Brownian dynamics of a Rouse chain (bead-spring, no hydrodynamics).
* :func:`sample_statistics` - <R^2>, <R_g^2> and their standard errors from an ensemble.
* :func:`fit_exponent` - the Flory exponent nu from R(N) data.

Lengths are in units of the bond (Kuhn) length unless stated otherwise.

Examples
--------
>>> import numpy as np
>>> rng = np.random.default_rng(1)
>>> conf = freely_jointed_chain(100, rng=rng)
>>> conf.shape
(101, 3)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


def _np():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("polyphys.simulation needs numpy: pip install numpy") from exc
    return np


def _rng(rng=None, seed: int | None = None):
    np = _np()
    if rng is not None:
        return rng
    return np.random.default_rng(seed)


# ---------------------------------------------------------------------------- conformations
def freely_jointed_chain(N: int, b: float = 1.0, rng=None, seed: int | None = None):
    """Coordinates (N+1, 3) of a freely jointed chain of N bonds with random directions on the sphere."""
    np = _np()
    rng = _rng(rng, seed)
    v = rng.normal(size=(N, 3))
    v /= np.linalg.norm(v, axis=1)[:, None]
    coords = np.vstack([np.zeros(3), np.cumsum(v * b, axis=0)])
    return coords


def worm_like_chain(N: int, persistence_length: float, bond_length: float = 1.0, rng=None, seed: int | None = None):
    """Discrete worm-like chain: successive bond angles drawn from the bending energy (kappa/2) theta^2.

    ``persistence_length`` in units of ``bond_length`` sets the bending stiffness kappa = l_p / l, and
    cos(theta) is drawn exactly from P(cos theta) ~ exp(kappa cos theta). The persistence length
    measured from bond correlations, -l / ln<cos theta> with <cos theta> = coth(kappa) - 1/kappa, is
    then kappa - 1/2 + O(1/kappa) bonds (9.49 for kappa = 10): the continuum limit is reached for kappa >> 1.
    """
    np = _np()
    rng = _rng(rng, seed)
    kappa = persistence_length / bond_length  # l_p / l = kappa / kT for the discrete chain (large kappa)
    t = np.array([0.0, 0.0, 1.0])
    coords = [np.zeros(3)]
    for _ in range(N):
        # sample cos(theta) from exp(kappa cos) on [-1, 1] by inverse transform
        u = rng.random()
        if kappa < 1e-6:
            c = 2 * u - 1
        else:
            c = 1.0 + math.log(u + (1 - u) * math.exp(-2 * kappa)) / kappa
        c = min(1.0, max(-1.0, c))
        s = math.sqrt(1 - c * c)
        phi = 2 * math.pi * rng.random()
        # build an orthonormal frame around t
        a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        n1 = np.cross(t, a)
        n1 /= np.linalg.norm(n1)
        n2 = np.cross(t, n1)
        t = c * t + s * (math.cos(phi) * n1 + math.sin(phi) * n2)
        t /= np.linalg.norm(t)
        coords.append(coords[-1] + bond_length * t)
    return np.array(coords)


_LATTICE_MOVES = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))


def self_avoiding_walk(N: int, rng=None, seed: int | None = None, max_attempts: int = 1000):
    """Grow a self-avoiding walk of N steps on the cubic lattice (Rosenbluth growth).

    Returns (coords (N+1, 3), rosenbluth_weight). Dead ends restart the walk; raises after
    ``max_attempts`` failures (N up to a few hundred is fine).
    """
    np = _np()
    rng = _rng(rng, seed)
    for _ in range(max_attempts):
        pos = (0, 0, 0)
        occupied = {pos}
        path = [pos]
        weight = 1.0
        ok = True
        for _step in range(N):
            free = [(pos[0] + dx, pos[1] + dy, pos[2] + dz) for dx, dy, dz in _LATTICE_MOVES]
            free = [p for p in free if p not in occupied]
            if not free:
                ok = False
                break
            weight *= len(free) / 5.0 if len(path) > 1 else len(free) / 6.0
            pos = free[rng.integers(len(free))]
            occupied.add(pos)
            path.append(pos)
        if ok:
            return np.array(path, dtype=float), weight
    raise RuntimeError("Could not grow a self-avoiding walk; reduce N or raise max_attempts.")


def end_to_end_squared(coords) -> float:
    np = _np()
    d = coords[-1] - coords[0]
    return float(np.dot(d, d))


def radius_of_gyration_squared(coords) -> float:
    c = coords - coords.mean(axis=0)
    return float((c**2).sum(axis=1).mean())


@dataclass(frozen=True)
class EnsembleStatistics:
    n_samples: int
    mean_r2: float
    sem_r2: float
    mean_rg2: float
    sem_rg2: float

    @property
    def ratio(self) -> float:
        """<R^2> / <R_g^2> (6 for ideal chains, ~6.3 for swollen chains)."""
        return self.mean_r2 / self.mean_rg2


def sample_statistics(conformations: Sequence, weights: Sequence[float] | None = None) -> EnsembleStatistics:
    """<R^2> and <R_g^2> (optionally Rosenbluth-weighted) with standard errors."""
    np = _np()
    r2 = np.array([end_to_end_squared(c) for c in conformations])
    rg2 = np.array([radius_of_gyration_squared(c) for c in conformations])
    n = len(r2)
    if weights is None:
        sem_r2 = float(r2.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        sem_rg2 = float(rg2.std(ddof=1) / math.sqrt(n)) if n > 1 else math.nan
        return EnsembleStatistics(n, float(r2.mean()), sem_r2, float(rg2.mean()), sem_rg2)
    w = np.asarray(weights, dtype=float)
    if w.shape != (n,) or np.any(w < 0.0) or float(w.sum()) <= 0.0:
        raise ValueError("weights must be non-negative, non-zero in total and match conformations.")
    w = w / w.sum()
    m_r2, m_rg2 = float((w * r2).sum()), float((w * rg2).sum())
    n_eff = 1.0 / float((w**2).sum())
    if n_eff <= 1.0 + 1e-12:
        return EnsembleStatistics(n, m_r2, math.nan, m_rg2, math.nan)
    bessel = n_eff / (n_eff - 1.0)
    s_r2 = math.sqrt(bessel * float(((w**2) * (r2 - m_r2) ** 2).sum()))
    s_rg2 = math.sqrt(bessel * float(((w**2) * (rg2 - m_rg2) ** 2).sum()))
    return EnsembleStatistics(n, m_r2, s_r2, m_rg2, s_rg2)


def fit_exponent(Ns: Sequence[float], sizes: Sequence[float]) -> tuple[float, float]:
    """Fit R = A N^nu on a log-log scale; returns (nu, A)."""
    from ._solvers import linear_fit

    slope, intercept, _ = linear_fit([math.log(n) for n in Ns], [math.log(r) for r in sizes])
    return slope, math.exp(intercept)


# ---------------------------------------------------------------------------- Rouse dynamics
def rouse_dynamics(
    N: int,
    steps: int,
    dt: float = 0.01,
    k_spring: float = 3.0,
    friction: float = 1.0,
    kT: float = 1.0,
    rng=None,
    seed: int | None = None,
    record_every: int = 10,
):
    """Brownian dynamics of a bead-spring (Rouse) chain in reduced units (b = kT = 1).

    Beads obey zeta dr/dt = -k (2 r_i - r_{i-1} - r_{i+1}) + random force. Returns an array
    of shape (n_frames, N, 3) with the trajectory. The Rouse time in these units is
    tau_R = zeta N^2 b^2 / (3 pi^2 kT) = zeta N^2 / (pi^2 k_spring) with b^2 = 3 kT / k_spring.
    """
    np = _np()
    rng = _rng(rng, seed)
    b2 = 3.0 * kT / k_spring
    r = np.cumsum(rng.normal(scale=math.sqrt(b2 / 3.0), size=(N, 3)), axis=0)
    r -= r.mean(axis=0)
    frames = []
    noise_scale = math.sqrt(2.0 * kT * dt / friction)
    for step in range(steps):
        f = np.zeros_like(r)
        f[:-1] += k_spring * (r[1:] - r[:-1])
        f[1:] -= k_spring * (r[1:] - r[:-1])
        r = r + dt / friction * f + noise_scale * rng.normal(size=r.shape)
        if step % record_every == 0:
            frames.append(r.copy())
    return np.array(frames)


def rouse_time_reduced(N: int, k_spring: float = 3.0, friction: float = 1.0, kT: float = 1.0) -> float:
    """tau_R = zeta N^2 b^2 / (3 pi^2 kT) with b^2 = 3 kT / k_spring, in simulation units."""
    b2 = 3.0 * kT / k_spring
    return friction * N**2 * b2 / (3.0 * math.pi**2 * kT)


def centre_of_mass_msd(trajectory):
    """Mean-square displacement of the centre of mass vs. frame index (no averaging over time origins)."""
    com = trajectory.mean(axis=1)
    d = com - com[0]
    return (d**2).sum(axis=1)


def end_to_end_autocorrelation(trajectory, max_lag: int | None = None):
    """Normalised autocorrelation <R(t) . R(0)> / <R^2> of the end-to-end vector vs. lag (frames)."""
    np = _np()
    r = trajectory[:, -1, :] - trajectory[:, 0, :]
    n = len(r)
    max_lag = max_lag or n // 2
    norm = float((r * r).sum(axis=1).mean())
    return np.array([float((r[: n - lag] * r[lag:]).sum(axis=1).mean()) / norm for lag in range(max_lag)])
