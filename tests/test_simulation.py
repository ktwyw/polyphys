"""Chain simulations (numpy): freely jointed chains give <R^2> = N b^2 and <R^2>/<R_g^2> ~ 6 within statistical
error, the discrete worm-like chain matches the exact <R^2> of a chain with bond correlation <cos> =
coth(kappa) - 1/kappa, Rosenbluth self-avoiding walks swell with nu > 0.55 (3D value 0.588), and Rouse
Brownian dynamics obeys equipartition (<b^2> = 3kT/k), centre-of-mass diffusion D = kT/(N zeta) and an
end-to-end correlation that decays on the Rouse time. All runs use fixed seeds."""

import math

import pytest

np = pytest.importorskip("numpy")

from polyphys import simulation as sim  # noqa: E402


def test_freely_jointed_chain_geometry():
    conf = sim.freely_jointed_chain(50, b=1.5, seed=1)
    assert conf.shape == (51, 3)
    assert np.allclose(conf[0], 0.0)
    bonds = np.linalg.norm(np.diff(conf, axis=0), axis=1)
    assert np.allclose(bonds, 1.5)


def test_freely_jointed_chain_statistics():
    N, b = 50, 1.5
    rng = np.random.default_rng(2024)
    stats = sim.sample_statistics([sim.freely_jointed_chain(N, b=b, rng=rng) for _ in range(2000)])
    assert stats.n_samples == 2000
    assert abs(stats.mean_r2 - N * b**2) < 4 * stats.sem_r2
    # Debye: <R_g^2> = N b^2 (N + 2) / (6 (N + 1)) for a discrete chain of N bonds
    rg2_exact = b**2 * N * (N + 2) / (6 * (N + 1))
    assert abs(stats.mean_rg2 - rg2_exact) < 4 * stats.sem_rg2
    assert stats.ratio == pytest.approx(6.0, rel=0.08)


def test_same_seed_same_chain():
    a = sim.freely_jointed_chain(20, seed=7)
    b = sim.freely_jointed_chain(20, seed=7)
    assert np.array_equal(a, b)
    assert not np.array_equal(a, sim.freely_jointed_chain(20, seed=8))


def test_worm_like_chain():
    N, kappa = 50, 5.0
    conf = sim.worm_like_chain(N, kappa, seed=3)
    assert conf.shape == (N + 1, 3)
    assert np.allclose(np.linalg.norm(np.diff(conf, axis=0), axis=1), 1.0)
    rng = np.random.default_rng(11)
    stats = sim.sample_statistics([sim.worm_like_chain(N, kappa, rng=rng) for _ in range(400)])
    c = 1 / math.tanh(kappa) - 1 / kappa  # <cos theta> for P(cos) ~ exp(kappa cos)
    r2_exact = N * (1 + c) / (1 - c) - 2 * c * (1 - c**N) / (1 - c) ** 2
    assert abs(stats.mean_r2 - r2_exact) < 4 * stats.sem_r2
    # rod and coil limits
    stiff = sim.worm_like_chain(20, 1e5, seed=1)
    assert sim.end_to_end_squared(stiff) == pytest.approx(400.0, rel=1e-3)
    flexible = sim.sample_statistics([sim.worm_like_chain(30, 0.0, seed=k) for k in range(300)])
    assert abs(flexible.mean_r2 - 30.0) < 4 * flexible.sem_r2


def test_self_avoiding_walk_is_self_avoiding():
    coords, weight = sim.self_avoiding_walk(60, seed=5)
    assert coords.shape == (61, 3)
    assert len({tuple(p) for p in coords.astype(int)}) == 61
    steps = np.abs(np.diff(coords, axis=0)).sum(axis=1)
    assert np.all(steps == 1)  # unit lattice steps
    assert weight > 0


def test_self_avoiding_walk_exponent():
    rng = np.random.default_rng(42)
    Ns = [10, 20, 40, 80]
    sizes = []
    for n in Ns:
        walks = [sim.self_avoiding_walk(n, rng=rng) for _ in range(300)]
        stats = sim.sample_statistics([c for c, _ in walks], [w for _, w in walks])
        sizes.append(math.sqrt(stats.mean_r2))
    nu, prefactor = sim.fit_exponent(Ns, sizes)
    assert 0.55 < nu < 0.65
    assert prefactor > 0


def test_fit_exponent_exact():
    Ns = [10, 100, 1000]
    nu, a = sim.fit_exponent(Ns, [2.0 * n**0.588 for n in Ns])
    assert nu == pytest.approx(0.588)
    assert a == pytest.approx(2.0)


def test_ensemble_helpers():
    rod = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    assert sim.end_to_end_squared(rod) == pytest.approx(4.0)
    assert sim.radius_of_gyration_squared(rod) == pytest.approx(2 / 3)
    stats = sim.sample_statistics([rod, rod], weights=[1.0, 3.0])
    assert stats.mean_r2 == pytest.approx(4.0)
    assert stats.sem_r2 == pytest.approx(0.0)


def test_rouse_dynamics_runs_and_obeys_equipartition():
    N, k = 10, 3.0
    traj = sim.rouse_dynamics(N, 20000, dt=0.01, k_spring=k, seed=3, record_every=10)
    assert traj.shape == (2000, N, 3)
    b2 = float((np.diff(traj, axis=1) ** 2).sum(axis=2).mean())
    assert b2 == pytest.approx(3.0 / k, rel=0.1)  # <b^2> = 3 kT / k (Euler bias ~ dt k / zeta)


@pytest.fixture(scope="module")
def rouse_trajectory():
    """A 10-bead Rouse chain run for ~150 Rouse times (dt = 0.01, a frame every 10 steps)."""
    return sim.rouse_dynamics(10, 50000, dt=0.01, seed=3, record_every=10)


def test_rouse_dynamics_centre_of_mass_diffusion(rouse_trajectory):
    N, dt, every, lag = 10, 0.01, 10, 10
    traj = rouse_trajectory
    com = traj.mean(axis=1)
    d = com[lag::lag] - com[:-lag:lag]  # non-overlapping windows of duration lag * every * dt
    msd = float((d**2).sum(axis=1).mean())
    assert msd == pytest.approx(6 * (1.0 / N) * lag * every * dt, rel=0.2)  # D_cm = kT / (N zeta)
    raw = sim.centre_of_mass_msd(traj)
    assert raw[0] == 0.0 and raw.shape == (len(traj),)


def test_rouse_end_to_end_relaxation(rouse_trajectory):
    N, dt, every = 10, 0.01, 10
    traj = rouse_trajectory
    tau_R = sim.rouse_time_reduced(N)
    assert tau_R == pytest.approx(N**2 / (3 * math.pi**2) * 1.0)
    frames_per_tau = tau_R / (dt * every)
    corr = sim.end_to_end_autocorrelation(traj, max_lag=int(4 * frames_per_tau))
    assert corr[0] == pytest.approx(1.0)
    # the slowest mode carries ~8/pi^2 of <R^2> and decays as exp(-t / tau_R)
    assert 0.2 < corr[int(round(frames_per_tau))] < 0.5
    assert corr[int(3 * frames_per_tau)] < 0.15
