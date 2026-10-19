"""Single-chain force-extension: Langevin function and inverse, Gaussian/FJC/WLC relations and
the low- and high-force limits of the Marko-Siggia interpolation formula."""

import math

import pytest

from polyphys import single_chain as sc
from polyphys.constants import K_B

T = 300.0


@pytest.mark.parametrize("y", [1e-6, 1e-3, 0.05])
def test_langevin_small_argument(y):
    # L(y) = y/3 - y^3/45 + ...
    assert sc.langevin(y) == pytest.approx(y / 3 - y**3 / 45, rel=1e-6)


def test_langevin_values_and_symmetry():
    assert sc.langevin(0.0) == 0.0
    assert sc.langevin(2.0) == pytest.approx(0.5373, abs=5e-5)
    assert sc.langevin(-2.0) == pytest.approx(-sc.langevin(2.0))
    assert sc.langevin(50.0) == pytest.approx(1 - 1 / 50.0)
    assert sc.langevin(1e-3) == pytest.approx(1.0 / math.tanh(1e-3) - 1e3, rel=1e-6)


@pytest.mark.parametrize("y", [0.1, 1.0, 2.0, 5.0, 20.0])
def test_inverse_langevin_round_trip(y):
    assert sc.inverse_langevin(sc.langevin(y)) == pytest.approx(y, rel=1e-8)
    assert sc.inverse_langevin(-sc.langevin(y)) == pytest.approx(-y, rel=1e-8)


def test_inverse_langevin_edge_cases():
    assert sc.inverse_langevin(0.0) == 0.0
    assert sc.inverse_langevin(0.999) > 500
    for bad in (-1.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            sc.inverse_langevin(bad)


@pytest.mark.parametrize("x", [0.05, 0.3, 0.6, 0.9])
def test_cohen_approximation_is_close(x):
    exact = sc.inverse_langevin(x)
    assert sc.inverse_langevin_cohen(x) == pytest.approx(exact, rel=0.06)
    assert sc.inverse_langevin_cohen(0.01) == pytest.approx(0.03, rel=1e-3)
    with pytest.raises(ValueError):
        sc.inverse_langevin_cohen(1.0)


def test_gaussian_force_extension_inverse():
    N, b = 100, 1.0
    f = sc.gaussian_force(10.0, N, b, T)
    assert f == pytest.approx(3 * K_B * T * 10e-9 / (N * (b * 1e-9) ** 2))
    assert sc.gaussian_extension(f, N, b, T) == pytest.approx(10.0)
    assert sc.gaussian_force(0.0, N, b, T) == 0.0


def test_fjc_extension_small_force_is_gaussian():
    N, b = 100, 1.0
    f = 1e-14  # f b / kT ~ 0.0024
    assert sc.fjc_extension(f, N, b, T) == pytest.approx(sc.gaussian_extension(f, N, b, T), rel=1e-5)


def test_fjc_extension_large_force_saturates():
    N, b = 100, 1.0
    assert sc.fjc_extension(1e-9, N, b, T) == pytest.approx(N * b, rel=0.01)
    assert sc.fjc_extension(1e-9, N, b, T) < N * b
    assert sc.fjc_extension(5e-12, N, b, T) == pytest.approx(36.8, abs=0.05)


@pytest.mark.parametrize("x", [1.0, 20.0, 60.0, 95.0])
def test_fjc_force_extension_round_trip(x):
    N, b = 100, 1.0
    f = sc.fjc_force(x, N, b, T)
    assert sc.fjc_extension(f, N, b, T) == pytest.approx(x, rel=1e-6)


def test_fjc_force_errors_and_monotonic():
    N, b = 100, 1.0
    with pytest.raises(ValueError):
        sc.fjc_force(100.0, N, b, T)
    with pytest.raises(ValueError):
        sc.fjc_force(-1.0, N, b, T)
    fs = [sc.fjc_force(x, N, b, T) for x in (10.0, 30.0, 50.0, 70.0, 90.0)]
    assert all(a < c for a, c in zip(fs[:-1], fs[1:]))
    assert sc.fjc_force(0.0, N, b, T) == 0.0


def test_fjc_free_energy_matches_gaussian_at_small_extension():
    N, b = 100, 1.0
    x = 5.0
    w = sc.fjc_free_energy(x, N, b, T)
    gaussian = 1.5 * K_B * T * x**2 / (N * b**2)
    assert w == pytest.approx(gaussian, rel=0.02)
    assert sc.fjc_free_energy(0.0, N, b, T) == 0.0
    assert sc.fjc_free_energy(80.0, N, b, T) > 1.5 * K_B * T * 80.0**2 / (N * b**2)


def test_wlc_force_docstring_and_errors():
    assert sc.wlc_force(0.5, 1.0, 50.0, T) * 1e12 == pytest.approx(0.1035, abs=1e-4)
    assert sc.wlc_force(0.0, 1000.0, 50.0, T) == 0.0
    with pytest.raises(ValueError):
        sc.wlc_force(1.0, 1.0, 50.0, T)
    with pytest.raises(ValueError):
        sc.wlc_force(-0.1, 1.0, 50.0, T)


def test_marko_siggia_low_force_limit():
    L, lp = 1000.0, 50.0
    f = 1e-14
    x = sc.wlc_extension(f, L, lp, T)
    assert x == pytest.approx(sc.wlc_low_force_extension(f, L, lp, T), rel=0.05)
    assert sc.wlc_low_force_extension(f, L, lp, T) == pytest.approx(2 * lp * 1e-9 * L * f / (3 * K_B * T))
    # the WLC spring constant equals the Gaussian one with b = 2 l_p: x = N b^2 f / 3kT with N b = L
    assert sc.wlc_low_force_extension(f, L, lp, T) == pytest.approx(sc.gaussian_extension(f, L / (2 * lp), 2 * lp, T))


def test_marko_siggia_high_force_limit():
    L, lp = 1000.0, 50.0
    f = 1e-10  # 100 pN: 1 - x/L ~ 0.014
    x = sc.wlc_extension(f, L, lp, T)
    assert x == pytest.approx(sc.wlc_high_force_extension(f, L, lp, T), rel=1e-3)
    assert 0.98 * L < x < L


@pytest.mark.parametrize("frac", [0.1, 0.5, 0.9, 0.99])
def test_wlc_force_extension_round_trip(frac):
    L, lp = 340.0, 50.0
    f = sc.wlc_force(frac * L, L, lp, T)
    assert sc.wlc_extension(f, L, lp, T) == pytest.approx(frac * L, rel=1e-8)


def test_wlc_extension_zero_force():
    assert sc.wlc_extension(0.0, 100.0, 50.0, T) == 0.0
    assert sc.wlc_extension(-1.0, 100.0, 50.0, T) == 0.0


def test_dna_stretching_order_of_magnitude():
    # dsDNA at half extension needs ~0.1 pN; the force scale kT/l_p ~ 0.08 pN
    f = sc.wlc_force(0.5 * 1000.0, 1000.0, 50.0, T)
    assert 0.05e-12 < f < 0.2e-12
    assert sc.thermal_force_scale(50.0, T) == pytest.approx(K_B * T / 50e-9)
    assert round(sc.thermal_force_scale(1.0, T) * 1e12, 2) == 4.14


@pytest.mark.parametrize("model", ["gaussian", "fjc", "wlc"])
def test_force_extension_curve_shape(model):
    rows = sc.force_extension_curve(model, 100.0, 1.0, T, n_points=20)
    assert len(rows) == 19
    fracs = [r[0] for r in rows]
    forces = [r[1] for r in rows]
    assert fracs[0] == pytest.approx(0.05) and fracs[-1] == pytest.approx(0.95)
    assert all(a < b for a, b in zip(forces[:-1], forces[1:]))
    assert all(f > 0 for f in forces)


def test_force_extension_curve_models_agree_at_small_extension():
    rows_g = sc.force_extension_curve("gaussian", 100.0, 1.0, T, n_points=100)
    rows_f = sc.force_extension_curve("fjc", 100.0, 1.0, T, n_points=100)
    assert rows_g[0][1] == pytest.approx(rows_f[0][1], rel=1e-3)
    assert rows_f[-1][1] > 10 * rows_g[-1][1]
    with pytest.raises(ValueError):
        sc.force_extension_curve("unknown", 100.0, 1.0, T)
