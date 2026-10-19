"""Molar-mass averages and model distributions, checked against the exact closed-form moments.

Flory: X_n = 1/(1-p), X_w = (1+p)/(1-p), D = 1+p. Poisson: X_n = nu+1, D = 1 + nu/(nu+1)^2.
Schulz-Zimm: D = 1 + 1/k. Log-normal: D = exp(sigma^2) by construction.
"""

import pytest

from polyphys import molar_mass as mm

MASSES = [1e4, 2e4, 4e4]
MOLES = [1.0, 1.0, 1.0]


def test_distribution_from_moles():
    d = mm.Distribution(MASSES, MOLES)
    assert d.Mn == pytest.approx(70000 / 3)
    assert d.Mw == pytest.approx((1e8 + 4e8 + 16e8) / 7e4)
    assert d.Mz == pytest.approx((1e12 + 8e12 + 64e12) / (1e8 + 4e8 + 16e8))
    assert d.dispersity == pytest.approx(d.Mw / d.Mn)
    assert sum(d.number_fractions) == pytest.approx(1.0)
    assert sum(d.weight_fractions) == pytest.approx(1.0)


def test_distribution_from_weight_fractions_matches_docstring():
    d = mm.Distribution(MASSES, weight_fractions=[0.25, 0.5, 0.25])
    assert round(d.Mn) == 17778
    assert round(d.Mw) == 22500
    assert d.dispersity == pytest.approx(1.266, abs=5e-4)
    # weight fractions are returned normalised and unchanged
    assert d.weight_fractions == pytest.approx((0.25, 0.5, 0.25))


def test_uniform_sample_has_dispersity_one():
    d = mm.Distribution([5e4], [3.0])
    assert d.Mn == d.Mw == d.Mz == 5e4
    assert d.dispersity == 1.0
    assert d.Mv(0.7) == pytest.approx(5e4)


def test_ordering_of_averages():
    d = mm.Distribution(MASSES, MOLES)
    assert d.Mn < d.Mv(0.7) < d.Mw < d.Mz
    assert d.Mv(1.0) == pytest.approx(d.Mw)


def test_degree_of_polymerization_and_cumulative():
    d = mm.Distribution(MASSES, MOLES)
    xn, xw = d.degree_of_polymerization(100.0)
    assert xn == pytest.approx(d.Mn / 100.0)
    assert xw == pytest.approx(d.Mw / 100.0)
    assert d.cumulative_weight_fraction(2e4) == pytest.approx(d.weight_fractions[0] + d.weight_fractions[1])
    assert d.cumulative_weight_fraction(1e9) == pytest.approx(1.0)
    assert d.cumulative_weight_fraction(1.0) == 0.0


def test_mixed_with_equal_masses_averages_weight_fractions():
    a = mm.Distribution([1e4], [1.0])
    b = mm.Distribution([4e4], [1.0])
    mix = a.mixed_with(b, weight_ratio=1.0)
    assert mix.Mw == pytest.approx(2.5e4)
    assert mix.Mn == pytest.approx(1.0 / (0.5 / 1e4 + 0.5 / 4e4))


def test_summary_mentions_units():
    s = mm.Distribution(MASSES, MOLES).summary()
    assert "g/mol" in s and "dispersity" in s


@pytest.mark.parametrize(
    "masses, fractions, weights",
    [
        ([], [1.0], None),
        ([-1.0], [1.0], None),
        ([1e4], None, None),
        ([1e4], [1.0], [1.0]),
        ([1e4, 2e4], [1.0], None),
        ([1e4], [0.0], None),
        ([1e4], [-1.0], None),
    ],
)
def test_invalid_distribution_inputs(masses, fractions, weights):
    with pytest.raises(ValueError):
        mm.Distribution(masses, fractions, weight_fractions=weights)


def test_list_helpers_agree_with_class():
    d = mm.Distribution(MASSES, MOLES)
    assert mm.number_average(MASSES, MOLES) == pytest.approx(d.Mn)
    assert mm.weight_average(MASSES, MOLES) == pytest.approx(d.Mw)
    assert mm.z_average(MASSES, MOLES) == pytest.approx(d.Mz)
    assert mm.dispersity(MASSES, MOLES) == pytest.approx(d.dispersity)


@pytest.mark.parametrize("p", [0.5, 0.9, 0.95, 0.99])
def test_flory_distribution_matches_exact_moments(p):
    d = mm.flory(p, 100.0)
    mn, mw, disp = mm.flory_averages(p, 100.0)
    assert mn == pytest.approx(100.0 / (1 - p))
    assert mw == pytest.approx(100.0 * (1 + p) / (1 - p))
    assert disp == pytest.approx(1 + p)
    assert d.Mn == pytest.approx(mn, rel=1e-6)
    assert d.Mw == pytest.approx(mw, rel=1e-6)
    assert d.dispersity == pytest.approx(1 + p, rel=1e-6)


def test_flory_zero_conversion_is_monomer():
    d = mm.flory(0.0, 100.0)
    assert d.Mn == 100.0 and d.dispersity == 1.0


def test_flory_truncation_argument():
    d = mm.flory(0.9, 1.0, max_degree=5)
    assert len(d.molar_masses) == 5
    assert d.molar_masses[-1] == 5.0


@pytest.mark.parametrize("p", [-0.1, 1.0, 1.5])
def test_flory_rejects_bad_conversion(p):
    with pytest.raises(ValueError):
        mm.flory(p)
    with pytest.raises(ValueError):
        mm.flory_averages(p)


@pytest.mark.parametrize("nu", [5.0, 50.0, 200.0])
def test_poisson_distribution_matches_exact_dispersity(nu):
    d = mm.poisson(nu, 100.0)
    assert d.Mn == pytest.approx(100.0 * (nu + 1), rel=1e-6)
    assert d.dispersity == pytest.approx(mm.poisson_dispersity(nu), rel=1e-6)
    assert mm.poisson_dispersity(nu) == pytest.approx(1 + nu / (nu + 1) ** 2)


def test_poisson_narrower_than_flory():
    assert mm.poisson(100.0).dispersity < 1.01
    assert mm.flory(0.99).dispersity > 1.9


def test_poisson_rejects_nonpositive():
    with pytest.raises(ValueError):
        mm.poisson(0.0)


@pytest.mark.parametrize("k", [1.0, 2.0, 5.0])
def test_schulz_zimm_moments(k):
    d = mm.schulz_zimm(1e4, k)
    assert d.Mn == pytest.approx(1e4, rel=2e-3)
    assert d.dispersity == pytest.approx(1 + 1 / k, rel=2e-3)


def test_schulz_zimm_rejects_bad_input():
    with pytest.raises(ValueError):
        mm.schulz_zimm(-1.0, 2.0)
    with pytest.raises(ValueError):
        mm.schulz_zimm(1e4, 0.0)


@pytest.mark.parametrize("disp", [1.2, 2.0, 4.0])
def test_log_normal_moments(disp):
    d = mm.log_normal(1e5, disp)
    assert d.Mw == pytest.approx(1e5, rel=1e-3)
    assert d.dispersity == pytest.approx(disp, rel=1e-3)


def test_log_normal_unity_dispersity_and_errors():
    d = mm.log_normal(1e5, 1.0)
    assert d.dispersity == 1.0 and d.Mw == 1e5
    with pytest.raises(ValueError):
        mm.log_normal(1e5, 0.9)
    with pytest.raises(ValueError):
        mm.log_normal(-1.0, 2.0)


def test_from_gpc_trace_is_weight_based():
    d = mm.from_gpc_trace([1e4, 1e5], [1.0, 1.0])
    assert d.Mw == pytest.approx(5.5e4)
    assert d.Mn == pytest.approx(1.0 / (0.5 / 1e4 + 0.5 / 1e5))
