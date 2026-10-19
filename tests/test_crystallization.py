"""Crystallisation: crystallinity from density and DSC (HDPE textbook numbers), Avrami kinetics (exact half-time
and recovery of k and n by the linearised fit), Gibbs-Thomson and Hoffman-Weeks round trips, Lauritzen-Hoffman
growth window and Flory melting-point depression limits (Strobl; Hiemenz & Lodge ch. 13)."""

import math

import pytest

from polyphys import crystallization as cr
from polyphys.constants import R_GAS


def test_crystallinity_from_density():
    # HDPE: rho = 0.950, rho_c = 1.000, rho_a = 0.853 g/cm3
    assert cr.crystallinity_from_density(0.950, 1.000, 0.853) == pytest.approx(0.695, abs=1e-3)
    assert cr.crystallinity_from_density(1.000, 1.000, 0.853) == pytest.approx(1.0)
    assert cr.crystallinity_from_density(0.853, 1.000, 0.853) == pytest.approx(0.0)
    for bad in (0.80, 1.05):
        with pytest.raises(ValueError):
            cr.crystallinity_from_density(bad, 1.000, 0.853)


def test_mass_and_volume_crystallinity():
    rho, rc, ra = 0.950, 1.000, 0.853
    xv = cr.volume_crystallinity_from_density(rho, rc, ra)
    xm = cr.crystallinity_from_density(rho, rc, ra)
    # mass fraction = volume fraction x rho_c / rho; crystals are denser so X_m > X_v
    assert xm == pytest.approx(xv * rc / rho)
    assert xm > xv


def test_crystallinity_from_dsc():
    assert cr.crystallinity_from_dsc(180.0, cr.PE_ENTHALPY_OF_FUSION) == pytest.approx(180 / 293)
    assert cr.crystallinity_from_dsc(50.0, 140.0, enthalpy_cold_crystallization=20.0) == pytest.approx(30 / 140)
    assert cr.crystallinity_from_dsc(70.0, 140.0, filler_fraction=0.5) == pytest.approx(1.0)


def test_avrami_basic_properties():
    a = cr.Avrami(k=1e-3, n=3.0)
    assert a.fraction(0.0) == 0.0
    assert a.fraction(10.0) == pytest.approx(1 - math.exp(-1))
    assert a.half_time == pytest.approx((math.log(2) / 1e-3) ** (1 / 3))
    assert a.fraction(a.half_time) == pytest.approx(0.5)
    assert a.fraction(1e3) == pytest.approx(1.0)


@pytest.mark.parametrize("x", [0.01, 0.3, 0.5, 0.9, 0.999])
def test_avrami_time_for_fraction_round_trip(x):
    a = cr.Avrami(k=2e-4, n=2.5)
    assert a.fraction(a.time_for_fraction(x)) == pytest.approx(x)


def test_avrami_rate_is_derivative():
    a = cr.Avrami(k=2e-4, n=2.5)
    t, h = 20.0, 1e-4
    assert a.rate(t) == pytest.approx((a.fraction(t + h) - a.fraction(t - h)) / (2 * h), rel=1e-7)


def test_avrami_errors_and_mechanism():
    a = cr.Avrami(k=1e-3, n=3.0)
    for bad in (0.0, 1.0, 1.5):
        with pytest.raises(ValueError):
            a.time_for_fraction(bad)
    assert "spherulitic" in cr.Avrami(1.0, 4.0).mechanism
    # measured exponents are interpreted by the nearest integer; outside 1..4 there is no textbook mechanism
    assert cr.Avrami(1.0, 2.9).mechanism == cr.AVRAMI_MECHANISMS[3]
    assert "non-integer" in cr.Avrami(1.0, 0.3).mechanism


@pytest.mark.parametrize("k, n", [(1e-3, 3.0), (2e-4, 2.5), (0.05, 1.0), (1e-6, 4.0)])
def test_fit_avrami_recovers_parameters(k, n):
    model = cr.Avrami(k, n)
    ts = [model.time_for_fraction(x) for x in (0.05, 0.2, 0.4, 0.6, 0.8, 0.95)]
    data = [model.fraction(t) for t in ts] + [0.0, 1.0]  # X = 0 and 1 must be ignored
    fit = cr.fit_avrami(ts + [0.5 * ts[0], 10 * ts[-1]], data)
    assert fit.n == pytest.approx(n, rel=1e-9)
    assert fit.k == pytest.approx(k, rel=1e-8)


def test_avrami_from_half_time_and_spherulites():
    a = cr.avrami_from_half_time(60.0, 3.0)
    assert a.half_time == pytest.approx(60.0)
    k = cr.avrami_rate_constant_spherulites(1e-6, 1e15)
    assert k == pytest.approx(4 * math.pi / 3 * 1e15 * 1e-18)
    assert cr.spherulite_radius(2.0, 10.0, 4.0) == pytest.approx(12.0)
    assert cr.spherulite_radius(2.0, 1.0, 4.0) == 0.0


def test_gibbs_thomson_round_trip():
    tm0, sigma_e, dh = 418.7, 0.09, 2.8e8
    for thickness in (5.0, 10.0, 25.0):
        tm = cr.gibbs_thomson(thickness, tm0, sigma_e, dh)
        assert tm < tm0
        assert cr.lamellar_thickness_from_tm(tm, tm0, sigma_e, dh) == pytest.approx(thickness)
    assert cr.gibbs_thomson(1e9, tm0, sigma_e, dh) == pytest.approx(tm0)
    with pytest.raises(ValueError):
        cr.lamellar_thickness_from_tm(420.0, tm0, sigma_e, dh)


def test_fit_gibbs_thomson():
    tm0, sigma_e, dh = 418.7, 0.09, 2.8e8
    ls = [6.0, 8.0, 12.0, 20.0, 40.0]
    tms = [cr.gibbs_thomson(thickness, tm0, sigma_e, dh) for thickness in ls]
    fitted_tm0, slope = cr.fit_gibbs_thomson(ls, tms)
    assert fitted_tm0 == pytest.approx(tm0)
    assert slope == pytest.approx(2 * sigma_e * tm0 / dh * 1e9)


def test_initial_lamellar_thickness():
    tm0, sigma_e, dh = 418.7, 0.09, 2.8e8
    l_star = cr.initial_lamellar_thickness(20.0, tm0, sigma_e, dh)
    # minus delta, l* is the Gibbs-Thomson thickness that melts at T_c = T_m0 - dT
    assert cr.gibbs_thomson(l_star - 1.0, tm0, sigma_e, dh) == pytest.approx(tm0 - 20.0)
    assert cr.initial_lamellar_thickness(10.0, tm0, sigma_e, dh) > l_star


def test_hoffman_weeks_round_trip():
    tm0, gamma = 415.0, 2.0
    assert cr.hoffman_weeks(tm0, tm0, gamma) == pytest.approx(tm0)  # intersects T_m = T_c at T_m0
    tcs = [380.0, 385.0, 390.0, 395.0]
    tms = [cr.hoffman_weeks(t, tm0, gamma) for t in tcs]
    assert cr.fit_hoffman_weeks(tcs, tms) == pytest.approx((tm0, gamma))


def test_lauritzen_hoffman_window():
    tm0, tg, g0, kg = 418.7, 237.0, 1.0, 5.0e4
    assert cr.lauritzen_hoffman_growth(tm0, tm0, tg, g0, kg) == 0.0
    assert cr.lauritzen_hoffman_growth(tg - 31.0, tm0, tg, g0, kg) == 0.0
    temps = [tg - 20.0 + i for i in range(int(tm0 - tg + 19))]
    rates = [cr.lauritzen_hoffman_growth(t, tm0, tg, g0, kg) for t in temps]
    i_max = rates.index(max(rates))
    assert tg < temps[i_max] < tm0  # bell-shaped curve with a maximum between Tg and Tm
    assert 0 < i_max < len(rates) - 1


def test_nucleation_constant_regimes():
    args = (0.011, 0.09, 0.415, 2.8e8, 418.7)
    assert cr.nucleation_constant("I", *args) == pytest.approx(2 * cr.nucleation_constant("II", *args))
    assert cr.nucleation_constant("III", *args) == pytest.approx(cr.nucleation_constant("I", *args))


def test_melting_point_depression_limits():
    tm0, dh = 418.7, 4100.0
    assert cr.melting_point_depression_diluent(tm0, 0.0, 0.3, dh, 32.0, 100.0) == pytest.approx(tm0)
    assert cr.melting_point_depression_diluent(tm0, 0.3, 0.3, dh, 32.0, 100.0) < tm0
    assert cr.melting_point_depression_copolymer(tm0, 1.0, dh) == pytest.approx(tm0)
    tm = cr.melting_point_depression_copolymer(tm0, 0.9, dh)
    assert 1 / tm - 1 / tm0 == pytest.approx(-R_GAS / dh * math.log(0.9))
    for bad in (0.0, 1.1):
        with pytest.raises(ValueError):
            cr.melting_point_depression_copolymer(tm0, bad, dh)
    assert cr.melting_point_molar_mass(tm0, 1e9, 28.05, dh) == pytest.approx(tm0)
    assert cr.melting_point_molar_mass(tm0, 1e3, 28.05, dh) < cr.melting_point_molar_mass(tm0, 1e4, 28.05, dh)


def test_entropy_of_fusion_and_long_period():
    assert cr.entropy_of_fusion(4100.0, 418.7) == pytest.approx(9.79, abs=0.01)
    assert cr.long_period(10.0, 0.5) == pytest.approx(20.0)
