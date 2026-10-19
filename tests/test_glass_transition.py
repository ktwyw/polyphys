"""Glass transition: WLF with the universal constants (C_1 = 17.44, C_2 = 51.6; -8.58 decades for PS 50 K
above T_g), WLF <-> VFT equivalence and reference-temperature shifts, free volume f_g = 0.025 and
alpha_f = 4.8e-4 /K, fragility, Fox / Gordon-Taylor / Flory-Fox limits and fitting round trips (Ferry 1980;
Williams, Landel & Ferry 1955; R&C 2003)."""

import math

import pytest

from polyphys import glass_transition as gt
from polyphys import viscoelasticity as ve


def test_universal_wlf_constants_and_values():
    assert gt.WLF_C1 == 17.44
    assert gt.WLF_C2 == 51.6
    assert gt.wlf_log_shift(373.15, 373.15) == 0.0
    assert gt.wlf_log_shift(423.15, 373.15) == pytest.approx(-17.44 * 50 / 101.6)
    assert gt.wlf_log_shift(423.15, 373.15) == pytest.approx(-8.58, abs=0.01)
    # far above T_g the shift saturates at -C_1
    assert gt.wlf_log_shift(1e7, 0.0) == pytest.approx(-17.44, rel=1e-4)


def test_wlf_divergence_raises():
    with pytest.raises(ValueError):
        gt.wlf_log_shift(373.15 - 51.6, 373.15)
    with pytest.raises(ValueError):
        gt.wlf_log_shift(300.0, 373.15)


def test_wlf_agrees_with_viscoelasticity_shift():
    for t in (380.0, 400.0, 450.0):
        assert 10 ** gt.wlf_log_shift(t, 373.15) == pytest.approx(ve.wlf_shift(t, 373.15))


def test_wlf_viscosity():
    assert gt.wlf_viscosity(373.15, 373.15) == pytest.approx(1e12)
    assert math.log10(gt.wlf_viscosity(423.15, 373.15)) == pytest.approx(12 - 8.583, abs=0.01)


def test_wlf_reference_shift_is_consistent():
    c1, c2 = gt.wlf_reference_shift(gt.WLF_C1, gt.WLF_C2, 373.15, 413.15)
    assert c2 == pytest.approx(91.6)
    assert c1 * c2 == pytest.approx(gt.WLF_C1 * gt.WLF_C2)
    # log a_T(T; T_new) = log a_T(T; T_g) - log a_T(T_new; T_g)
    for t in (390.0, 430.0, 480.0):
        expected = gt.wlf_log_shift(t, 373.15) - gt.wlf_log_shift(413.15, 373.15)
        assert gt.wlf_log_shift(t, 413.15, c1, c2) == pytest.approx(expected)


def test_wlf_vft_equivalence():
    tg = 373.15
    B, T0 = gt.wlf_to_vft(tg)
    assert T0 == pytest.approx(tg - 51.6)
    assert B == pytest.approx(math.log(10) * 17.44 * 51.6)
    eta_inf = 1e12 / math.exp(B / (tg - T0))
    for t in (380.0, 420.0, 500.0):
        assert gt.vft_viscosity(t, eta_inf, B, T0) == pytest.approx(gt.wlf_viscosity(t, tg), rel=1e-9)
    assert gt.vft_to_wlf(B, T0, tg) == pytest.approx((17.44, 51.6))
    with pytest.raises(ValueError):
        gt.vft_viscosity(T0, eta_inf, B, T0)


def test_fit_vft_and_fit_wlf_round_trip():
    eta_inf, B, T0 = 1e-3, 2000.0, 320.0
    temps = [380.0, 400.0, 420.0, 450.0, 500.0]
    etas = [gt.vft_viscosity(t, eta_inf, B, T0) for t in temps]
    fit_eta_inf, fit_B = gt.fit_vft(temps, etas, T0)
    assert fit_eta_inf == pytest.approx(eta_inf, rel=1e-8)
    assert fit_B == pytest.approx(B, rel=1e-10)
    shifts = [gt.wlf_log_shift(t, 400.0, 9.0, 120.0) for t in temps]
    assert gt.fit_wlf(temps, shifts, 400.0) == pytest.approx((9.0, 120.0))


def test_free_volume():
    assert gt.free_volume_fraction_at_tg() == pytest.approx(0.0249, abs=1e-4)
    assert gt.free_volume_expansion() == pytest.approx(4.8e-4, rel=0.01)
    assert gt.free_volume_fraction(373.15, 373.15) == pytest.approx(gt.free_volume_fraction_at_tg())
    # f vanishes at the Vogel temperature T_g - C_2
    assert gt.free_volume_fraction(373.15 - 51.6, 373.15) == pytest.approx(0.0, abs=1e-15)


def test_doolittle_reproduces_wlf():
    # Doolittle with B = 1: log10[eta(T)/eta(Tg)] = (1/2.303)(1/f - 1/f_g) is exactly WLF
    tg = 373.15
    fg = gt.free_volume_fraction_at_tg()
    for t in (390.0, 423.15, 470.0):
        f = gt.free_volume_fraction(t, tg)
        log_ratio = math.log10(gt.doolittle_viscosity(f) / gt.doolittle_viscosity(fg))
        assert log_ratio == pytest.approx(gt.wlf_log_shift(t, tg), rel=1e-9)


def test_fragility():
    assert gt.fragility(373.15) == pytest.approx(17.44 * 373.15 / 51.6)
    B, T0 = gt.wlf_to_vft(373.15)
    assert gt.fragility_from_vft(373.15, B, T0) == pytest.approx(gt.fragility(373.15))
    # numerical slope d log10 eta / d(Tg/T) at T = Tg
    tg, h = 373.15, 1e-6
    lg = lambda x: math.log10(gt.wlf_viscosity(tg / x, tg))  # noqa: E731
    assert (lg(1 + h) - lg(1 - h)) / (2 * h) == pytest.approx(gt.fragility(tg), rel=1e-6)


def test_fox_equation():
    assert gt.fox_equation([1.0, 0.0], [373.0, 200.0]) == pytest.approx(373.0)
    assert gt.fox_equation([0.5, 0.5], [373.0, 373.0]) == pytest.approx(373.0)
    tg = gt.fox_equation([0.5, 0.5], [373.0, 200.0])
    assert 1 / tg == pytest.approx(0.5 / 373 + 0.5 / 200)
    assert tg < 0.5 * (373 + 200)  # Fox lies below linear mixing
    with pytest.raises(ValueError):
        gt.fox_equation([0.5, 0.6], [373.0, 200.0])


def test_gordon_taylor_limits():
    for w in (0.0, 0.3, 0.7, 1.0):
        assert gt.gordon_taylor(w, 373.0, 250.0, 1.0) == pytest.approx(w * 373 + (1 - w) * 250)
    assert gt.gordon_taylor(1.0, 373.0, 250.0, 0.4) == pytest.approx(373.0)
    assert gt.gordon_taylor(0.0, 373.0, 250.0, 0.4) == pytest.approx(250.0)
    # k = Tg1/Tg2 reproduces the Fox equation to first order; check at w = 0.5 it lies between the two
    tg = gt.gordon_taylor(0.5, 373.0, 250.0, 373.0 / 250.0)
    assert 250 < tg < 373


def test_plasticizer_round_trip():
    w = gt.plasticizer_fraction_for_tg(323.0, 353.0, 190.0)
    assert gt.fox_equation([1 - w, w], [353.0, 190.0]) == pytest.approx(323.0)
    for bad in (180.0, 360.0):
        with pytest.raises(ValueError):
            gt.plasticizer_fraction_for_tg(bad, 353.0, 190.0)


def test_flory_fox_and_fit():
    assert gt.flory_fox_tg(1e4, 373.0, 1e5) == pytest.approx(363.0)
    assert gt.flory_fox_tg(1e12, 373.0, 1e5) == pytest.approx(373.0)
    mns = [2e3, 5e3, 1e4, 5e4, 2e5]
    tgs = [gt.flory_fox_tg(m, 373.0, 1e5) for m in mns]
    assert gt.fit_flory_fox(mns, tgs) == pytest.approx((373.0, 1e5))


def test_tg_cooling_rate():
    assert gt.tg_cooling_rate(373.0, 10.0, 10.0, 4e5) == pytest.approx(373.0)
    faster = gt.tg_cooling_rate(373.0, 100.0, 10.0, 9e5)
    assert 1 / 373.0 - 1 / faster == pytest.approx(8.314462618 / 9e5 * math.log(10))
    assert 2.5 < faster - 373.0 < 3.5  # about 3 K per decade of cooling rate
    assert gt.tg_cooling_rate(373.0, 1.0, 10.0, 9e5) < 373.0  # slower cooling, lower T_g


def test_dilatometric_tg():
    tg = 370.0
    temps = [300.0 + 10 * i for i in range(15)]
    vols = [1.0 + 2e-4 * (t - tg) if t < tg else 1.0 + 6e-4 * (t - tg) for t in temps]
    split = sum(1 for t in temps if t < tg)
    assert gt.thermal_expansion_tg(vols, temps, split) == pytest.approx(tg)
