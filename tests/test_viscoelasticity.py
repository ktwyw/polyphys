"""Linear viscoelasticity: Maxwell crossover at omega tau = 1 with G' = G'' = G/2, high-frequency limit
G'(omega) -> sum G_i, low-frequency G'' -> eta_0 omega and G' -> J_e eta_0^2 omega^2, Kelvin-Voigt and Zener
creep, the Zener tan(delta) peak, Prony fit round trip, Boltzmann superposition (constant rate, step strain)
and shift factors (Ferry 1980; R&C ch. 7)."""

import math

import pytest

from polyphys import viscoelasticity as ve
from polyphys.solvers import integrate


def test_maxwell_crossover():
    m = ve.Maxwell(G=1e5, tau=0.1)
    w = 1 / m.tau
    assert m.storage_modulus(w) == pytest.approx(m.G / 2)
    assert m.loss_modulus(w) == pytest.approx(m.G / 2)
    assert m.tan_delta(w) == pytest.approx(1.0)
    gm = ve.GeneralizedMaxwell([1e5], [0.1])
    assert gm.crossover_frequency() == pytest.approx(10.0)


def test_maxwell_limits():
    m = ve.Maxwell(G=1e5, tau=0.1)
    assert m.viscosity == pytest.approx(1e4)
    # terminal regime: G' ~ G (w tau)^2, G'' ~ eta w
    w = 1e-4
    assert m.loss_modulus(w) / w == pytest.approx(m.viscosity, rel=1e-6)
    assert m.storage_modulus(w) / w**2 == pytest.approx(m.G * m.tau**2, rel=1e-6)
    # glassy regime: G' -> G
    assert m.storage_modulus(1e8) == pytest.approx(m.G, rel=1e-12)
    assert m.tan_delta(3.0) == pytest.approx(m.loss_modulus(3.0) / m.storage_modulus(3.0))


def test_maxwell_time_domain():
    m = ve.Maxwell(G=2e5, tau=0.5)
    assert m.relaxation_modulus(0.0) == pytest.approx(2e5)
    assert m.relaxation_modulus(0.5) == pytest.approx(2e5 / math.e)
    assert m.stress_relaxation(0.5, 0.1) == pytest.approx(2e4 / math.e)
    assert m.creep_compliance(0.0) == pytest.approx(1 / 2e5)
    assert m.creep_compliance(1.0) == pytest.approx(1 / 2e5 + 1 / m.viscosity)
    # constant rate: steady state sigma = eta gdot
    assert m.constant_rate_stress(100.0, 2.0) == pytest.approx(m.viscosity * 2.0)
    # the integral of G(t) is the viscosity
    assert integrate(m.relaxation_modulus, 0.0, 20.0, n=2000) == pytest.approx(m.viscosity, rel=1e-8)


def test_kelvin_voigt():
    kv = ve.KelvinVoigt(G=1e5, eta=1e4)
    assert kv.retardation_time == pytest.approx(0.1)
    assert kv.creep_compliance(0.0) == 0.0
    assert kv.creep_compliance(10.0) == pytest.approx(1e-5)
    assert kv.creep_compliance(0.1) == pytest.approx((1 - 1 / math.e) / 1e5)
    # recovery: continuous at unloading, decays to zero
    s = 1e3
    assert kv.creep_recovery(0.3, 0.3, s) == pytest.approx(s * kv.creep_compliance(0.3))
    assert kv.creep_recovery(0.2, 0.3, s) == pytest.approx(s * kv.creep_compliance(0.2))
    assert kv.creep_recovery(10.0, 0.3, s) == pytest.approx(0.0, abs=1e-40)
    assert kv.storage_modulus(5.0) == 1e5
    assert kv.loss_modulus(5.0) == pytest.approx(5e4)


def test_standard_linear_solid():
    sls = ve.StandardLinearSolid(G_e=1e5, G_1=9e5, tau=1.0)
    assert sls.relaxation_modulus(0.0) == pytest.approx(1e6)
    assert sls.relaxation_modulus(1e3) == pytest.approx(1e5)
    assert sls.storage_modulus(0.0) == pytest.approx(1e5)
    assert sls.storage_modulus(1e9) == pytest.approx(1e6)
    assert sls.retardation_time == pytest.approx(10.0)
    # creep: J(0) = 1/(G_e + G_1), J(inf) = 1/G_e
    assert sls.creep_compliance(0.0) == pytest.approx(1e-6)
    assert sls.creep_compliance(1e4) == pytest.approx(1e-5)


def test_standard_linear_solid_tan_delta_peak():
    sls = ve.StandardLinearSolid(G_e=1e5, G_1=9e5, tau=1.0)
    w_peak = sls.loss_peak_frequency()
    # geometric mean of the relaxation and retardation rates
    assert w_peak == pytest.approx(1 / math.sqrt(sls.tau * sls.retardation_time))
    h = 1e-4
    assert sls.tan_delta(w_peak) > sls.tan_delta(w_peak * (1 + h))
    assert sls.tan_delta(w_peak) > sls.tan_delta(w_peak * (1 - h))
    grid = [10 ** (k / 200) for k in range(-800, 801)]
    w_num = max(grid, key=sls.tan_delta)
    assert w_num == pytest.approx(w_peak, rel=0.02)


def test_generalized_maxwell_validation():
    with pytest.raises(ValueError):
        ve.GeneralizedMaxwell([1e5, 1e4], [1.0])
    with pytest.raises(ValueError):
        ve.GeneralizedMaxwell([], [])
    with pytest.raises(ValueError):
        ve.GeneralizedMaxwell([1e5], [0.0])


def test_generalized_maxwell_limits():
    gm = ve.GeneralizedMaxwell([1e5, 1e4, 1e3], [0.01, 1.0, 100.0])
    assert gm.instantaneous_modulus == pytest.approx(1.11e5)
    assert gm.relaxation_modulus(0.0) == pytest.approx(gm.instantaneous_modulus)
    # high frequency: G' -> sum G_i, G'' -> 0
    assert gm.storage_modulus(1e10) == pytest.approx(sum(gm.moduli), rel=1e-6)
    assert gm.loss_modulus(1e10) / gm.storage_modulus(1e10) < 1e-6
    # low frequency: G'' -> eta_0 w, G' -> J_e eta_0^2 w^2
    w = 1e-7
    eta0 = gm.zero_shear_viscosity
    assert eta0 == pytest.approx(1e5 * 0.01 + 1e4 * 1.0 + 1e3 * 100.0)
    assert gm.loss_modulus(w) / w == pytest.approx(eta0, rel=1e-6)
    assert gm.storage_modulus(w) / w**2 == pytest.approx(gm.steady_state_compliance * eta0**2, rel=1e-6)
    assert gm.terminal_time == pytest.approx(eta0 * gm.steady_state_compliance)
    assert gm.complex_viscosity(w) == pytest.approx(eta0, rel=1e-6)
    assert ve.cox_merz_viscosity(gm, w) == pytest.approx(gm.complex_viscosity(w))


def test_kramers_kronig_consistency():
    # G'(w) - G_e = (2 w^2 / pi) int_0^inf G''(x)/x / (w^2 - x^2) ... checked in the simpler sum-rule form:
    # (2/pi) int_0^inf G''(w) d ln w = sum G_i  (the area under G'' on a log axis)
    gm = ve.GeneralizedMaxwell([1e5, 3e4], [0.01, 1.0])
    area = integrate(lambda u: gm.loss_modulus(math.exp(u)), -25.0, 25.0, n=4000)
    assert 2 / math.pi * area == pytest.approx(sum(gm.moduli), rel=1e-6)


def test_equilibrium_modulus():
    gm = ve.GeneralizedMaxwell([1e5], [1.0], G_e=1e4)
    assert gm.zero_shear_viscosity == math.inf
    assert gm.relaxation_modulus(1e3) == pytest.approx(1e4)
    assert gm.storage_modulus(1e-9) == pytest.approx(1e4)
    # G'' exceeds G' only in a window around 1/tau; the lowest crossing is where G_e + G' = G''
    w_c = gm.crossover_frequency()
    assert gm.storage_modulus(w_c) == pytest.approx(gm.loss_modulus(w_c))
    assert w_c < 1.0
    assert ve.GeneralizedMaxwell([1e5], [1.0], G_e=1e5).crossover_frequency() is None  # a stiff solid never crosses
    solid = ve.StandardLinearSolid(1e4, 1e5, 1.0)
    assert gm.storage_modulus(2.0) == pytest.approx(solid.storage_modulus(2.0))
    assert gm.loss_modulus(2.0) == pytest.approx(solid.loss_modulus(2.0))


def test_boltzmann_superposition_constant_rate():
    gm = ve.GeneralizedMaxwell([1e5, 1e4], [0.1, 1.0])
    rate = 0.5
    times = [0.0, 0.05, 0.3, 2.0, 20.0]
    out = gm.stress_history(times, lambda t: rate)
    modes = [ve.Maxwell(g, tau) for g, tau in zip(gm.moduli, gm.times)]
    expected = [sum(m.constant_rate_stress(t, rate) for m in modes) for t in times]
    assert out == pytest.approx(expected, rel=1e-4)
    assert out[-1] == pytest.approx(gm.zero_shear_viscosity * rate, rel=1e-4)


def test_fit_prony_round_trip():
    true = ve.GeneralizedMaxwell([5e5, 1e5, 2e4], [0.01, 1.0, 100.0])
    ts = [10 ** (k / 4) for k in range(-12, 13)]
    fit = ve.fit_prony(ts, [true.relaxation_modulus(t) for t in ts], [0.01, 1.0, 100.0])
    assert fit.moduli == pytest.approx(true.moduli, rel=1e-6)
    assert fit.times == true.times
    # with an equilibrium modulus
    solid = ve.GeneralizedMaxwell([1e5], [1.0], G_e=1e4)
    fit = ve.fit_prony(ts, [solid.relaxation_modulus(t) for t in ts], [1.0], G_e=1e4)
    assert fit.moduli[0] == pytest.approx(1e5)


def test_relaxation_spectrum_approx():
    gm = ve.GeneralizedMaxwell([1e5, 1e4], [0.1, 1.0])
    assert ve.relaxation_spectrum_approx(gm, 0.1) == pytest.approx(1e5 / math.log(10))
    assert ve.relaxation_spectrum_approx(ve.GeneralizedMaxwell([1e5], [1.0]), 1.0) == pytest.approx(1e5)


def test_shift_factors():
    assert ve.arrhenius_shift(300.0, 300.0, 5e4) == pytest.approx(1.0)
    assert ve.arrhenius_shift(320.0, 300.0, 50e3) == pytest.approx(0.2857, abs=1e-4)
    assert ve.arrhenius_shift(280.0, 300.0, 5e4) > 1.0
    assert ve.wlf_shift(373.15, 373.15) == pytest.approx(1.0)
    assert math.log10(ve.wlf_shift(423.15, 373.15)) == pytest.approx(-8.58, abs=0.01)
    with pytest.raises(ValueError):
        ve.wlf_shift(300.0, 373.15)


def test_master_curve_shift_collapses_isotherms():
    ref = ve.Maxwell(G=1e5, tau=1.0)
    a_t = 1e-3  # a hotter isotherm relaxes 1000 x faster
    hot = ve.Maxwell(G=1e5, tau=a_t)
    ws = [0.1, 1.0, 10.0, 100.0]
    shifted = ve.shift_curve(ws, [hot.storage_modulus(w) for w in ws], a_T=a_t)
    for w_shifted, g in shifted:
        assert g == pytest.approx(ref.storage_modulus(w_shifted))
    assert ve.vertical_shift(400.0, 400.0, 1.0, 1.0) == pytest.approx(1.0)
    assert ve.vertical_shift(440.0, 400.0, 0.95, 1.0) == pytest.approx(400.0 / (0.95 * 440.0))


def test_dimensionless_numbers():
    assert ve.deborah_number(1.0, 100.0) == pytest.approx(0.01)
    assert ve.weissenberg_number(0.5, 4.0) == pytest.approx(2.0)
