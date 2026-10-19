"""Characterisation: Huggins/Kraemer fits recover the parameters used to synthesise the data, Mark-Houwink
round trips, Zimm analysis recovers (M_w, R_g, A_2), Stokes-Einstein and SEC calibration."""

import math

import pytest

from polyphys import characterization as ch
from polyphys.constants import K_B, R_GAS
from polyphys.polymers import MARK_HOUWINK


def test_relative_and_specific_viscosity():
    assert ch.relative_viscosity(1.2, 1.0) == pytest.approx(1.2)
    assert ch.specific_viscosity(1.2, 1.0) == pytest.approx(0.2)
    assert ch.einstein_viscosity(0.1) == pytest.approx(1.25)


def test_huggins_and_kraemer_forms():
    assert ch.huggins(0.0, 50.0) == 50.0
    assert ch.huggins(0.01, 50.0, 0.4) == pytest.approx(50 + 0.4 * 2500 * 0.01)
    assert ch.kraemer(0.01, 50.0, 0.1) == pytest.approx(50 - 0.1 * 2500 * 0.01)


@pytest.mark.parametrize("eta_int, k_h", [(45.0, 0.35), (120.0, 0.40), (20.0, 0.30)])
def test_fit_huggins_recovers_parameters(eta_int, k_h):
    cs = [0.001, 0.002, 0.004, 0.006, 0.008]
    eta_r = [1 + c * ch.huggins(c, eta_int, k_h) for c in cs]
    fit_eta, fit_k = ch.fit_huggins(cs, eta_r)
    assert fit_eta == pytest.approx(eta_int, rel=1e-9)
    assert fit_k == pytest.approx(k_h, rel=1e-8)


@pytest.mark.parametrize("eta_int, k_k", [(45.0, 0.15), (120.0, 0.10)])
def test_fit_kraemer_recovers_parameters(eta_int, k_k):
    cs = [0.001, 0.002, 0.004, 0.006, 0.008]
    eta_r = [math.exp(c * ch.kraemer(c, eta_int, k_k)) for c in cs]
    fit_eta, fit_k = ch.fit_kraemer(cs, eta_r)
    assert fit_eta == pytest.approx(eta_int, rel=1e-9)
    assert fit_k == pytest.approx(k_k, rel=1e-8)


def test_fit_huggins_docstring_data_and_double_extrapolation():
    cs = [0.002, 0.004, 0.006, 0.008]
    eta_r = [1.094, 1.195, 1.303, 1.418]
    eta_int, k_h = ch.fit_huggins(cs, eta_r)
    assert eta_int == pytest.approx(45.3, abs=0.05)
    assert k_h == pytest.approx(0.43, abs=0.005)
    both = ch.intrinsic_viscosity_double_extrapolation(cs, eta_r)
    assert both == pytest.approx(eta_int, rel=0.03)
    # k_H + k_K ~ 1/2 for consistent data
    _, k_k = ch.fit_kraemer(cs, eta_r)
    assert k_h + k_k == pytest.approx(0.5, abs=0.05)


@pytest.mark.parametrize("K, a, M", [(0.0141, 0.70, 1.0e5), (0.082, 0.5, 5e4), (0.0125, 0.78, 2e6)])
def test_mark_houwink_round_trip(K, a, M):
    iv = ch.mark_houwink(M, K, a)
    assert iv == pytest.approx(K * M**a)
    assert ch.mark_houwink_molar_mass(iv, K, a) == pytest.approx(M, rel=1e-10)


def test_mark_houwink_database_and_fit():
    mh = MARK_HOUWINK[("PS", "THF")]
    assert mh.intrinsic_viscosity(1.0e5) == pytest.approx(44.6, abs=0.05)
    assert mh.molar_mass(mh.intrinsic_viscosity(1.0e5)) == pytest.approx(1.0e5, rel=1e-10)
    ms = [1e4, 3e4, 1e5, 3e5, 1e6]
    k_fit, a_fit = ch.fit_mark_houwink(ms, [mh.intrinsic_viscosity(m) for m in ms])
    assert k_fit == pytest.approx(mh.K, rel=1e-8)
    assert a_fit == pytest.approx(mh.a, rel=1e-8)


@pytest.mark.parametrize("nu, a", [(0.5, 0.5), (0.588, 0.764), (1.0, 2.0)])
def test_mark_houwink_exponent_from_flory(nu, a):
    assert ch.mark_houwink_exponent_from_flory(nu) == pytest.approx(a, abs=1e-3)


def test_flory_fox_and_inverse():
    assert ch.flory_fox(1.0e5, 26.9) == pytest.approx(48.7, abs=0.05)
    r = ch.end_to_end_from_intrinsic_viscosity(1.0e5, ch.flory_fox(1.0e5, 26.9))
    assert r == pytest.approx(26.9, rel=1e-10)
    # [eta] ~ M^(1/2) in a theta solvent since R^3 ~ M^(3/2)
    r2 = 26.9 * math.sqrt(2)
    assert ch.flory_fox(2.0e5, r2) / ch.flory_fox(1.0e5, 26.9) == pytest.approx(math.sqrt(2))


def test_hydrodynamic_volume():
    assert round(ch.hydrodynamic_volume(44.6, 1.0e5)) == 2962


def test_scattering_vector_and_optical_constant():
    assert ch.scattering_vector(90.0, 632.8, 1.33) == pytest.approx(0.01868, abs=1e-5)
    assert ch.scattering_vector(180.0, 632.8, 1.0) == pytest.approx(4 * math.pi / 632.8)
    assert ch.scattering_vector(0.0, 632.8) == 0.0
    assert ch.optical_constant(1.496, 0.108, 632.8e-7) * 1e7 == pytest.approx(1.067, abs=1e-3)


def test_zimm_equation_limits():
    assert ch.zimm(0.0, 0.0, 2e5, 25.0) == pytest.approx(1 / 2e5)
    assert ch.zimm(0.0, 0.02, 2e5, 25.0) == pytest.approx((1 + 0.02**2 * 625 / 3) / 2e5)
    assert ch.zimm(1e-3, 0.0, 2e5, 25.0, 4e-4) == pytest.approx(1 / 2e5 + 2 * 4e-4 * 1e-3)


@pytest.mark.parametrize("Mw, Rg, A2", [(2.0e5, 25.0, 4e-4), (1.0e6, 60.0, 2e-4), (5.0e4, 8.0, 0.0)])
def test_fit_zimm_recovers_parameters(Mw, Rg, A2):
    cs = [0.5e-3, 1e-3, 2e-3, 3e-3]
    angles = [30.0, 50.0, 70.0, 90.0, 110.0, 130.0]
    lam, n = 632.8, 1.496
    qs = [ch.scattering_vector(a, lam, n) for a in angles]
    data = [[ch.zimm(c, q, Mw, Rg, A2) for q in qs] for c in cs]
    mw_fit, rg_fit, a2_fit = ch.fit_zimm(cs, angles, data, lam, n)
    assert mw_fit == pytest.approx(Mw, rel=1e-8)
    assert rg_fit == pytest.approx(Rg, rel=1e-6)
    assert a2_fit == pytest.approx(A2, abs=1e-12)


def test_debye_function_limits():
    assert ch.debye(0.0) == 1.0
    assert ch.debye(1e-3) == pytest.approx(1 - 1e-3 / 3, rel=1e-6)
    assert ch.debye(1.0) == pytest.approx(0.7358, abs=5e-5)
    assert ch.debye(100.0) == pytest.approx(2 / 100.0, rel=0.02)


def test_stokes_einstein_round_trip():
    rh = ch.stokes_einstein_radius(2.0e-11, 298.15, 0.89e-3)
    assert rh == pytest.approx(12.27, abs=0.01)
    assert ch.diffusion_coefficient_from_radius(rh, 298.15, 0.89e-3) == pytest.approx(2.0e-11, rel=1e-10)
    assert ch.diffusion_coefficient_from_radius(1.0, 300.0, 1e-3) == pytest.approx(
        K_B * 300.0 / (6 * math.pi * 1e-3 * 1e-9)
    )


def test_rg_over_rh_table():
    assert ch.rg_over_rh() == pytest.approx(1.505)
    assert ch.rg_over_rh("hard sphere") == pytest.approx(0.775)
    assert ch.rg_over_rh("rod") > ch.rg_over_rh("swollen coil") > ch.rg_over_rh("gaussian coil")
    with pytest.raises(ValueError):
        ch.rg_over_rh("blob")


def test_osmotic_molar_mass_recovers_parameters():
    Mn, A2, T = 5.0e4, 2e-4, 298.15
    cs = [1.0, 2.0, 5.0, 10.0]
    reduced = [R_GAS * T * (1 / (Mn * 1e-3) + A2 * c) for c in cs]
    mn_fit, a2_fit = ch.osmotic_molar_mass(cs, reduced, T)
    assert mn_fit == pytest.approx(Mn, rel=1e-8)
    assert a2_fit == pytest.approx(A2, rel=1e-8)


def test_end_group_molar_mass():
    assert ch.end_group_molar_mass(1.0, 1e-4) == pytest.approx(2e4)
    assert ch.end_group_molar_mass(1.0, 1e-4, ends_per_chain=1) == pytest.approx(1e4)


def test_gpc_calibration_round_trip():
    a, b = 12.0, 0.4
    ves = [10.0, 12.0, 14.0, 16.0, 18.0]
    ms = [ch.gpc_molar_mass(v, a, b) for v in ves]
    a_fit, b_fit = ch.gpc_calibration(ves, ms)
    assert a_fit == pytest.approx(a, rel=1e-10)
    assert b_fit == pytest.approx(b, rel=1e-10)
    assert ch.gpc_molar_mass(10.0, 12.0, 0.4) == pytest.approx(10**8)


def test_universal_calibration():
    assert round(ch.universal_calibration(1.0e5, 0.0141, 0.70, 0.0128, 0.69)) == 113356
    # same polymer: identity
    assert ch.universal_calibration(1.0e5, 0.0141, 0.70, 0.0141, 0.70) == pytest.approx(1.0e5)
    # the hydrodynamic volumes [eta] M are equal
    m = ch.universal_calibration(1.0e5, 0.0141, 0.70, 0.0128, 0.69)
    assert ch.mark_houwink(m, 0.0128, 0.69) * m == pytest.approx(ch.mark_houwink(1.0e5, 0.0141, 0.70) * 1.0e5)
