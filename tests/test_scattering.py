"""Scattering: q = (4 pi n / lambda) sin(theta/2), Debye function (series limit, Guinier initial slope
-q^2 R_g^2/3, Kratky plateau 2/(q R_g)^2 -> 2), sphere and rod form factors (R_g = R sqrt(3/5), L/sqrt(12);
rod P -> pi/(qL)), Guinier and Ornstein-Zernike fit round trips, RPA blend structure factor at q = 0
(de Gennes 1979; Higgins & Benoit 1994)."""

import math

import pytest

from polyphys import scattering as sc


def test_scattering_vector_and_bragg():
    assert sc.scattering_vector(180.0, 0.5) == pytest.approx(4 * math.pi / 0.5)
    assert sc.scattering_vector(0.0, 0.5) == 0.0
    # light scattering at 90 degrees, 633 nm laser in water (n = 1.33)
    assert sc.scattering_vector(90.0, 633.0, 1.33) == pytest.approx(4 * math.pi * 1.33 / 633 * math.sin(math.pi / 4))
    assert sc.bragg_spacing(2 * math.pi / 30.0) == pytest.approx(30.0)


def test_debye_limits():
    assert sc.debye(0.0) == pytest.approx(1.0)
    assert sc.debye(0.5) == pytest.approx(0.8522, abs=1e-4)
    # series and closed form agree at the switch-over
    assert sc.debye(0.999e-3) == pytest.approx(sc.debye(1.001e-3), rel=1e-6)
    assert sc.debye(1e-7) == pytest.approx(1 - 1e-7 / 3, rel=1e-14)
    # large x: P -> 2/x
    assert sc.debye(1e4) == pytest.approx(2e-4, rel=1e-3)


def test_debye_matches_guinier_at_small_q():
    rg = 10.0
    for q in (0.005, 0.01, 0.02):
        assert sc.debye_form_factor(q, rg) == pytest.approx(sc.guinier(q, rg), rel=1e-3)
    # initial slope d P / d(q^2) = -R_g^2 / 3
    h = 1e-6
    slope = (sc.debye_form_factor(math.sqrt(h), rg) - 1.0) / h
    assert slope == pytest.approx(-(rg**2) / 3, rel=1e-3)


def test_kratky_plateau():
    assert sc.kratky(1.0, 10.0) == pytest.approx(2.0 * (1 - 1 / 100), rel=1e-6)
    assert sc.kratky(100.0, 10.0) == pytest.approx(2.0, rel=1e-5)
    assert sc.kratky(0.0, 10.0) == 0.0


def test_fractal_form_factor():
    assert sc.fractal_form_factor(0.05, 10.0) == 1.0
    assert sc.fractal_form_factor(1.0, 10.0) == pytest.approx(0.01)
    assert sc.fractal_form_factor(1.0, 10.0, nu=0.588) == pytest.approx(10 ** (-1 / 0.588))
    assert sc.fractal_form_factor(1.0, 10.0, nu=1.0) == pytest.approx(0.1)


def test_sphere_form_factor():
    assert sc.sphere_form_factor(0.0, 10.0) == 1.0
    assert sc.sphere_form_factor(0.1, 10.0) == pytest.approx(0.8163, abs=1e-4)
    # first zero at qR = 4.4934 (tan x = x)
    assert sc.sphere_form_factor(4.493409457909064 / 10.0, 10.0) == pytest.approx(0.0, abs=1e-20)
    # Guinier with R_g = R sqrt(3/5)
    rg = sc.sphere_radius_of_gyration(10.0)
    assert rg == pytest.approx(10.0 * math.sqrt(0.6))
    assert sc.sphere_form_factor(0.01, 10.0) == pytest.approx(sc.guinier(0.01, rg), rel=1e-5)


def test_rod_form_factor():
    L = 100.0
    assert sc.rod_form_factor(0.0, L) == 1.0
    rg = sc.rod_radius_of_gyration(L)
    assert rg == pytest.approx(L / math.sqrt(12))
    assert sc.rod_form_factor(0.002, L) == pytest.approx(sc.guinier(0.002, rg), rel=1e-5)
    # q L >> 1: P -> pi/(q L) - 2/(q L)^2
    for x in (100.0, 300.0, 1000.0):
        assert sc.rod_form_factor(x / L, L) == pytest.approx(math.pi / x - 2 / x**2, rel=1e-3)


def test_fit_guinier_round_trip():
    i0, rg = 250.0, 12.0
    qs = [0.01 * k for k in range(1, 9)]  # q R_g < 1
    intensities = [i0 * sc.guinier(q, rg) for q in qs]
    fit_i0, fit_rg = sc.fit_guinier(qs, intensities)
    assert fit_i0 == pytest.approx(i0)
    assert fit_rg == pytest.approx(rg)
    with pytest.raises(ValueError):
        sc.fit_guinier([0.01, 0.02], [1.0, 2.0])


def test_ornstein_zernike_and_fit():
    assert sc.ornstein_zernike(0.0, 5.0, 3.0) == pytest.approx(3.0)
    assert sc.ornstein_zernike(0.2, 5.0, 3.0) == pytest.approx(1.5)  # q xi = 1 halves S
    qs = [0.02 * k for k in range(1, 11)]
    data = [sc.ornstein_zernike(q, 7.5, 40.0) for q in qs]
    assert sc.fit_ornstein_zernike(qs, data) == pytest.approx((40.0, 7.5))


def test_rpa_blend():
    N, phi, rg = 100.0, 0.5, 4.0
    s0 = sc.rpa_blend_structure_factor(0.0, phi, N, N, 0.0, rg, rg)
    assert s0 == pytest.approx(phi * (1 - phi) * N)
    assert sc.rpa_blend_structure_factor(0.0, phi, N, N, 0.02, rg, rg) == math.inf  # chi_s = 2/N
    # S(q) decreases with q in a miscible blend
    assert sc.rpa_blend_structure_factor(0.5, phi, N, N, 0.01, rg, rg) < sc.rpa_blend_structure_factor(
        0.0, phi, N, N, 0.01, rg, rg
    )


def test_zimm_porod_contrast_and_lamellar_peaks():
    assert sc.zimm_inverse_form_factor(0.1, 10.0) == pytest.approx(1 + 1 / 3)
    # Zimm 1/P agrees with 1/Debye to O(q^2 R_g^2)
    assert 1 / sc.debye_form_factor(0.01, 10.0) == pytest.approx(sc.zimm_inverse_form_factor(0.01, 10.0), rel=1e-4)
    assert sc.porod(1.0, 0.1) == pytest.approx(2 * math.pi * 0.1)
    assert sc.porod(0.5, 0.1) / sc.porod(1.0, 0.1) == pytest.approx(16.0)
    assert sc.contrast_neutron(-0.374, 6.671) == pytest.approx((6.671 + 0.374) ** 2)
    peaks = sc.lamellar_peaks(20.0, 3)
    assert peaks == pytest.approx([2 * math.pi / 20 * k for k in (1, 2, 3)])
    assert sc.bragg_spacing(peaks[0]) == pytest.approx(20.0)


@pytest.mark.parametrize(
    "form_factor, size",
    [(sc.debye_form_factor, 10.0), (sc.sphere_form_factor, 10.0), (sc.rod_form_factor, 50.0)],
    ids=["coil", "sphere", "rod"],
)
def test_form_factors_normalised_and_bounded(form_factor, size):
    qs = [0.0] + [10 ** (k / 10) for k in range(-30, 11)]
    values = [form_factor(q, size) for q in qs]
    assert values[0] == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 + 1e-12 for v in values)
    # monotonic decrease up to q R_g ~ 1 (before any sphere oscillation)
    small = [v for q, v in zip(qs, values) if q * size < 1.0]
    assert all(a >= b for a, b in zip(small, small[1:]))


@pytest.mark.parametrize("rg", [2.0, 15.0, 60.0])
def test_guinier_fit_of_debye_data_recovers_rg(rg):
    # a Gaussian coil analysed in the Guinier range q R_g < 0.5 gives R_g within 1 %
    qs = [0.05 * k / rg for k in range(1, 11)]
    _, fit_rg = sc.fit_guinier(qs, [sc.debye_form_factor(q, rg) for q in qs])
    assert fit_rg == pytest.approx(rg, rel=0.01)
