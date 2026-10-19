"""Polymer blends and block copolymers: Flory-Huggins critical points (symmetric blend chi_c = 2/N), the exact
symmetric-blend binodal chi N = ln[phi/(1-phi)]/(2 phi - 1), spinodal curvature, Helfand-Tagami interfaces and
Leibler's mean-field RPA for diblocks ((chi N)_s = 10.495 and q* R_g = 1.946 at f = 1/2, Leibler 1980)."""

import math

import pytest

from polyphys import blends as bl
from polyphys import scattering as sc
from polyphys.constants import K_B


@pytest.mark.parametrize("N", [10, 100, 1000, 1e4])
def test_symmetric_blend_critical_point(N):
    assert bl.critical_chi(N, N) == pytest.approx(2.0 / N)
    assert bl.critical_composition(N, N) == pytest.approx(0.5)


def test_asymmetric_blend_critical_point():
    NA, NB = 100.0, 400.0
    assert bl.critical_chi(NA, NB) == pytest.approx(0.5 * (1 / 10 + 1 / 20) ** 2)
    assert bl.critical_composition(NA, NB) == pytest.approx(20 / 30)
    # polymer solution limit (N_B = 1): chi_c -> 1/2 as N -> infinity
    assert bl.critical_chi(1e8, 1.0) == pytest.approx(0.5, abs=1e-3)


def test_spinodal_chi_and_second_derivative_vanish_together():
    NA, NB, phi = 200.0, 50.0, 0.3
    chi_s = bl.blend_spinodal_chi(phi, NA, NB)
    assert chi_s == pytest.approx(0.5 * (1 / (NA * phi) + 1 / (NB * (1 - phi))))
    assert bl.second_derivative(phi, NA, NB, chi_s) == pytest.approx(0.0, abs=1e-12)
    # the analytical curvature equals the numerical second derivative of the free energy
    chi, h = 0.02, 1e-4
    f = lambda p: bl.blend_free_energy(p, NA, NB, chi)  # noqa: E731
    numerical = (f(phi + h) - 2 * f(phi) + f(phi - h)) / h**2
    assert bl.second_derivative(phi, NA, NB, chi) == pytest.approx(numerical, rel=1e-5)


@pytest.mark.parametrize("chi_n", [2.5, 3.0, 4.0])
def test_symmetric_binodal_matches_exact_solution(chi_n):
    N = 100.0
    lo, hi = bl.blend_binodal(N, N, chi_n / N)
    assert lo + hi == pytest.approx(1.0, abs=1e-6)
    assert math.log(hi / (1 - hi)) / (2 * hi - 1) == pytest.approx(chi_n, rel=1e-6)
    s_lo, s_hi = bl.blend_spinodal(N, N, chi_n / N)
    assert lo < s_lo < 0.5 < s_hi < hi
    # spinodal of a symmetric blend: chi N = 1 / (2 phi (1 - phi))
    assert 1 / (2 * s_hi * (1 - s_hi)) == pytest.approx(chi_n, rel=1e-6)


def test_miscibility_and_missing_binodal():
    assert bl.is_miscible(100, 100, 0.019)
    assert not bl.is_miscible(100, 100, 0.021)
    assert bl.blend_binodal(100, 100, 0.019) is None


def test_decomposition_mechanism():
    N, chi = 100.0, 0.03
    lo, hi = bl.blend_binodal(N, N, chi)
    s_lo, _ = bl.blend_spinodal(N, N, chi)
    assert bl.decomposition_mechanism(0.5, N, N, chi) == "unstable (spinodal decomposition)"
    assert bl.decomposition_mechanism(0.5 * (lo + s_lo), N, N, chi) == "metastable (nucleation and growth)"
    assert bl.decomposition_mechanism(0.5 * lo, N, N, chi) == "stable"
    assert bl.decomposition_mechanism(0.5, N, N, 0.01) == "stable"


def test_phase_diagram_tables():
    rows = bl.phase_diagram(100, 100, [0.01, 0.025, 0.03])
    assert len(rows) == 2  # chi = 0.01 is below chi_c = 0.02
    for _chi, b_lo, b_hi, s_lo, s_hi in rows:
        assert b_lo < s_lo < s_hi < b_hi
    t_rows = bl.temperature_phase_diagram(100, 100, 0.0, 3.0, [100.0, 140.0, 160.0])
    assert [r[0] for r in t_rows] == [100.0, 140.0]  # T_c = 150 K (UCST)


def test_critical_temperature_ucst_and_lcst():
    assert bl.critical_temperature(100, 100, 0.0, 3.0) == pytest.approx(150.0)
    # LCST: chi = A + B/T with B < 0 reaches chi_c on heating
    t_lcst = bl.critical_temperature(100, 100, 0.1, -20.0)
    assert 0.1 - 20.0 / t_lcst == pytest.approx(0.02)
    assert bl.critical_temperature(100, 100, 0.05, 0.0) is None


def test_blend_rpa_structure_factor():
    N, phi, chi, b = 100.0, 0.5, 0.0, 1.0
    # at q = 0 and chi = 0: S(0) = [1/(phi N) + 1/((1-phi) N)]^-1 = phi (1-phi) N
    assert bl.rpa_structure_factor(0.0, phi, N, N, chi, b) == pytest.approx(phi * (1 - phi) * N)
    # de Gennes: 1/S(0) = 1/S_0(0) - 2 chi; diverges at the spinodal
    assert 1 / bl.rpa_structure_factor(0.0, phi, N, N, 0.01, b) == pytest.approx(4 / N - 0.02)
    assert bl.rpa_structure_factor(0.0, phi, N, N, 0.02, b) == math.inf
    # equals the scattering-module RPA with R_g = b sqrt(N/6)
    rg = b * math.sqrt(N / 6)
    q = 0.3
    assert bl.rpa_structure_factor(q, 0.3, N, N, 0.01, b) == pytest.approx(
        sc.rpa_blend_structure_factor(q, 0.3, N, N, 0.01, rg, rg)
    )


def test_interfacial_width_and_tension():
    assert bl.interfacial_width(0.04, 0.7) == pytest.approx(2 * 0.7 / math.sqrt(0.24))
    gamma = bl.interfacial_tension(0.04, 0.7, 0.17, 450.0)
    assert gamma == pytest.approx(0.7e-9 * K_B * 450.0 / 0.17e-27 * math.sqrt(0.04 / 6))
    assert 1e-3 < gamma < 5e-3  # a few mN/m, as for PS/PMMA
    # width ~ chi^-1/2, tension ~ chi^1/2
    assert bl.interfacial_width(0.01, 1.0) / bl.interfacial_width(0.04, 1.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        bl.interfacial_width(0.0, 1.0)


def test_finite_chain_interface_is_broader():
    w_inf = bl.interfacial_width(0.05, 1.0)
    assert bl.finite_chain_interfacial_width(0.05, 1.0, 1e9) == pytest.approx(w_inf, rel=1e-6)
    assert bl.finite_chain_interfacial_width(0.05, 1.0, 100) > w_inf


def test_leibler_symmetric_values():
    assert bl.leibler_spinodal(0.5) == pytest.approx(10.495, abs=1e-3)
    assert math.sqrt(bl.leibler_peak_position(0.5)) == pytest.approx(1.946, abs=1e-3)
    assert bl.order_disorder_chi_n(0.5) == pytest.approx(bl.leibler_spinodal(0.5))


def test_leibler_spinodal_symmetric_in_f_and_minimal_at_half():
    for f in (0.2, 0.3, 0.4):
        assert bl.leibler_spinodal(f) == pytest.approx(bl.leibler_spinodal(1 - f), rel=1e-6)
        assert bl.leibler_spinodal(f) > bl.leibler_spinodal(0.5)
    assert bl.leibler_spinodal(0.2) > bl.leibler_spinodal(0.3) > bl.leibler_spinodal(0.4)
    for bad in (0.0, 1.0, 1.2):
        with pytest.raises(ValueError):
            bl.leibler_spinodal(bad)


def test_leibler_F_limits():
    # F diverges at q -> 0 (incompressibility: no long-wavelength composition fluctuations)
    assert bl.leibler_F(1e-4, 0.5) > 1e4
    # ... as 1/x, without the round-off of the closed-form g_1 at tiny x
    assert 1e-6 * bl.leibler_F(1e-6, 0.5) == pytest.approx(1e-8 * bl.leibler_F(1e-8, 0.5), rel=1e-4)
    # the small-x series of g_1 joins the closed form continuously and tends to f^2
    assert bl._g1(0.5, 1.999e-3) == pytest.approx(bl._g1(0.5, 2.001e-3), rel=1e-5)
    assert bl._g1(0.5, 1e-12) == pytest.approx(0.25)
    assert bl._g1(1.0, 1e-9) == pytest.approx(1.0)


def test_diblock_structure_factor_peaks_at_q_star():
    N, b, f, chi = 100.0, 1.0, 0.5, 0.08
    rg = b * math.sqrt(N / 6)
    q_star = math.sqrt(bl.leibler_peak_position(f)) / rg
    s_star = bl.diblock_structure_factor(q_star, f, N, chi, b)
    assert s_star > bl.diblock_structure_factor(0.7 * q_star, f, N, chi, b)
    assert s_star > bl.diblock_structure_factor(1.3 * q_star, f, N, chi, b)
    assert bl.diblock_structure_factor(q_star, f, N, 0.11, b) == math.inf  # chi N = 11 > 10.495


def test_morphology_sequence():
    assert bl.morphology(0.1) == "spheres (BCC)"
    assert bl.morphology(0.2) == "cylinders (hexagonal)"
    assert bl.morphology(0.3) == "gyroid"
    assert bl.morphology(0.5) == "lamellae"
    assert bl.morphology(0.8) == bl.morphology(0.2)
    assert bl.morphology(0.5, chi_n=8.0) == "disordered"
    assert bl.morphology(0.5, chi_n=20.0) == "lamellae"


def test_segregation_regime():
    assert bl.segregation_regime(5.0) == "disordered"
    assert bl.segregation_regime(20.0) == "weak segregation"
    assert bl.segregation_regime(100.0) == "strong segregation"


def test_lamellar_period_scaling():
    d1 = bl.lamellar_period(1000, 0.1, 0.7)
    assert bl.lamellar_period(8000, 0.1, 0.7) / d1 == pytest.approx(4.0)  # N^(2/3)
    assert bl.lamellar_period(1000, 6.4, 0.7) / d1 == pytest.approx(2.0)  # chi^(1/6)
    # weak segregation: d = 2 pi R_g / 1.946 ~ N^(1/2)
    assert bl.weak_segregation_period(600, 1.0) == pytest.approx(2 * math.pi * 10.0 / 1.9456, rel=1e-3)


def test_diblock_dataclass():
    weak = bl.Diblock(N=200, f=0.5, chi=0.1, b=1.0)
    assert weak.chi_n == pytest.approx(20.0)
    assert weak.regime == "weak segregation"
    assert weak.morphology == "lamellae"
    assert weak.period == pytest.approx(bl.weak_segregation_period(200, 1.0))
    strong = bl.Diblock(N=1000, f=0.5, chi=0.1, b=1.0)
    assert strong.regime == "strong segregation"
    assert strong.period == pytest.approx(bl.lamellar_period(1000, 0.1, 1.0))
    disordered = bl.Diblock(N=100, f=0.5, chi=0.05, b=1.0)
    assert disordered.morphology == "disordered"
    assert disordered.structure_factor(0.3) == pytest.approx(bl.diblock_structure_factor(0.3, 0.5, 100, 0.05, 1.0))
