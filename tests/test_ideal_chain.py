"""Ideal chains: characteristic ratios, Gaussian statistics (normalisation and moments by numerical
integration), radii of gyration, entropic springs and the Kratky-Porod worm-like chain limits."""

import math

import pytest

from polyphys import ideal_chain as ic
from polyphys.constants import K_B
from polyphys.polymers import POLYMERS
from polyphys.solvers import integrate


def test_freely_jointed_mean_square():
    assert ic.freely_jointed_mean_square(100, 0.154) == pytest.approx(100 * 0.154**2)


def test_freely_rotating_characteristic_ratio_tetrahedral():
    assert ic.freely_rotating_characteristic_ratio(68.0) == pytest.approx(2.2, abs=0.01)
    assert ic.freely_rotating_characteristic_ratio() == pytest.approx(2.2, abs=0.01)
    # exact tetrahedral angle cos theta = 1/3 gives C_inf = 2
    assert ic.freely_rotating_characteristic_ratio(math.degrees(math.acos(1 / 3))) == pytest.approx(2.0)
    assert ic.freely_rotating_characteristic_ratio(90.0) == pytest.approx(1.0)


def test_hindered_rotation_limits():
    assert ic.hindered_rotation_characteristic_ratio(0.0) == pytest.approx(ic.freely_rotating_characteristic_ratio())
    assert ic.hindered_rotation_characteristic_ratio(0.5) == pytest.approx(6.59, abs=0.01)
    assert ic.hindered_rotation_characteristic_ratio(0.5) > ic.hindered_rotation_characteristic_ratio(0.2)
    for bad in (-1.0, 1.0):
        with pytest.raises(ValueError):
            ic.hindered_rotation_characteristic_ratio(bad)


def test_mean_cos_torsion_and_trans_fraction():
    assert ic.mean_cos_torsion(1.0) == pytest.approx(1.0)
    assert ic.mean_cos_torsion(0.0) == pytest.approx(-0.5)
    assert ic.mean_cos_torsion(1 / 3) == pytest.approx(0.0)
    assert ic.trans_fraction(0.0, 300.0) == pytest.approx(1 / 3)
    assert ic.trans_fraction(10 * K_B * 300.0, 300.0) > 0.99
    with pytest.raises(ValueError):
        ic.mean_cos_torsion(1.5)


def test_characteristic_ratio_finite_approaches_c_inf_from_below():
    c_inf = ic.freely_rotating_characteristic_ratio()
    c10 = ic.characteristic_ratio_finite(10)
    c1000 = ic.characteristic_ratio_finite(1000)
    assert c10 < c1000 < c_inf
    assert c1000 == pytest.approx(c_inf, rel=1e-2)
    assert ic.characteristic_ratio_finite(1) == pytest.approx(1.0)


def test_kuhn_length_and_number_of_kuhn_monomers():
    b = ic.kuhn_length(9.5, 0.154)
    assert b == pytest.approx(9.5 * 0.154 / math.cos(math.radians(34.0)))
    assert ic.kuhn_length(9.5, 0.154, max_extension_factor=1.0) == pytest.approx(9.5 * 0.154)
    n_k = ic.number_of_kuhn_monomers(2000, 9.5, 0.154)
    assert n_k * b**2 == pytest.approx(9.5 * 2000 * 0.154**2)
    assert ic.number_of_kuhn_monomers(2000, 9.5, 0.154, b=b) == pytest.approx(n_k)


@pytest.mark.parametrize("N, b", [(50, 1.0), (100, 1.8), (1000, 0.5)])
def test_gaussian_pdf_normalisation_and_second_moment(N, b):
    r_max = 8 * b * math.sqrt(N)
    norm = integrate(lambda r: ic.end_to_end_radial_pdf(r, N, b), 0.0, r_max, n=4000)
    second = integrate(lambda r: r**2 * ic.end_to_end_radial_pdf(r, N, b), 0.0, r_max, n=4000)
    assert norm == pytest.approx(1.0, abs=1e-6)
    assert second == pytest.approx(N * b**2, rel=1e-6)


def test_gaussian_pdf_3d_value_at_origin():
    N, b = 100, 1.0
    assert ic.end_to_end_pdf(0.0, N, b) == pytest.approx((3 / (2 * math.pi * N * b**2)) ** 1.5)
    assert ic.end_to_end_pdf(0.0, N, b) > ic.end_to_end_pdf(5.0, N, b)
    assert ic.end_to_end_radial_pdf(0.0, N, b) == 0.0


def test_most_probable_and_mean_end_to_end():
    N, b = 100, 1.0
    r_star = ic.most_probable_end_to_end(N, b)
    assert r_star == pytest.approx(b * math.sqrt(2 * N / 3))
    # the radial pdf is maximal at r*
    assert ic.end_to_end_radial_pdf(r_star, N, b) > ic.end_to_end_radial_pdf(r_star * 1.05, N, b)
    assert ic.end_to_end_radial_pdf(r_star, N, b) > ic.end_to_end_radial_pdf(r_star * 0.95, N, b)
    mean = integrate(lambda r: r * ic.end_to_end_radial_pdf(r, N, b), 0.0, 80.0, n=4000)
    assert ic.mean_end_to_end(N, b) == pytest.approx(mean, rel=1e-6)
    assert ic.mean_end_to_end(N, b) < b * math.sqrt(N)


def test_probability_end_to_end_below_is_a_cdf():
    N, b = 100, 1.0
    assert ic.probability_end_to_end_below(0.0, N, b) == pytest.approx(0.0, abs=1e-12)
    assert ic.probability_end_to_end_below(100.0, N, b) == pytest.approx(1.0, abs=1e-9)
    cdf = integrate(lambda r: ic.end_to_end_radial_pdf(r, N, b), 0.0, 12.0, n=2000)
    assert ic.probability_end_to_end_below(12.0, N, b) == pytest.approx(cdf, rel=1e-6)


def test_radius_of_gyration_relations():
    N, b = 600, 1.0
    assert ic.radius_of_gyration_ideal(N, b) ** 2 * 6 == pytest.approx(N * b**2)
    assert ic.radius_of_gyration_ring(N, b) ** 2 * 12 == pytest.approx(N * b**2)
    # a 2-arm star is a linear chain of 2 N_arm monomers
    assert ic.radius_of_gyration_star(N / 2, b, 2) == pytest.approx(ic.radius_of_gyration_ideal(N, b))
    # at fixed total mass, more arms make a more compact molecule
    assert ic.radius_of_gyration_star(N / 8, b, 8) < ic.radius_of_gyration_star(N / 3, b, 3)


def test_entropic_spring_and_free_energy():
    N, b, T = 100, 1.0, 300.0
    k = ic.entropic_spring_constant(N, b, T)
    assert k == pytest.approx(3 * K_B * T / (N * (b * 1e-9) ** 2))
    assert round(k * 1e3, 4) == 0.1243
    assert ic.gaussian_force(10.0, N, b, T) == pytest.approx(k * 10e-9)
    assert ic.stretching_free_energy(10.0, N, b, T) == pytest.approx(0.5 * k * (10e-9) ** 2)
    assert ic.stretching_free_energy(0.0, N, b, T) == 0.0


def test_wlc_rod_limit():
    # L << l_p: <R^2> -> L^2
    assert ic.wlc_mean_square_end_to_end(0.1, 50.0) == pytest.approx(0.01, rel=1e-3)
    assert ic.wlc_mean_square_end_to_end(0.01, 50.0) == pytest.approx(1e-4, rel=1e-4)


def test_wlc_coil_limit():
    # L >> l_p: <R^2> -> 2 l_p L, i.e. Kuhn length b = 2 l_p
    assert ic.wlc_mean_square_end_to_end(1e5, 50.0) == pytest.approx(2 * 50.0 * 1e5, rel=1e-3)
    assert ic.wlc_mean_square_end_to_end(1000.0, 50.0) == pytest.approx(95000.0, rel=1e-6)


def test_wlc_radius_of_gyration_limits():
    # rod: R_g^2 = L^2 / 12; coil: R_g^2 = <R^2> / 6 = l_p L / 3
    assert ic.wlc_radius_of_gyration_squared(0.1, 50.0) == pytest.approx(0.01 / 12, rel=1e-2)
    assert ic.wlc_radius_of_gyration_squared(1e6, 50.0) == pytest.approx(50.0 * 1e6 / 3, rel=1e-3)
    lp, big_l = 50.0, 500.0
    assert ic.wlc_radius_of_gyration_squared(big_l, lp) < ic.wlc_mean_square_end_to_end(big_l, lp)


@pytest.mark.parametrize("L, regime", [(1.0, "rigid rod"), (100.0, "semiflexible"), (1e4, "flexible coil")])
def test_wlc_rigidity_regime(L, regime):
    assert ic.wlc_rigidity_regime(L, 50.0) == regime


def test_persistence_length_helpers():
    assert ic.persistence_length_from_kuhn(2.0) == 1.0
    kappa = 50.0 * K_B * 300.0  # J nm
    assert ic.persistence_length_from_bending_rigidity(kappa, 300.0) == pytest.approx(50.0)


def test_dna_constants():
    assert ic.dna_contour_length(1000) == pytest.approx(340.0)
    assert ic.DNA_PERSISTENCE_LENGTH == 50.0
    # lambda DNA: 48502 bp ~ 16.5 um
    assert ic.dna_contour_length(48502) == pytest.approx(16490.7, rel=1e-3)


def test_ideal_chain_object():
    ch = ic.IdealChain(N=1000, b=1.0)
    assert ch.end_to_end == pytest.approx(math.sqrt(1000))
    assert ch.radius_of_gyration == pytest.approx(math.sqrt(1000 / 6))
    assert ch.mean_square_end_to_end / ch.radius_of_gyration**2 == pytest.approx(6.0)
    assert ch.contour_length == 1000.0
    assert ch.pervaded_volume == pytest.approx(1000**1.5)
    assert ch.internal_volume_fraction == pytest.approx(1000**-0.5)
    assert ch.pdf(0.0) == ic.end_to_end_pdf(0.0, 1000, 1.0)
    assert ch.radial_pdf(10.0) == ic.end_to_end_radial_pdf(10.0, 1000, 1.0)
    assert ch.spring_constant(300.0) == ic.entropic_spring_constant(1000, 1.0, 300.0)
    assert ch.free_energy(5.0, 300.0) == ic.stretching_free_energy(5.0, 1000, 1.0, 300.0)
    sub = ch.subchain(100)
    assert sub.N == 100 and sub.b == 1.0


def test_ideal_chain_from_polymer_database():
    ch = ic.ideal_chain(POLYMERS["PE"], 1.0e5)
    assert ch.end_to_end == pytest.approx(36.1, abs=0.05)
    assert ch.N == pytest.approx(1e5 / 150.0)
    assert ch.b == 1.4
    assert ch.end_to_end == pytest.approx(POLYMERS["PE"].end_to_end_distance(1.0e5))
