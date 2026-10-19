"""Polymerisation statistics against textbook closed forms (Carothers, Flory-Stockmayer, Mayo, Mayo-Lewis)."""

import math

import pytest

from polyphys import polymerization as pz


@pytest.mark.parametrize("p, expected", [(0.0, 1.0), (0.5, 2.0), (0.9, 10.0), (0.99, 100.0), (0.999, 1000.0)])
def test_carothers_stoichiometric(p, expected):
    assert pz.carothers(p) == pytest.approx(expected)


def test_carothers_imbalance():
    assert pz.carothers(0.99, r=0.98) == pytest.approx(50.0, rel=1e-3)
    assert pz.carothers(1.0, r=0.98) == pytest.approx(99.0)
    assert pz.step_growth_limit(0.9) == pytest.approx(19.0)
    assert pz.carothers(1.0, r=1.0) == math.inf


@pytest.mark.parametrize("p, r", [(-0.1, 1.0), (1.1, 1.0), (0.5, 0.0), (0.5, 1.5)])
def test_carothers_rejects_bad_input(p, r):
    with pytest.raises(ValueError):
        pz.carothers(p, r)


@pytest.mark.parametrize("xn, r", [(10.0, 1.0), (100.0, 1.0), (50.0, 0.98), (2.5, 0.5)])
def test_conversion_for_degree_round_trip(xn, r):
    p = pz.conversion_for_degree(xn, r)
    assert pz.carothers(p, r) == pytest.approx(xn)


def test_conversion_for_degree_errors():
    with pytest.raises(ValueError):
        pz.conversion_for_degree(0.5)
    with pytest.raises(ValueError):
        pz.conversion_for_degree(200.0, r=0.98)  # limit is 99


def test_monofunctional_ratio():
    assert pz.monofunctional_ratio(1.0, 1.0) == pytest.approx(1.0)
    assert pz.monofunctional_ratio(1.0, 1.0, 0.1) == pytest.approx(2.0 / 2.2)


@pytest.mark.parametrize("f", [3, 4, 6])
def test_gel_point_flory_stockmayer(f):
    assert pz.gel_point(f) == pytest.approx(1.0 / math.sqrt(f - 1))
    assert pz.gel_point(f, r=0.8) == pytest.approx(1.0 / math.sqrt(0.8 * (f - 1)))
    assert pz.gel_point_af(f) == pytest.approx(1.0 / (f - 1))


def test_gel_point_with_rho_reduces_to_linear_case():
    # rho -> 0: no branching units carry A groups, p_c -> 1
    assert pz.gel_point(3, rho=0.0) == pytest.approx(1.0)
    assert pz.gel_point(3, rho=0.5) > pz.gel_point(3, rho=1.0)


def test_gel_point_rejects_low_functionality():
    with pytest.raises(ValueError):
        pz.gel_point(2)
    with pytest.raises(ValueError):
        pz.gel_point_af(2)


def test_flory_fractions_are_normalised():
    p = 0.9
    n = sum(pz.flory_number_fraction(x, p) for x in range(1, 2000))
    w = sum(pz.flory_weight_fraction(x, p) for x in range(1, 2000))
    assert n == pytest.approx(1.0)
    assert w == pytest.approx(1.0)
    # the weight distribution peaks near x = -1/ln p
    peak = max(range(1, 200), key=lambda x: pz.flory_weight_fraction(x, p))
    assert peak == pytest.approx(-1 / math.log(p), abs=1.0)


def test_step_growth_time_kinetics():
    k, c0 = 1e-3, 2.0
    t = pz.step_growth_time(k, c0, 0.9, catalysed=True)
    assert 1 / (1 - 0.9) == pytest.approx(1 + k * c0 * t)
    t3 = pz.step_growth_time(k, c0, 0.9, catalysed=False)
    assert 1 / (1 - 0.9) ** 2 == pytest.approx(1 + 2 * k * c0**2 * t3)


def test_radical_rate_and_chain_length():
    kp, kt, kd, m, i, f = 300.0, 1e7, 1e-5, 5.0, 0.01, 0.6
    rp = pz.radical_rate(kp, kt, kd, m, i, f)
    assert rp == pytest.approx(kp * m * math.sqrt(f * kd * i / kt))
    nu = pz.kinetic_chain_length(kp, kt, kd, m, i, f)
    assert nu == pytest.approx(kp * m / (2 * math.sqrt(f * kd * kt * i)))
    # nu = R_p / R_i with R_i = 2 f k_d [I]
    assert nu == pytest.approx(rp / (2 * f * kd * i))
    # doubling [I] raises the rate by sqrt 2 and halves nu by sqrt 2
    assert pz.radical_rate(kp, kt, kd, m, 2 * i, f) / rp == pytest.approx(math.sqrt(2))
    assert pz.kinetic_chain_length(kp, kt, kd, m, 2 * i, f) / nu == pytest.approx(1 / math.sqrt(2))


def test_degree_from_kinetic_chain_length():
    assert pz.degree_from_kinetic_chain_length(100.0) == 100.0
    assert pz.degree_from_kinetic_chain_length(100.0, "combination") == 200.0
    with pytest.raises(ValueError):
        pz.degree_from_kinetic_chain_length(100.0, "other")


def test_mayo_equation():
    assert pz.mayo(1000.0) == pytest.approx(1000.0)
    xn = pz.mayo(1000.0, c_m=1e-4, c_s=1e-3, solvent_ratio=2.0, c_i=0.05, initiator_ratio=0.01)
    assert 1 / xn == pytest.approx(1e-3 + 1e-4 + 2e-3 + 5e-4)
    assert xn < 1000.0


def test_half_life_and_arrhenius():
    assert pz.half_life(math.log(2.0)) == pytest.approx(1.0)
    assert pz.arrhenius(1e10, 0.0, 300.0) == pytest.approx(1e10)
    assert pz.arrhenius(1e10, 50e3, 300.0) == pytest.approx(1e10 * math.exp(-50e3 / (8.314462618 * 300.0)))
    assert pz.arrhenius(1e10, 50e3, 350.0) > pz.arrhenius(1e10, 50e3, 300.0)


def test_living_polymerisation():
    assert pz.living_degree(1.0, 0.01) == pytest.approx(100.0)
    assert pz.living_degree(1.0, 0.01, 0.5) == pytest.approx(50.0)
    assert pz.living_dispersity(100.0) == pytest.approx(1 + 99 / 1e4)
    assert pz.living_dispersity(1.0) == 1.0


@pytest.mark.parametrize("f1", [0.0, 0.2, 0.5, 0.8, 1.0])
def test_mayo_lewis_ideal_copolymer(f1):
    # r1 = r2 = 1: copolymer composition equals the feed
    assert pz.mayo_lewis(f1, 1.0, 1.0) == pytest.approx(f1)


def test_mayo_lewis_alternating_and_limits():
    assert pz.mayo_lewis(0.3, 0.0, 0.0) == pytest.approx(0.5)
    assert pz.mayo_lewis(0.0, 0.5, 0.5) == 0.0
    assert pz.mayo_lewis(1.0, 0.5, 0.5) == 1.0
    with pytest.raises(ValueError):
        pz.mayo_lewis(1.2, 1.0, 1.0)


def test_azeotrope():
    f1 = pz.azeotrope(0.5, 0.5)
    assert f1 == pytest.approx(0.5)
    assert pz.mayo_lewis(f1, 0.5, 0.5) == pytest.approx(f1)
    f1 = pz.azeotrope(0.2, 0.6)
    assert pz.mayo_lewis(f1, 0.2, 0.6) == pytest.approx(f1)
    assert pz.azeotrope(1.0, 1.0) is None  # denominator zero
    assert pz.azeotrope(2.0, 0.5) is None  # outside (0, 1)


@pytest.mark.parametrize(
    "r1, r2, kind",
    [(0.01, 0.02, "alternating"), (0.5, 0.5, "random with alternating tendency"), (1.0, 1.0, "ideal (random)")],
)
def test_copolymer_type(r1, r2, kind):
    assert pz.copolymer_type(r1, r2) == kind


def test_copolymer_type_blocky():
    assert pz.copolymer_type(2.0, 2.0) == "blocky"


def test_mean_sequence_lengths():
    n1, n2 = pz.mean_sequence_lengths(0.5, 1.0, 1.0)
    assert n1 == pytest.approx(2.0) and n2 == pytest.approx(2.0)
    n1, n2 = pz.mean_sequence_lengths(0.5, 0.0, 0.0)
    assert n1 == 1.0 and n2 == 1.0


def test_composition_drift_ideal_feed_is_constant():
    rows = pz.composition_drift(0.3, 1.0, 1.0, 0.9, steps=200)
    assert rows[0][0] == 0.0
    assert rows[-1][0] == pytest.approx(0.9, rel=1e-6)
    assert all(abs(f1 - 0.3) < 1e-9 for _, f1, _ in rows)


def test_composition_drift_enriches_feed_in_less_reactive_monomer():
    # r1 = 2, r2 = 0.5: monomer 1 is consumed faster, so f1 decreases with conversion
    rows = pz.composition_drift(0.5, 2.0, 0.5, 0.8, steps=500)
    f1s = [f1 for _, f1, _ in rows]
    assert f1s[-1] < f1s[0]
    assert all(b <= a + 1e-12 for a, b in zip(f1s[:-1], f1s[1:]))


def test_q_e_scheme_and_feed_inverse():
    r1, r2 = pz.reactivity_ratios_from_q_e(1.0, -0.8, 0.74, 0.4)  # styrene / MMA
    assert 0.3 < r1 < 0.8 and 0.3 < r2 < 0.8
    f1 = pz.feed_for_composition(0.6, r1, r2)
    assert pz.mayo_lewis(f1, r1, r2) == pytest.approx(0.6, abs=1e-6)
    with pytest.raises(ValueError):
        pz.feed_for_composition(1.0, r1, r2)
