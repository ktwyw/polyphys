"""Polyelectrolytes: Bjerrum length (0.71 nm in water at 25 degC), Debye length (0.304/sqrt(I [M]) nm),
Manning parameter of DNA (~4.2) and condensation (76 %), the OSF persistence length (l_OSF = 0.0324/I nm for
a fully condensed chain, A = l_B), electrostatic blobs and Donnan equilibria (Barrat & Joanny 1996; R&C 2003)."""

import math

import pytest

from polyphys import polyelectrolytes as pe
from polyphys.constants import R_GAS


def test_bjerrum_length_in_water():
    assert pe.bjerrum_length() == pytest.approx(0.71, abs=0.01)
    assert pe.bjerrum_length(298.15) == pytest.approx(0.7149, abs=1e-4)
    # l_B ~ 1/(eps_r T): in vacuum it is 56 nm at room temperature
    assert pe.bjerrum_length(298.15, 1.0) == pytest.approx(56.0, rel=0.01)
    assert pe.bjerrum_length(596.3) == pytest.approx(pe.bjerrum_length(298.15) / 2)


@pytest.mark.parametrize("ionic_strength", [1e-3, 0.01, 0.1, 1.0])
def test_debye_length_rule_of_thumb(ionic_strength):
    assert pe.debye_length(ionic_strength) == pytest.approx(0.304 / math.sqrt(ionic_strength), rel=2e-3)


def test_debye_length_errors_and_scaling():
    assert pe.debye_length(0.01) / pe.debye_length(1.0) == pytest.approx(10.0)
    for bad in (0.0, -0.1):
        with pytest.raises(ValueError):
            pe.debye_length(bad)


def test_ionic_strength():
    assert pe.ionic_strength([0.1, 0.1], [1, -1]) == pytest.approx(0.1)  # NaCl
    assert pe.ionic_strength([0.1, 0.2], [2, -1]) == pytest.approx(0.3)  # CaCl2: 3 c
    assert pe.ionic_strength([0.1, 0.1], [2, -2]) == pytest.approx(0.4)  # MgSO4: 4 c


def test_manning_parameter_of_dna():
    assert pe.manning_parameter(0.17) == pytest.approx(4.2, abs=0.05)
    assert pe.manning_parameter(pe.bjerrum_length()) == pytest.approx(1.0)


def test_condensed_fraction():
    assert pe.condensed_fraction(0.17) == pytest.approx(1 - 1 / pe.manning_parameter(0.17))
    assert pe.condensed_fraction(0.17) == pytest.approx(0.76, abs=0.01)
    # divalent counterions condense more: 1 - 1/(2 xi)
    assert pe.condensed_fraction(0.17, valence=2) == pytest.approx(1 - 1 / (2 * pe.manning_parameter(0.17)))
    # weakly charged chain (xi < 1): nothing condenses
    assert pe.condensed_fraction(2.0) == 0.0


def test_effective_charge_spacing():
    lb = pe.bjerrum_length()
    assert pe.effective_charge_spacing(0.17) == pytest.approx(lb)
    assert pe.effective_charge_spacing(2.0) == pytest.approx(2.0)


def test_osf_persistence_length():
    # condensed chain: l_OSF = 1 / (4 kappa^2 l_B) = 0.0324 / I nm
    for i in (0.001, 0.01, 0.1):
        assert pe.osf_persistence_length(0.17, i) == pytest.approx(0.0324 / i, rel=0.01)
    # l_OSF ~ 1/I
    assert pe.osf_persistence_length(0.17, 0.001) / pe.osf_persistence_length(0.17, 0.01) == pytest.approx(10.0)
    # DNA: 50 nm intrinsic plus a few nm at 10 mM salt
    lp = pe.total_persistence_length(50.0, 0.17, 0.01)
    assert lp == pytest.approx(50.0 + pe.osf_persistence_length(0.17, 0.01))
    assert 52.0 < lp < 55.0


def test_electrostatic_blob():
    b, f = 0.25, 0.1
    u = pe.bjerrum_length() / b
    xi, g = pe.electrostatic_blob(1000, b, f)
    assert g == pytest.approx((u * f**2) ** (-2 / 3))
    assert xi == pytest.approx(b * math.sqrt(g))
    # energy balance in the blob: l_B (g f)^2 / xi = 1 (one kT)
    assert pe.bjerrum_length() * (g * f) ** 2 / xi == pytest.approx(1.0)
    # a very short chain is smaller than one blob
    _, g_short = pe.electrostatic_blob(5, b, f)
    assert g_short == 5


def test_salt_free_chain_size():
    N, b, f = 1000, 0.25, 0.1
    xi, g = pe.electrostatic_blob(N, b, f)
    # R = (N / g) xi: a stretched string of blobs, linear in N
    assert pe.salt_free_chain_size(N, b, f) == pytest.approx(N / g * xi)
    assert pe.salt_free_chain_size(2 * N, b, f) == pytest.approx(2 * pe.salt_free_chain_size(N, b, f))
    # capped at the contour length
    assert pe.salt_free_chain_size(N, b, 1.0) == pytest.approx(N * b)


def test_donnan_limits():
    # no fixed charge: salt partitions equally
    assert pe.donnan_ratio(0.0, 0.1) == pytest.approx(1.0)
    assert pe.donnan_osmotic_pressure(0.0, 0.1) == pytest.approx(0.0)
    # c_s >> c_p: ratio -> 1 - c_p / (2 c_s)
    assert pe.donnan_ratio(0.01, 1.0) == pytest.approx(1 - 0.005, rel=1e-4)
    # salt-free: pressure of the counterions alone, c_p R T
    assert pe.donnan_osmotic_pressure(0.1, 1e-12) == pytest.approx(0.1e3 * R_GAS * 298.15, rel=1e-9)
    # salt exclusion: ratio^2 (1 + c_p/(c_s ratio)) = 1, i.e. c+ c- inside = c_s^2
    cp, cs = 0.2, 0.05
    r = pe.donnan_ratio(cp, cs)
    assert (r * cs) * (r * cs + cp) == pytest.approx(cs**2)
    assert r < 1.0
