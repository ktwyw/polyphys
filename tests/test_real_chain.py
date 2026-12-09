"""Real chains: excluded volume, solvent quality, Flory radius, thermal blobs, the Flory expansion
factor equation and the crossover logic of chain_size."""

import math

import pytest

from polyphys import real_chain as rc
from polyphys.constants import K_B
from polyphys.polymers import POLYMERS


@pytest.mark.parametrize("chi, v", [(0.0, 1.0), (0.25, 0.5), (0.5, 0.0), (1.0, -1.0)])
def test_excluded_volume_lattice(chi, v):
    assert rc.excluded_volume(chi, 1.0) == pytest.approx(v)
    assert rc.excluded_volume(chi, 2.0) == pytest.approx(8 * v)


def test_excluded_volume_from_theta_and_chi_from_theta():
    assert rc.excluded_volume_from_theta(1.0, 300.0, 300.0) == 0.0
    assert rc.excluded_volume_from_theta(1.0, 320.0, 300.0) == pytest.approx(0.0625)
    assert rc.excluded_volume_from_theta(1.0, 280.0, 300.0) < 0
    assert rc.chi_from_theta(300.0, 300.0) == pytest.approx(0.5)
    assert rc.chi_from_theta(300.0, 300.0, entropic_part=0.2) == pytest.approx(0.5)
    assert rc.chi_from_theta(600.0, 300.0) == pytest.approx(0.25)


@pytest.mark.parametrize(
    "chi, quality",
    [(0.0, "athermal"), (-0.1, "athermal"), (0.3, "good"), (0.5, "theta"), (0.505, "theta"), (0.8, "poor")],
)
def test_solvent_quality(chi, quality):
    assert rc.solvent_quality(chi) == quality


@pytest.mark.parametrize("quality, nu", [("good", 0.588), ("athermal", 0.588), ("theta", 0.5), ("melt", 0.5)])
def test_flory_exponent(quality, nu):
    assert rc.flory_exponent(quality) == pytest.approx(nu)


def test_flory_exponent_poor_and_error():
    assert rc.flory_exponent("poor") == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        rc.flory_exponent("bad")


def test_size_scaling():
    assert rc.size_scaling(100, 1.0, 0.5) == pytest.approx(10.0)
    assert rc.size_scaling(100, 2.0, 0.5, prefactor=0.5) == pytest.approx(10.0)


def test_flory_radius_athermal():
    assert rc.flory_radius(1000, 1.0, 1.0) == pytest.approx(1000**0.6)
    assert round(rc.flory_radius(1000, 1.0, 1.0), 1) == 63.1
    # scaling N^(3/5) and v^(1/5)
    assert rc.flory_radius(2000, 1.0, 1.0) / rc.flory_radius(1000, 1.0, 1.0) == pytest.approx(2**0.6)
    assert rc.flory_radius(1000, 1.0, 0.5) / rc.flory_radius(1000, 1.0, 1.0) == pytest.approx(0.5**0.2)
    with pytest.raises(ValueError):
        rc.flory_radius(1000, 1.0, 0.0)


def test_thermal_blob():
    assert rc.thermal_blob_size(1.0, 0.2) == pytest.approx(5.0)
    assert rc.thermal_blob_monomers(1.0, 0.2) == pytest.approx(25.0)
    assert rc.thermal_blob_size(1.0, 0.0) == math.inf
    assert rc.thermal_blob_monomers(1.0, 0.0) == math.inf
    # the blob is an ideal chain: xi_T = b sqrt(g_T)
    assert rc.thermal_blob_size(1.0, 0.2) == pytest.approx(math.sqrt(rc.thermal_blob_monomers(1.0, 0.2)))
    assert rc.thermal_blob_size(1.0, -0.2) == rc.thermal_blob_size(1.0, 0.2)


def test_globule_size():
    assert rc.globule_size(1000, 1.0, -1.0) == pytest.approx(10.0)
    assert rc.globule_size(8000, 1.0, -1.0) / rc.globule_size(1000, 1.0, -1.0) == pytest.approx(2.0)
    with pytest.raises(ValueError):
        rc.globule_size(1000, 1.0, 0.5)


def test_swelling_ratio_and_z():
    assert rc.swelling_ratio(1000, 1.0, 1.0) == pytest.approx(1000**0.1)
    assert rc.interpenetration_z(100, 1.0, 0.0) == 0.0
    assert rc.interpenetration_z(100, 1.0, 1.0) == pytest.approx((1.5 / math.pi) ** 1.5 * 10.0)


def test_expansion_factor():
    assert rc.expansion_factor(0.0) == pytest.approx(1.0)
    assert rc.expansion_factor(10.0) == pytest.approx(1.793, abs=1e-3)
    a = rc.expansion_factor(2.0, prefactor=4 / 3)
    assert a**5 - a**3 == pytest.approx(2.0 * 4 / 3, rel=1e-9)
    assert rc.expansion_factor(-0.1) < 1.0
    with pytest.raises(ValueError):
        rc.expansion_factor(-1.0)


def test_chain_size_regimes():
    theta = rc.chain_size(1000, 1.0, 0.5)
    assert theta.regime == "ideal (theta)"
    assert theta.size == pytest.approx(math.sqrt(1000))
    assert theta.radius_of_gyration == pytest.approx(theta.size / math.sqrt(6))
    good = rc.chain_size(1000, 1.0, 0.4)
    assert good.regime == "swollen coil"
    assert good.size == pytest.approx(45.7, abs=0.05)
    assert good.thermal_blob_monomers == pytest.approx(25.0)
    assert good.radius_of_gyration == pytest.approx(good.size / 2.5)
    short = rc.chain_size(10, 1.0, 0.4)
    assert short.regime == "ideal (short chain)"
    assert short.size == pytest.approx(math.sqrt(10))
    poor = rc.chain_size(1000, 1.0, 0.8)
    assert poor.regime == "globule"
    assert poor.size == pytest.approx(rc.globule_size(1000, 1.0, rc.excluded_volume(0.8, 1.0)))
    assert poor.radius_of_gyration == pytest.approx(poor.size / math.sqrt(6))
    assert poor.size < theta.size < good.size
    assert poor.radius_of_gyration < theta.radius_of_gyration < good.radius_of_gyration


def test_polymer_chain_size_uses_database():
    ps = POLYMERS["PS"]
    cs = rc.polymer_chain_size(ps, 1.0e5, 0.5)
    assert cs.N == pytest.approx(ps.kuhn_segments(1.0e5))
    assert cs.b == ps.kuhn_length
    assert cs.size == pytest.approx(ps.end_to_end_distance(1.0e5))


def test_tension_blob_size():
    assert rc.tension_blob_size(1e-12, 300.0) == pytest.approx(4.14, abs=0.01)
    assert rc.tension_blob_size(2e-12, 300.0) == pytest.approx(0.5 * rc.tension_blob_size(1e-12, 300.0))


def test_pincus_extension_scaling():
    N, b, T = 1000, 1.0, 300.0
    f1, f2 = 1e-13, 2e-13
    ratio = rc.pincus_extension(N, b, f2, T) / rc.pincus_extension(N, b, f1, T)
    assert ratio == pytest.approx(2 ** (1 / 0.588 - 1))
    # at f = kT/b the extension reaches the contour length
    assert rc.pincus_extension(N, b, K_B * T / (b * 1e-9), T) == pytest.approx(N * b)
    # theta chain (nu = 1/2): linear in force
    assert rc.pincus_extension(N, b, f2, T, nu=0.5) / rc.pincus_extension(N, b, f1, T, nu=0.5) == pytest.approx(2.0)


def test_number_of_tension_blobs():
    N, b, T = 1000, 1.0, 300.0
    f = K_B * T / (b * 1e-9)  # blob = one monomer -> N blobs
    assert rc.number_of_tension_blobs(N, b, f, T) == pytest.approx(N)
    assert rc.number_of_tension_blobs(N, b, f / 10, T) < N
