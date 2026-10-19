"""Rubber elasticity: affine G = nu kT = rho RT/M_x, phantom = affine (1 - 2/f), neo-Hookean uniaxial and
biaxial stresses (small-strain E = 3G, stored energy = work), Mooney-Rivlin fit round trip, Langevin
finite extensibility -> neo-Hookean for N -> infinity, and Flory-Rehner swelling round trips (R&C ch. 7;
Treloar 1975; Flory & Rehner 1943)."""

import math

import pytest

from polyphys import rubber as ru
from polyphys.constants import K_B, N_A, R_GAS
from polyphys.solvers import integrate


def test_affine_modulus():
    assert ru.affine_modulus(1e26, 300.0) == pytest.approx(1e26 * K_B * 300.0)
    assert ru.affine_modulus(1e26, 300.0) / 1e6 == pytest.approx(0.414, abs=1e-3)


@pytest.mark.parametrize("f", [3, 4, 6, 10])
def test_phantom_equals_affine_times_one_minus_two_over_f(f):
    assert ru.phantom_modulus(1e26, 300.0, f) == pytest.approx(ru.affine_modulus(1e26, 300.0) * (1 - 2 / f))


def test_phantom_validation_and_limits():
    with pytest.raises(ValueError):
        ru.phantom_modulus(1e26, 300.0, 2)
    # f -> infinity: junctions pinned, phantom -> affine
    assert ru.phantom_modulus(1e26, 300.0, 10**9) == pytest.approx(ru.affine_modulus(1e26, 300.0))


def test_modulus_from_mx_and_strand_density_agree():
    rho, mx, t = 0.97, 5000.0, 300.0
    g = ru.modulus_from_mx(rho, mx, t)
    assert g == pytest.approx(rho * 1e3 * R_GAS * t / (mx * 1e-3))
    assert g == pytest.approx(ru.affine_modulus(ru.strand_density_from_mx(rho, mx), t))
    assert ru.modulus_from_mx(rho, mx, t, phantom_f=4) == pytest.approx(g / 2)
    assert ru.strand_density_from_mx(rho, mx) == pytest.approx(rho * 1e6 / mx * N_A)


@pytest.mark.parametrize("f", [None, 3, 4])
def test_mx_and_strand_density_round_trips(f):
    rho, mx, t = 0.95, 8000.0, 320.0
    g = ru.modulus_from_mx(rho, mx, t, phantom_f=f)
    assert ru.mx_from_modulus(rho, g, t, phantom_f=f) == pytest.approx(mx)
    nu = ru.strand_density_from_modulus(g, t, phantom_f=f)
    assert nu == pytest.approx(ru.strand_density_from_mx(rho, mx))


def test_youngs_modulus_and_entanglements():
    assert ru.youngs_modulus(1e6) == pytest.approx(3e6)
    assert ru.entanglement_contribution(0.9, 3000.0, 300.0) == pytest.approx(
        0.8 * ru.modulus_from_mx(0.9, 3000.0, 300.0)
    )


def test_uniaxial_stress():
    g = 4e5
    assert ru.uniaxial_stress(1.0, g) == 0.0
    assert ru.uniaxial_stress(2.0, g) == pytest.approx(g * (2 - 0.25))
    assert ru.uniaxial_stress(2.0, g, true_stress=True) == pytest.approx(g * (4 - 0.5))
    # true stress = engineering stress x lambda (incompressible)
    assert ru.uniaxial_stress(1.7, g, True) == pytest.approx(1.7 * ru.uniaxial_stress(1.7, g))
    # compression gives negative stress
    assert ru.uniaxial_stress(0.8, g) < 0
    # small strain: sigma = 3 G epsilon = E epsilon
    eps = 1e-6
    assert ru.uniaxial_stress(1 + eps, g) / eps == pytest.approx(ru.youngs_modulus(g), rel=1e-5)
    with pytest.raises(ValueError):
        ru.uniaxial_stress(0.0, g)


@pytest.mark.parametrize("stretch", [0.5, 0.9, 1.0, 1.3, 3.0, 6.0])
def test_stretch_for_stress_round_trip(stretch):
    g = 5e5
    assert ru.stretch_for_stress(ru.uniaxial_stress(stretch, g), g) == pytest.approx(stretch, rel=1e-9)


def test_stored_energy_equals_work():
    # integral of sigma_eng d lambda = W(lambda) with lambdas (lam, lam^-1/2, lam^-1/2)
    g, lam = 3e5, 2.5
    work = integrate(lambda x: ru.uniaxial_stress(x, g), 1.0, lam, n=400)
    w = ru.network_free_energy([lam, lam**-0.5, lam**-0.5], g)
    assert work == pytest.approx(w, rel=1e-9)
    assert ru.network_free_energy([1.0, 1.0, 1.0], g) == 0.0
    # equibiaxial stretch: W' = 2 x biaxial engineering stress per direction
    lam_b = 1.5
    w_b = lambda x: ru.network_free_energy([x, x, x**-2], g)  # noqa: E731
    h = 1e-6
    assert (w_b(lam_b + h) - w_b(lam_b - h)) / (2 * h) == pytest.approx(2 * ru.equibiaxial_stress(lam_b, g))


def test_shear_and_mooney_rivlin():
    assert ru.shear_stress(0.2, 1e5) == pytest.approx(2e4)
    # C2 = 0 is neo-Hookean with G = 2 C1
    assert ru.mooney_rivlin_stress(2.0, 1e5, 0.0) == pytest.approx(ru.uniaxial_stress(2.0, 2e5))
    assert ru.mooney_reduced_stress(2.0, ru.uniaxial_stress(2.0, 2e5)) == pytest.approx(2e5)


def test_fit_mooney_rivlin_round_trip():
    c1, c2 = 1.5e5, 0.6e5
    lams = [1.1, 1.3, 1.6, 2.0, 2.5, 3.0]
    stresses = [ru.mooney_rivlin_stress(lam, c1, c2) for lam in lams]
    assert ru.fit_mooney_rivlin(lams, stresses) == pytest.approx((c1, c2))


def test_finite_extensibility():
    g = 1e5
    # long strands: Langevin chain -> neo-Hookean
    assert ru.finite_extensibility_stress(2.0, g, 1e6) == pytest.approx(ru.uniaxial_stress(2.0, g), rel=1e-3)
    # short strands stiffen
    assert ru.finite_extensibility_stress(2.0, g, 10) > ru.uniaxial_stress(2.0, g)
    assert ru.maximum_stretch(25) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        ru.finite_extensibility_stress(5.0, g, 25)


def test_thermoelasticity():
    assert ru.force_temperature_coefficient(1.0, 300.0) == pytest.approx(1 / 300)
    # stretching to lambda = 3: W = (G/2)(9 + 2/3 - 3), dT = W / (rho c_p)
    dt = ru.adiabatic_temperature_rise(3.0, 1e6, 1.0, 1900.0, 300.0)
    assert dt == pytest.approx(0.5e6 * (9 + 2 / 3 - 3) / (1e3 * 1900.0))
    assert 1.0 < dt < 2.5  # a rubber band warms by about a kelvin


def test_flory_rehner_residual_and_equilibrium():
    chi, nu, v1 = 0.4, 100.0, 1e-4
    r = ru.equilibrium_swelling(chi, nu, v1)
    assert ru.flory_rehner_residual(r.volume_fraction, chi, nu, v1) == pytest.approx(0.0, abs=1e-12)
    assert r.volume_fraction == pytest.approx(0.1687, abs=1e-4)
    assert r.swelling_ratio == pytest.approx(1 / r.volume_fraction)
    assert r.strand_density == pytest.approx(nu * N_A)
    assert r.Mx is None
    # a denser network or worse solvent swells less
    assert ru.equilibrium_swelling(chi, 400.0, v1).volume_fraction > r.volume_fraction
    assert ru.equilibrium_swelling(0.6, nu, v1).volume_fraction > r.volume_fraction


@pytest.mark.parametrize("chi, nu", [(0.3, 50.0), (0.45, 200.0), (0.7, 500.0)])
def test_flory_rehner_round_trip(chi, nu):
    v1 = 1.06e-4  # toluene
    phi = ru.equilibrium_swelling(chi, nu, v1).volume_fraction
    assert ru.crosslink_density_from_swelling(phi, chi, v1) == pytest.approx(nu, rel=1e-8)


def test_swelling_mx_and_errors():
    r = ru.equilibrium_swelling(0.4, 200.0, 1e-4, density=1.0)
    assert r.Mx == pytest.approx(1e3 / 200.0 * 1e3)  # rho / nu in g/mol
    with pytest.raises(ValueError):
        ru.equilibrium_swelling(0.6, 0.0, 1e-4)


def test_swelling_scaling_and_swollen_modulus():
    assert ru.swelling_scaling(1000) / ru.swelling_scaling(100) == pytest.approx(10**0.8)
    assert ru.modulus_of_swollen_gel(1e6, 1.0) == pytest.approx(1e6)
    assert ru.modulus_of_swollen_gel(1e6, 0.125) == pytest.approx(5e5)
    assert math.isclose(ru.swelling_scaling(1.0), 1.0)
