"""Flory-Huggins solutions: free energy, chemical potentials, spinodal, critical point, binodal (against
the exact symmetric-blend binodal and equal chemical potentials), osmotic pressure and semidilute scaling."""

import math

import pytest

from polyphys import solutions as so
from polyphys.constants import K_B, N_A, R_GAS


def _numerical_derivative(func, x, h=1e-6):
    return (func(x + h) - func(x - h)) / (2 * h)


def test_free_energy_of_mixing_values():
    # N = 1 and chi = 0: ideal mixing entropy of a regular solution
    phi = 0.3
    ideal = phi * math.log(phi) + (1 - phi) * math.log(1 - phi)
    assert so.free_energy_of_mixing(phi, 1.0, 0.0) == pytest.approx(ideal)
    assert so.free_energy_of_mixing(phi, 1.0, 1.0) == pytest.approx(ideal + phi * (1 - phi))
    assert so.free_energy_of_mixing(0.5, 100.0, 0.0) < 0
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError):
            so.free_energy_of_mixing(bad, 100.0, 0.5)


def test_solvent_chemical_potential_is_derivative_of_free_energy():
    # mu_s / kT = f - phi f'(phi) for the solvent (N_B = 1)
    N, chi, phi = 100.0, 0.5, 0.1
    f = so.free_energy_of_mixing(phi, N, chi)
    df = _numerical_derivative(lambda p: so.free_energy_of_mixing(p, N, chi), phi)
    assert so.solvent_chemical_potential(phi, N, chi) == pytest.approx(f - phi * df, abs=1e-8)
    assert so.solvent_chemical_potential(0.1, 100, 0.5) == pytest.approx(-0.00136, abs=5e-6)


def test_polymer_chemical_potential_is_derivative_of_free_energy():
    # mu_p / kT = N [f + (1 - phi) f'(phi)]
    N, chi, phi = 100.0, 0.5, 0.1
    f = so.free_energy_of_mixing(phi, N, chi)
    df = _numerical_derivative(lambda p: so.free_energy_of_mixing(p, N, chi), phi)
    assert so.polymer_chemical_potential(phi, N, chi) == pytest.approx(N * (f + (1 - phi) * df), rel=1e-6)


def test_spinodal_chi():
    assert so.spinodal_chi(0.1, 100) == pytest.approx(0.6056, abs=5e-5)
    assert so.spinodal_chi(0.5, 1.0) == pytest.approx(2.0)  # regular solution: chi_c = 2
    assert so.spinodal_chi(0.5, 100, 100) == pytest.approx(0.02)


@pytest.mark.parametrize("N", [1.0, 10.0, 100.0, 1e4])
def test_critical_point_formulas(N):
    phi_c, chi_c = so.critical_point(N)
    assert phi_c == pytest.approx(1 / (1 + math.sqrt(N)))
    assert chi_c == pytest.approx(0.5 * (1 + 1 / math.sqrt(N)) ** 2)
    # the critical point sits at the minimum of the spinodal
    assert so.spinodal_chi(phi_c, N) == pytest.approx(chi_c)
    assert so.spinodal_chi(phi_c * 1.1, N) > chi_c
    assert so.spinodal_chi(phi_c * 0.9, N) > chi_c


def test_critical_point_blend():
    phi_c, chi_c = so.critical_point(100, 100)
    assert phi_c == pytest.approx(0.5) and chi_c == pytest.approx(0.02)
    phi_c, chi_c = so.critical_point(400, 100)
    assert phi_c == pytest.approx(10 / 30)
    assert chi_c == pytest.approx(0.5 * (1 / 20 + 1 / 10) ** 2)


def test_spinodal_compositions():
    assert so.spinodal_compositions(100, 0.6) is None
    lo, hi = so.spinodal_compositions(100, 0.7)
    assert 0 < lo < 1 / 11 < hi < 1
    assert so.spinodal_chi(lo, 100) == pytest.approx(0.7, rel=1e-8)
    assert so.spinodal_chi(hi, 100) == pytest.approx(0.7, rel=1e-8)


def test_binodal_docstring_values():
    lo, hi = so.binodal(100, 0.7)
    assert lo == pytest.approx(0.0015, abs=5e-5)
    assert hi == pytest.approx(0.3714, abs=5e-5)
    assert so.binodal(100, 0.6) is None


@pytest.mark.parametrize("N, chi", [(100, 0.65), (100, 0.7), (1000, 0.6), (20, 1.0)])
def test_binodal_has_equal_chemical_potentials(N, chi):
    lo, hi = so.binodal(N, chi)
    sp = so.spinodal_compositions(N, chi)
    assert lo < sp[0] < sp[1] < hi
    assert so.solvent_chemical_potential(lo, N, chi) == pytest.approx(
        so.solvent_chemical_potential(hi, N, chi), abs=1e-9
    )
    assert so.polymer_chemical_potential(lo, N, chi) == pytest.approx(
        so.polymer_chemical_potential(hi, N, chi), rel=1e-7
    )


@pytest.mark.parametrize("N, chi", [(100, 0.025), (100, 0.03), (1000, 0.004), (50, 0.1)])
def test_binodal_symmetric_blend_matches_exact(N, chi):
    lo, hi = so.binodal(N, chi, N)
    lo_ex, hi_ex = so.binodal_symmetric(N, chi)
    assert lo == pytest.approx(lo_ex, rel=1e-6)
    assert hi == pytest.approx(hi_ex, rel=1e-6)
    assert lo + hi == pytest.approx(1.0)
    # the exact relation chi N = ln(phi/(1-phi)) / (2 phi - 1)
    assert math.log(hi_ex / (1 - hi_ex)) / (2 * hi_ex - 1) == pytest.approx(chi * N, rel=1e-9)


def test_binodal_symmetric_docstring_and_miscible():
    assert so.binodal_symmetric(100, 0.025)[1] == pytest.approx(0.8552, abs=5e-5)
    assert so.binodal_symmetric(100, 0.02) is None
    assert so.binodal_symmetric(100, 0.01) is None


def test_flory_huggins_object():
    fh = so.FloryHuggins(100, 0.7)
    assert fh.critical_point == so.critical_point(100)
    assert not fh.is_miscible
    assert so.FloryHuggins(100, 0.5).is_miscible
    assert fh.spinodal() == so.spinodal_compositions(100, 0.7)
    assert fh.binodal() == so.binodal(100, 0.7)
    assert fh.free_energy(0.1) == so.free_energy_of_mixing(0.1, 100, 0.7)
    assert fh.solvent_chemical_potential(0.1) == so.solvent_chemical_potential(0.1, 100, 0.7)
    assert fh.osmotic_pressure(0.1, 300.0, 0.1) == so.osmotic_pressure_fh(0.1, 100, 0.7, 300.0, 0.1)


def test_lever_rule():
    fh = so.FloryHuggins(100, 0.7)
    lo, hi = fh.binodal()
    mid = 0.5 * (lo + hi)
    res = fh.phase_fractions(mid)
    assert res[0] == lo and res[1] == hi
    assert res[2] == pytest.approx(0.5) and res[3] == pytest.approx(0.5)
    assert fh.phase_fractions(0.9) is None
    assert so.FloryHuggins(100, 0.5).phase_fractions(0.1) is None


def test_osmotic_pressure_fh_ideal_limit_is_van_t_hoff():
    # dilute, chi = 0: Pi -> (kT / v_s) phi / N = kT n_chains
    N, phi, T, v = 100.0, 1e-4, 300.0, 0.1
    pi = so.osmotic_pressure_fh(phi, N, 0.0, T, v)
    assert pi == pytest.approx(K_B * T / (v * 1e-27) * phi / N, rel=1e-2)
    # at the theta point the second-order term vanishes: Pi closer to ideal than at chi = 0
    assert abs(so.osmotic_pressure_fh(0.05, N, 0.5, T, v) - K_B * T / (v * 1e-27) * 0.05 / N) < abs(
        so.osmotic_pressure_fh(0.05, N, 0.0, T, v) - K_B * T / (v * 1e-27) * 0.05 / N
    )


def test_site_volume_from_molar_volume():
    assert so.site_volume_from_molar_volume(108.0) == pytest.approx(0.1793, abs=5e-5)
    assert so.site_volume_from_molar_volume(18.0) == pytest.approx(18e-6 / N_A * 1e27)


def test_virial_osmotic_pressure_van_t_hoff():
    c, M, T = 10.0, 1.0e5, 298.15
    pi = so.virial_osmotic_pressure(c, M, T)
    assert pi == pytest.approx(R_GAS * T * c / (M * 1e-3))
    assert round(pi, 1) == 247.9
    pi2 = so.virial_osmotic_pressure(c, M, T, A2=5e-4)
    assert pi2 == pytest.approx(R_GAS * T * c * (1 / (M * 1e-3) + 5e-4 * c))
    assert so.reduced_osmotic_pressure(c, M, T, 5e-4) == pytest.approx(pi2 / (R_GAS * T * c))


def test_second_virial_ps_toluene():
    a2 = so.second_virial_fh(0.44, 1 / 1050.0, 106.3e-6)
    assert 4e-4 < a2 < 6e-4
    assert so.second_virial_fh(0.5, 1 / 1050.0, 106.3e-6) == 0.0
    assert so.second_virial_fh(0.6, 1 / 1050.0, 106.3e-6) < 0


def test_second_virial_from_excluded_volume():
    assert so.second_virial_from_excluded_volume(0.0, 720.0) == 0.0
    a2 = so.second_virial_from_excluded_volume(1.0, 720.0)
    assert a2 == pytest.approx(N_A * 1e-27 / (2 * 0.72**2))


def test_fit_virial_recovers_parameters():
    M, A2, T = 2.0e5, 3e-4, 298.15
    cs = [1.0, 2.0, 4.0, 8.0]
    ps = [so.virial_osmotic_pressure(c, M, T, A2) for c in cs]
    m_fit, a2_fit = so.fit_virial(cs, ps, T)
    assert m_fit == pytest.approx(M, rel=1e-8)
    assert a2_fit == pytest.approx(A2, rel=1e-8)
    with pytest.raises(ValueError):
        so.fit_virial([1.0, 2.0], [-1.0, -2.0], T)


def test_overlap_concentration():
    assert so.overlap_concentration(1.0e5, 10.0) == pytest.approx(39.64, abs=0.01)
    assert so.overlap_concentration(1.0e5, 20.0) == pytest.approx(39.64 / 8, abs=0.01)
    assert so.overlap_volume_fraction(100, 1.0, 10.0) == pytest.approx(0.1)
    assert so.overlap_volume_fraction_scaling(100, 0.5) == pytest.approx(0.1)
    assert so.overlap_volume_fraction_scaling(1000, 0.588) == pytest.approx(1000 ** (1 - 3 * 0.588))


def test_concentration_regime():
    assert so.concentration_regime(1.0, 10.0) == "dilute"
    assert so.concentration_regime(20.0, 10.0) == "semidilute"
    assert so.concentration_regime(200.0, 10.0, 100.0) == "concentrated"
    assert so.concentration_regime(200.0, 10.0) == "semidilute"


def test_semidilute_scaling_functions():
    assert so.correlation_length(0.1, 0.01, 20.0) == pytest.approx(3.4, abs=0.05)
    assert so.correlation_length(0.001, 0.01, 20.0) == 20.0
    # theta solvent: xi ~ phi^-1
    assert so.correlation_length(0.1, 0.01, 20.0, nu=0.5) == pytest.approx(2.0)
    assert so.monomers_per_blob(0.1, 0.01, 1000, nu=0.5) == pytest.approx(10.0)
    assert so.monomers_per_blob(0.001, 0.01, 1000) == 1000
    # ideal chains do not shrink; good-solvent chains shrink with exponent -0.12
    assert so.semidilute_chain_size(0.1, 0.01, 20.0, nu=0.5) == pytest.approx(20.0)
    assert so.semidilute_chain_size(0.1, 0.01, 20.0) == pytest.approx(20.0 * 10 ** (-(0.176) / (2 * 0.764)))
    assert so.semidilute_chain_size(0.001, 0.01, 20.0) == 20.0


def test_semidilute_osmotic_pressure_exponent():
    assert so.osmotic_pressure_exponent() == pytest.approx(2.31, abs=0.005)
    assert so.osmotic_pressure_exponent(0.5) == pytest.approx(3.0)
    T, b = 300.0, 1.0
    ratio = so.semidilute_osmotic_pressure(0.2, b, T) / so.semidilute_osmotic_pressure(0.1, b, T)
    assert ratio == pytest.approx(2 ** so.osmotic_pressure_exponent())
    assert so.semidilute_osmotic_pressure(1.0, b, T) == pytest.approx(K_B * T / 1e-27)


def test_volume_fraction_conversions():
    assert so.volume_fraction(105.0, 1.05) == pytest.approx(0.1)
    assert so.mass_concentration(0.1, 1.05) == pytest.approx(105.0)
    assert so.mass_concentration(so.volume_fraction(42.0, 0.97), 0.97) == pytest.approx(42.0)


def test_theta_temperature():
    assert so.theta_temperature(0.2035, 91.2) == pytest.approx(91.2 / 0.2965)
    assert so.theta_temperature(0.0, 150.0) == pytest.approx(300.0)
    with pytest.raises(ValueError):
        so.theta_temperature(0.5, 100.0)
