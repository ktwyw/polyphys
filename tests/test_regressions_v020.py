"""Regression tests for v0.2.0 physics, numerical stability, database, and CLI fixes."""

from __future__ import annotations

import dataclasses
import importlib.util
import math

import pytest

from polyphys import (
    POLYMERS,
    GeneralizedMaxwell,
    Maxwell,
    blends,
    characterization,
    cli,
    crystallization,
    dynamics,
    ideal_chain,
    molar_mass,
    polyelectrolytes,
    polymerization,
    real_chain,
    rubber,
    scattering,
    single_chain,
    solutions,
    viscoelasticity,
)
from polyphys.constants import K_B, R_GAS


def test_strong_segregation_and_asymmetric_binodals():
    # Symmetric strong segregation (chi * N = 50 and 100) previously hit 1 - 1e-16
    lo50, hi50 = solutions.binodal_symmetric(1000.0, 0.05)
    assert lo50 == pytest.approx(math.exp(-50.0), rel=1e-6)
    assert hi50 == pytest.approx(1.0, abs=1e-15)
    b_blend = blends.blend_binodal(1000.0, 1000.0, 0.05)
    assert b_blend[0] == pytest.approx(lo50, rel=1e-9)

    # Asymmetric strong segregation where BOTH branches are within 1e-20 of 0 and 1
    lo_asym, hi_asym = solutions.binodal(2000.0, 0.05, 1000.0)
    assert 0.0 < lo_asym < 1e-20
    assert hi_asym == pytest.approx(1.0, abs=1e-15)

    # Swapped component order (N_B > N_A) must be symmetric with (N_A > N_B)
    a_lo, a_hi = solutions.binodal(1000.0, 0.8, 1.0)
    b_lo, b_hi = solutions.binodal(1.0, 0.8, 1000.0)
    assert b_lo == pytest.approx(1.0 - a_hi, rel=1e-9)
    assert b_hi == pytest.approx(1.0 - a_lo, abs=1e-12)


def test_spinodal_compositions_no_cancellation():
    phi_c, chi_c = solutions.critical_point(500.0, 200.0)
    lo, hi = solutions.spinodal_compositions(500.0, chi_c * (1.0 + 1e-10), 200.0)
    assert lo < phi_c < hi
    lo_strong, hi_strong = solutions.spinodal_compositions(1000.0, 20.0, 1000.0)
    assert lo_strong == pytest.approx(1.0 / 40000.0, rel=1e-4)
    assert hi_strong == pytest.approx(1.0 - lo_strong, rel=1e-12)


@pytest.mark.parametrize("ratio", [1e-2, 1e-3, 1e-4, 1e-5, 1e-6])
def test_wlc_rigid_rod_asymptotics(ratio):
    lp = 50.0
    length = lp * ratio
    rg2 = ideal_chain.wlc_radius_of_gyration_squared(length, lp)
    r2 = ideal_chain.wlc_mean_square_end_to_end(length, lp)
    assert 0.0 < rg2 < length**2 / 12.0
    assert 0.0 < r2 < length**2
    assert rg2 / (length**2 / 12.0) == pytest.approx(1.0 - ratio / 5.0 + ratio**2 / 30.0 - ratio**3 / 210.0, rel=1e-10)
    assert r2 / length**2 == pytest.approx(1.0 - ratio / 3.0 + ratio**2 / 12.0 - ratio**3 / 60.0, rel=1e-10)
    assert ideal_chain.wlc_radius_of_gyration_squared(0.0, lp) == 0.0
    assert ideal_chain.wlc_mean_square_end_to_end(0.0, lp) == 0.0


def test_polyelectrolytes_zero_charge_weak_floor_permittivity_and_donnan():
    xi0, g0 = polyelectrolytes.electrostatic_blob(100.0, 1.0, 0.0)
    assert (xi0, g0) == (10.0, 100.0)
    assert polyelectrolytes.salt_free_chain_size(100.0, 1.0, 0.0) == pytest.approx(10.0)
    assert polyelectrolytes.salt_free_chain_size(100.0, 1.0, 1e-4) == pytest.approx(10.0)
    with pytest.raises(ValueError):
        polyelectrolytes.electrostatic_blob(100.0, 1.0, -0.1)

    # Permittivity propagation: lower dielectric constant -> longer Bjerrum length -> stronger condensation
    assert polyelectrolytes.condensed_fraction(0.5, relative_permittivity=40.0) > polyelectrolytes.condensed_fraction(
        0.5, relative_permittivity=78.4
    )
    assert polyelectrolytes.osf_persistence_length(
        1.0, 0.01, relative_permittivity=40.0
    ) != polyelectrolytes.osf_persistence_length(1.0, 0.01, relative_permittivity=78.4)

    # Donnan zero-salt and tiny-polyion regimes
    assert polyelectrolytes.donnan_ratio(1.0, 0.0) == 0.0
    assert polyelectrolytes.donnan_ratio(0.0, 0.0) == 1.0
    assert polyelectrolytes.donnan_ratio(1e6, 1.0) == pytest.approx(1e-6, rel=1e-6)
    p_tiny = polyelectrolytes.donnan_osmotic_pressure(1e-9, 1.0, 298.15)
    expected_tiny = R_GAS * 298.15 * (1e-18 / 4.0) * 1e3
    assert p_tiny == pytest.approx(expected_tiny, rel=1e-12)


@pytest.mark.parametrize("k", [0.25, 0.5, 1.0, 10.0, 100.0, 400.0])
def test_schulz_zimm_narrow_and_broad_moments(k):
    mn_target = 2.5e4
    dist = molar_mass.schulz_zimm(mn_target, k)
    assert dist.Mn == pytest.approx(mn_target, rel=2e-3)
    assert dist.dispersity == pytest.approx(1.0 + 1.0 / k, rel=2e-3)
    assert dist.Mz / dist.Mw == pytest.approx((k + 2.0) / (k + 1.0), rel=3e-3)


def test_scattering_form_factors_small_and_large_q():
    # Unified debye(x) at tiny x
    for x in (1e-8, 1e-6, 1e-4):
        assert characterization.debye(x) == scattering.debye(x)
        assert characterization.debye(x) == pytest.approx(1.0 - x / 3.0 + x**2 / 12.0, rel=1e-12)

    # Sphere form factor Guinier curvature without exceeding 1.0
    for qr in (1e-5, 1e-4, 1.01e-4, 1e-3):
        ps = scattering.sphere_form_factor(qr, 1.0)
        assert ps < 1.0
        assert ps == pytest.approx(1.0 - qr**2 / 5.0, rel=1e-5)

    # Thin-rod form factor at small and huge qL (previously aliased by 4.32x at qL = 1e4)
    for ql in (1e-4, 1e-3, 1e-2):
        pr = scattering.rod_form_factor(ql, 1.0)
        assert pr == pytest.approx(1.0 - ql**2 / 36.0, rel=1e-4)
    for ql in (100.0, 1000.0, 10000.0):
        pr = scattering.rod_form_factor(ql, 1.0)
        assert pr * ql / math.pi == pytest.approx(1.0 - 2.0 / (math.pi * ql), abs=2e-4)


def test_globule_rg_continuity_across_thermal_blob():
    # At chi = 0.6, v = -0.2 b^3 -> g_T = 25
    just_below = real_chain.chain_size(25.0, 1.0, 0.6)
    just_above = real_chain.chain_size(25.0001, 1.0, 0.6)
    assert just_below.regime == "ideal (short chain)"
    assert just_above.regime == "globule"
    assert just_above.radius_of_gyration == pytest.approx(just_below.radius_of_gyration, rel=1e-4)


def test_fjc_free_energy_exact_and_high_force_wlc():
    n, b, t = 100.0, 1.0, 300.0
    # Compare exact analytical FJC work at x / (N b) = 0.99 against fine midpoint integration of fjc_force
    x = 99.0
    m = 4000
    h = x / m
    num_work = sum(single_chain.fjc_force((i + 0.5) * h, n, b, t) for i in range(m)) * h * 1e-9
    assert single_chain.fjc_free_energy(x, n, b, t) == pytest.approx(num_work, rel=1e-5)
    assert single_chain.fjc_free_energy(99.999, n, b, t) > single_chain.fjc_free_energy(99.9, n, b, t)
    with pytest.raises(ValueError):
        single_chain.fjc_free_energy(100.0, n, b, t)

    # High-force WLC extension
    ext = single_chain.wlc_extension(1e-8, 1000.0, 50.0, 300.0)
    assert ext == pytest.approx(single_chain.wlc_high_force_extension(1e-8, 1000.0, 50.0, 300.0), rel=1e-4)


def test_broseta_interfacial_width_and_extreme_leibler():
    w_inf = blends.interfacial_width(0.04, 0.7)
    w_n = blends.finite_chain_interfacial_width(0.04, 0.7, 100.0)
    assert w_n == pytest.approx(w_inf / math.sqrt(1.0 - 2.0 * math.log(2.0) / 4.0), rel=1e-12)
    with pytest.raises(ValueError):
        blends.finite_chain_interfacial_width(0.04, 0.7, 20.0)  # chi * N = 0.8 < 2 ln 2
    assert blends.leibler_spinodal(0.05) > 100.0


def test_rubber_guards_and_extreme_swelling():
    for bad_f in (0, 1, 2):
        with pytest.raises(ValueError):
            rubber.modulus_from_mx(0.97, 5000.0, 300.0, phantom_f=bad_f)
        with pytest.raises(ValueError):
            rubber.mx_from_modulus(0.97, 1e5, 300.0, phantom_f=bad_f)
        with pytest.raises(ValueError):
            rubber.strand_density_from_modulus(1e5, 300.0, phantom_f=bad_f)
    with pytest.raises(ValueError):
        rubber.finite_extensibility_stress(0.05, 1e5, 10.0)  # x2 = 1 / sqrt(0.5) > 1
    with pytest.raises(ValueError):
        rubber.finite_extensibility_stress(0.0, 1e5, 10.0)

    # Very lightly crosslinked gel (phi < 1e-3) and heavily crosslinked network
    sw_lo = rubber.equilibrium_swelling(0.4, 1e-2, 1e-4)
    assert 0.0 < sw_lo.volume_fraction < 1e-2
    assert rubber.crosslink_density_from_swelling(sw_lo.volume_fraction, 0.4, 1e-4) == pytest.approx(1e-2, rel=1e-3)


def test_rouse_msd_continuity_exact_modes_and_entangled_guard():
    r = dynamics.Rouse(N=100, b=1.0, zeta=1e-11, temperature=300.0)
    assert r.mean_square_displacement(r.tau_0 * (1.0 - 1e-12)) == pytest.approx(
        r.mean_square_displacement(r.tau_0), rel=1e-9
    )
    # Short-time limit of exact chain-averaged mode sum is 6 (k_B T / zeta) t
    t_short = 1e-5 * r.tau_0
    assert r.monomer_msd_exact(t_short) == pytest.approx(6.0 * K_B * 300.0 / 1e-11 * t_short * 1e18, rel=1e-3)
    # Long-time limit is 6 D_R t + (1/3) N b^2 (for large N)
    t_long = 20.0 * r.tau_R
    assert r.monomer_msd_exact(t_long) == pytest.approx(
        6.0 * r.D * t_long * 1e18 + (1.0 / 3.0) * r.N * r.b**2, rel=5e-3
    )

    no_me = dataclasses.replace(POLYMERS["PS"], entanglement_mass=None)
    melt = dynamics.EntangledMelt(no_me, 1e5, 433.15, 1e-9)
    with pytest.raises(ValueError, match="No entanglement data"):
        _ = melt.plateau_modulus


def test_viscoelastic_zero_frequency_and_solid_compliance():
    m = Maxwell(1e5, 0.5)
    assert math.isinf(m.tan_delta(0.0))

    sls0 = viscoelasticity.StandardLinearSolid(0.0, 1e5, 0.5)
    assert math.isinf(sls0.retardation_time)
    assert math.isinf(sls0.tan_delta(0.0))
    assert sls0.creep_compliance(1.0) == pytest.approx(m.creep_compliance(1.0))

    gm_liq = GeneralizedMaxwell([1e5, 2e4], [0.5, 5.0])
    assert gm_liq.complex_viscosity(0.0) == pytest.approx(gm_liq.zero_shear_viscosity)

    gm_sol = GeneralizedMaxwell([1e5, 2e4], [0.5, 5.0], G_e=2.5e4)
    assert math.isinf(gm_sol.complex_viscosity(0.0))
    assert gm_sol.steady_state_compliance == pytest.approx(1.0 / 2.5e4)


def test_polymerization_crystallization_and_pdms_bond_length():
    assert polymerization.mayo_lewis(0.0, 0.0, 0.0) == 0.0
    assert polymerization.mayo_lewis(1.0, 0.0, 0.0) == 1.0
    assert polymerization.mean_sequence_lengths(0.0, 0.5, 0.5) == (1.0, math.inf)
    assert polymerization.mean_sequence_lengths(1.0, 0.5, 0.5) == (math.inf, 1.0)
    with pytest.raises(ValueError):
        polymerization.gel_point(3, r=0.0)
    with pytest.raises(ValueError):
        polymerization.gel_point(3, rho=-0.1)

    av = crystallization.Avrami(1e-2, 0.5)
    assert math.isinf(av.rate(0.0))
    assert crystallization.Avrami(1e-2, 1.0).rate(0.0) == pytest.approx(1e-2)
    assert crystallization.Avrami(1e-2, 2.0).rate(0.0) == 0.0
    ts = [0.0, 5.0, 10.0, 20.0]
    fs = [0.0] + [crystallization.Avrami(1e-3, 2.5).fraction(t) for t in ts[1:]]
    fitted = crystallization.fit_avrami(ts, fs)
    assert fitted.n == pytest.approx(2.5)
    with pytest.raises(ValueError):
        crystallization.fit_hoffman_weeks([380.0, 390.0], [390.0, 405.0])  # slope = 1.5 >= 1

    assert POLYMERS["PDMS"].bond_length == pytest.approx(0.164)


@pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="needs numpy")
def test_simulation_weighted_sem_bessel_correction():
    from polyphys import simulation

    confs = [simulation.freely_jointed_chain(30, seed=i) for i in range(10)]
    unweighted = simulation.sample_statistics(confs)
    uniform_w = simulation.sample_statistics(confs, weights=[2.5] * len(confs))
    assert uniform_w.mean_r2 == pytest.approx(unweighted.mean_r2)
    assert uniform_w.sem_r2 == pytest.approx(unweighted.sem_r2)
    assert uniform_w.sem_rg2 == pytest.approx(unweighted.sem_rg2)
    single_eff = simulation.sample_statistics(confs[:2], weights=[1.0, 0.0])
    assert math.isnan(single_eff.sem_r2)


def test_cli_step_full_conversion_and_case_insensitive_visc(capsys):
    assert cli.main(["step", "-p", "1.0"]) == 0
    out_step = capsys.readouterr().out
    assert "inf" in out_step.lower()

    assert cli.main(["visc", "-p", "ps", "-s", "thf", "-M", "1e5"]) == 0
    out_visc = capsys.readouterr().out
    assert "PS in THF" in out_visc

    assert cli.main(["visc", "-p", "pdms", "-s", "TOLUENE", "-M", "1e5"]) == 0
    out_pdms = capsys.readouterr().out
    assert "PDMS in toluene" in out_pdms
