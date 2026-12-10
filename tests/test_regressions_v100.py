"""Regression and falsifiability tests for v1.0.0 physics, numerical solvers, and plotting."""

from __future__ import annotations

import importlib.util
import math

import pytest

import polyphys
from polyphys import (
    GeneralizedMaxwell,
    blends,
    characterization,
    constants,
    crystallization,
    dynamics,
    glass_transition,
    molar_mass,
    polyelectrolytes,
    polymerization,
    real_chain,
    rubber,
    scattering,
    solutions,
    solvers,
    units,
    viscoelasticity,
)


def test_boltzmann_superposition_fast_modes_and_passive_nnls_prony():
    # Fast mode tau_min = 1e-4 s integrated out to t = 10 s and 100 s (1e5 - 1e6 tau_min)
    gm_fast = GeneralizedMaxwell([1e5], [1e-4])
    hist = gm_fast.stress_history([0.0, 10.0, 100.0], lambda _t: 1.0)
    assert hist[0] == 0.0
    assert hist[1] == pytest.approx(10.0, rel=1e-6)
    assert hist[2] == pytest.approx(10.0, rel=1e-6)

    # Active-set Lawson-Hanson NNLS Prony fit on stretched-exponential KWW decay
    t_data = [10.0 ** (-4.0 + 0.15 * i) for i in range(41)]
    g_data = [1.0e6 * math.exp(-((t / 0.1) ** 0.45)) for t in t_data]
    taus = [10.0**k for k in range(-5, 3)]
    fitted = viscoelasticity.fit_prony(t_data, g_data, taus)
    assert all(g >= 0.0 for g in fitted.moduli)
    rmse = math.sqrt(sum((fitted.relaxation_modulus(t) - g) ** 2 for t, g in zip(t_data, g_data)) / len(t_data))
    assert rmse < 7000.0  # active-set NNLS improves on post-hoc clipping (~7796 Pa)


def test_binodal_near_critical_high_m_and_swapped_strong_segregation():
    # High-M solution near critical point must never return negative volume fractions
    n_high = 1.0e9
    phi_c, chi_c = solutions.critical_point(n_high)
    b_lo, b_hi = solutions.binodal(n_high, chi_c + 1e-5)
    s_lo, s_hi = solutions.spinodal_compositions(n_high, chi_c + 1e-5)
    assert 0.0 < b_lo < s_lo < phi_c < s_hi < b_hi < 1.0

    # N_B > N_A strong segregation stays strictly inside open interval (0, 1)
    lo_sw, hi_sw = solutions.binodal(10.0, 0.56, 1000.0)
    assert 0.0 < lo_sw < hi_sw < 1.0
    assert math.isfinite(solutions.free_energy_of_mixing(hi_sw, 10.0, 0.56, 1000.0))


def test_leibler_odt_guard_and_asymmetric_diblock_period():
    assert blends.order_disorder_chi_n(0.5) == pytest.approx(10.495, abs=1e-3)
    with pytest.raises(ValueError, match="f = 0.5"):
        blends.order_disorder_chi_n(0.3)
    assert blends.order_disorder_chi_n(0.3, spinodal_proxy=True) == pytest.approx(blends.leibler_spinodal(0.3))
    d_sym = blends.Diblock(N=1000.0, f=0.5, chi=0.1, b=1.0).period
    d_asym = blends.Diblock(N=1000.0, f=0.25, chi=0.1, b=1.0).period
    assert d_asym != pytest.approx(d_sym)


def test_even_parity_on_scattering_and_cox_merz():
    for q in (0.05, 0.4, 3.0):
        assert scattering.sphere_form_factor(-q, 10.0) == pytest.approx(scattering.sphere_form_factor(q, 10.0))
        assert scattering.rod_form_factor(-q, 25.0) == pytest.approx(scattering.rod_form_factor(q, 25.0))
        assert scattering.kratky(-q, 8.0) == pytest.approx(scattering.kratky(q, 8.0))
        assert scattering.fractal_form_factor(-q, 8.0) == pytest.approx(scattering.fractal_form_factor(q, 8.0))
    with pytest.raises(ValueError):
        scattering.debye(-0.1)

    gm = GeneralizedMaxwell([1e5, 2e4], [0.2, 4.0])
    assert gm.complex_viscosity(-3.0) == pytest.approx(gm.complex_viscosity(3.0))
    assert viscoelasticity.cox_merz_viscosity(gm, -3.0) == pytest.approx(viscoelasticity.cox_merz_viscosity(gm, 3.0))


def test_swollen_coil_rg_continuity_and_monotonicity_across_thermal_blob():
    # At chi = 0.4, b = 1.0 -> v = 0.2 -> g_T = 25.0
    below = real_chain.chain_size(25.0, 1.0, 0.4)
    above = real_chain.chain_size(25.0001, 1.0, 0.4)
    assert above.radius_of_gyration >= below.radius_of_gyration
    assert above.radius_of_gyration == pytest.approx(below.radius_of_gyration, rel=1e-4)

    rgs = [real_chain.chain_size(n, 1.0, 0.4).radius_of_gyration for n in (10.0, 20.0, 25.0, 26.0, 40.0, 100.0, 1000.0)]
    assert all(b > a for a, b in zip(rgs[:-1], rgs[1:]))


def test_polyelectrolyte_multivalent_osf_and_manning_blob_cap():
    assert polyelectrolytes.effective_charge_spacing(0.17, valence=2) == pytest.approx(
        2.0 * polyelectrolytes.bjerrum_length()
    )
    assert polyelectrolytes.osf_persistence_length(0.17, 0.01, valence=2) == pytest.approx(
        0.25 * polyelectrolytes.osf_persistence_length(0.17, 0.01, valence=1)
    )
    xi_m, g_m = polyelectrolytes.electrostatic_blob(100.0, 0.25, 1.0, manning_condensation=True)
    assert g_m >= 1.0 and xi_m >= 0.25


def test_rouse_single_bead_and_discrete_eigenvalues():
    r1 = dynamics.Rouse(N=1, b=1.0, zeta=1e-11, temperature=300.0)
    assert r1.monomer_msd_exact(1e-9) == pytest.approx(6.0 * r1.D * 1e-9 * 1e18, rel=1e-14)
    assert r1.monomer_msd_discrete(1e-9) == pytest.approx(6.0 * r1.D * 1e-9 * 1e18, rel=1e-14)

    r2 = dynamics.Rouse(N=2, b=1.0, zeta=1e-11, temperature=300.0)
    t_long = 50.0 * r2.tau_R
    internal_plateau = r2.monomer_msd_discrete(t_long) - 6.0 * r2.D * t_long * 1e18
    # Exact 2-bead dumbbell internal plateau: 2 R_g^2 = (N^2 - 1) b^2 / (3 N) = 3 / 6 = 0.5 nm^2
    assert internal_plateau == pytest.approx(0.5, rel=1e-10)


def test_flory_rehner_extreme_deswelling_and_guards():
    with pytest.raises(ValueError):
        rubber.equilibrium_swelling(0.4, 0.0, 1e-4)
    sw_poor = rubber.equilibrium_swelling(50.0, 100.0, 1e-4)
    assert 0.5 < sw_poor.volume_fraction < 1.0
    sw_20 = rubber.equilibrium_swelling(20.0, 1000.0, 1e-4)
    # Near phi -> 1 (1 - phi ~ 7.2e-10), float64 storage of phi leaves ~7 digits in (1 - phi)
    assert abs(rubber.flory_rehner_residual(sw_20.volume_fraction, 20.0, 1000.0, 1e-4)) < 1e-7
    with pytest.raises(ValueError):
        rubber.crosslink_density_from_swelling(0.5, 0.9, 1e-4)
    lam_comp = rubber.stretch_for_stress(-5e6, 1.0)
    assert rubber.uniaxial_stress(lam_comp, 1.0) == pytest.approx(-5e6, rel=1e-9)


def test_molar_mass_broad_lognormal_and_unit_guards():
    broad = molar_mass.log_normal(1e5, 50.0, n_points=800)
    assert broad.Mz / broad.Mw == pytest.approx(50.0, rel=1e-3)
    with pytest.raises(ValueError):
        broad.Mv(0.0)
    with pytest.raises(ValueError):
        molar_mass.schulz_zimm(1e4, 2.0, n_points=1)

    assert units.convert(1e-15, "K", "K") == 1e-15
    assert units.to_si(1e-15, "K") == 1e-15
    with pytest.raises(ValueError):
        units.convert(-300.0, "degC", "K")
    with pytest.raises(TypeError):
        constants.kT(True)
    with pytest.raises(TypeError):
        units.convert(True, "nm", "m")


def test_polymerization_crystallization_glass_and_characterization_guards():
    with pytest.raises(ValueError):
        polymerization.monofunctional_ratio(100.0, 98.0, 2.0)
    with pytest.raises(ValueError):
        polymerization.living_dispersity(0.5)
    with pytest.raises(ValueError):
        crystallization.Avrami(1e-3, 2.5).fraction(-1.0)
    with pytest.raises(ValueError):
        crystallization.nucleation_constant("IV", 0.01, 0.09, 0.45, 2.8e8, 418.7)
    with pytest.raises(ValueError):
        glass_transition.wlf_reference_shift(17.44, 51.6, 373.15, 300.0)
    with pytest.raises(ValueError):
        glass_transition.doolittle_viscosity(-0.01)
    with pytest.raises(ValueError):
        characterization.osmotic_molar_mass([1.0, 2.0], [-10.0, -20.0], 300.0)


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib")
def test_lazy_plotting_module_and_two_panel_limit():
    import matplotlib.pyplot as plt

    pl = polyphys.plotting
    pl.use_style()
    assert len(pl.palette(4)) == 4
    with pytest.raises(ValueError):
        pl.figure(1, 3)
    fig, axes = pl.figure(1, 2)
    pl.panel_label(axes[0], "(a)")
    plt.close(fig)
    assert len(solvers.lstsq_qr([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], [1.0, 2.0, 3.0])) == 2
