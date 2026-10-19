"""Polymer dynamics: Rouse (tau_R = tau_0 N^2, eta ~ N, D tau_R = R^2/(3 pi^2), Rouse G(t) integrates to
eta = (pi^2/12) nu kT tau_R), Zimm (D_Z, tau_Z = eta_s R^3/(sqrt(3 pi) kT)) and Doi-Edwards reptation
(tau_rep / tau_R = 3Z, D ~ N^-2, eta ~ N^3, PS plateau modulus 0.25 MPa at 140 degC; R&C ch. 8-9)."""

import math

import pytest

from polyphys import dynamics as dy
from polyphys.constants import K_B, N_A
from polyphys.polymers import POLYMERS
from polyphys.solvers import integrate

T = 300.0
ZETA = 1e-11


def test_rouse_diffusion_and_time():
    assert dy.rouse_diffusion(100, ZETA, T) == pytest.approx(K_B * T / (100 * ZETA))
    tau = dy.rouse_time(100, 1.0, ZETA, T)
    assert tau == pytest.approx(ZETA * 100**2 * 1e-18 / (3 * math.pi**2 * K_B * T))
    assert tau == pytest.approx(dy.monomer_time(1.0, ZETA, T) * 100**2)


def test_rouse_scaling_with_N():
    assert dy.rouse_time(200, 1.0, ZETA, T) / dy.rouse_time(100, 1.0, ZETA, T) == pytest.approx(4.0)
    assert dy.rouse_diffusion(200, ZETA, T) / dy.rouse_diffusion(100, ZETA, T) == pytest.approx(0.5)
    # eta = (pi^2/12) nu kT tau_R at fixed monomer density nu = c/N: eta ~ N
    c = 1e27
    eta = [dy.rouse_viscosity(c / n, T, dy.rouse_time(n, 1.0, ZETA, T)) for n in (50, 100, 200)]
    assert eta[1] / eta[0] == pytest.approx(2.0)
    assert eta[2] / eta[1] == pytest.approx(2.0)


def test_rouse_diffuses_its_own_size_in_tau_R():
    N, b = 100, 1.0
    D = dy.rouse_diffusion(N, ZETA, T)
    tau = dy.rouse_time(N, b, ZETA, T)
    assert D * tau * 1e18 == pytest.approx(N * b**2 / (3 * math.pi**2))


def test_rouse_mode_times():
    assert dy.rouse_mode_time(1, 1.0) == 1.0
    assert dy.rouse_mode_time(3, 9.0) == pytest.approx(1.0)


def test_rouse_modulus_integrates_to_viscosity():
    tau, nu = 1e-3, 1e24
    gt = lambda t: dy.rouse_modulus(t, tau, nu, T, N=2000)  # noqa: E731
    # G(0) = nu kT N (one kT per mode per chain)
    assert dy.rouse_modulus(0.0, tau, nu, T, N=50) == pytest.approx(50 * nu * K_B * T)
    # integral of G(t) = eta; split the range to resolve the short-time t^-1/2 singularity
    edges = [0.0, 1e-9, 1e-7, 1e-5, 1e-4, 1e-3, 1e-2, 0.05]
    total = sum(integrate(gt, a, b, n=400) for a, b in zip(edges[:-1], edges[1:]))
    assert total == pytest.approx(dy.rouse_viscosity(nu, T, tau), rel=2e-3)


def test_rouse_modulus_power_law():
    tau, nu = 1.0, 1e24
    g1 = dy.rouse_modulus(1e-5, tau, nu, T, N=10**5)
    g2 = dy.rouse_modulus(1e-3, tau, nu, T, N=10**5)
    # G(t) ~ t^(-1/2) between tau_0 and tau_R: sum_p exp(-2 p^2 t/tau) = sqrt(pi tau / 8 t) - 1/2 (Euler-Maclaurin)
    for t, g in ((1e-5, g1), (1e-3, g2)):
        assert g / (nu * K_B * T) == pytest.approx(math.sqrt(math.pi * tau / (8 * t)) - 0.5, rel=1e-6)
    assert g1 / g2 == pytest.approx(10.0, rel=0.03)
    # terminal regime: single exponential exp(-2 t / tau_R)
    assert dy.rouse_modulus(3.0, tau, nu, T) == pytest.approx(nu * K_B * T * math.exp(-6.0), rel=1e-6)


def test_rouse_dynamic_moduli_limits():
    tau, nu, N = 1.0, 1e24, 200
    eta = dy.rouse_viscosity(nu, T, tau)
    gp, gpp = dy.rouse_storage_modulus(1e-4, tau, nu, T, N=N)
    eta_n = nu * K_B * T * tau / 2 * sum(1 / p**2 for p in range(1, N + 1))  # finite-N mode sum
    assert eta_n == pytest.approx(eta, rel=5e-3)
    assert gpp / 1e-4 == pytest.approx(eta_n, rel=1e-6)  # G'' -> eta omega
    assert gp < gpp
    gp_hi, _ = dy.rouse_storage_modulus(1e9, tau, nu, T, N=N)
    assert gp_hi == pytest.approx(N * nu * K_B * T, rel=1e-3)  # G' -> G(0)
    # intermediate regime: G' = G'' ~ omega^(1/2)
    a1, b1 = dy.rouse_storage_modulus(1e4, tau, nu, T, N=10**4)
    _, b0 = dy.rouse_storage_modulus(1e3, tau, nu, T, N=10**4)
    _, b2 = dy.rouse_storage_modulus(1e5, tau, nu, T, N=10**4)
    assert a1 == pytest.approx(b1, rel=1e-3)
    assert b2 / b0 == pytest.approx(10.0, rel=0.03)


def test_friction_estimates_and_round_trip():
    assert dy.monomer_friction_from_viscosity(1e-3, 1.0) == pytest.approx(3 * math.pi * 1e-3 * 1e-9)
    ps = POLYMERS["PS"]
    M, zeta = 1e4, 1e-10
    N = ps.kuhn_segments(M)
    nu = ps.density * 1e3 * N_A / (M * 1e-3)
    eta = dy.rouse_viscosity(nu, T, dy.rouse_time(N, ps.kuhn_length, zeta, T))
    assert dy.monomer_friction_from_melt_viscosity(eta, M, ps, T) == pytest.approx(zeta)


def test_rouse_dataclass():
    r = dy.Rouse(N=100, b=1.0, zeta=1e-11, temperature=300.0)
    assert r.tau_R * 1e9 == pytest.approx(815.407, abs=1e-3)
    assert r.D * 1e12 == pytest.approx(4.142, abs=1e-3)
    assert r.tau_R == pytest.approx(r.tau_0 * 100**2)
    assert r.tau_p(2) == pytest.approx(r.tau_R / 4)
    # sub-diffusive MSD ~ t^(1/2) between tau_0 and tau_R, equal to R^2 = N b^2 at tau_R
    assert r.mean_square_displacement(r.tau_R * (1 - 1e-12)) == pytest.approx(100.0)
    assert r.mean_square_displacement(4e-2 * r.tau_R) / r.mean_square_displacement(1e-2 * r.tau_R) == pytest.approx(2)
    later = r.mean_square_displacement(2 * r.tau_R)
    assert later == pytest.approx(100.0 + 6 * r.D * r.tau_R * 1e18)
    assert r.relaxation_modulus(0.0, 1e24) == pytest.approx(100 * 1e24 * K_B * 300.0)


def test_zimm_model():
    D = dy.zimm_diffusion(30.0, 1e-3, T)
    assert D == pytest.approx(0.196 * K_B * T / (1e-3 * 30e-9))
    assert dy.zimm_diffusion(30.0, 1e-3, T, prefactor=0.203) > D
    tau = dy.zimm_time(30.0, 1e-3, T)
    assert tau == pytest.approx(1e-3 * (30e-9) ** 3 / (math.sqrt(3 * math.pi) * K_B * T))
    assert tau == pytest.approx(0.3257 * 1e-3 * (30e-9) ** 3 / (K_B * T), rel=1e-3)
    assert dy.zimm_mode_time(4, 1.0) == pytest.approx(1 / 8)  # p^-3/2 in a theta solvent
    assert dy.zimm_mode_time(2, 1.0, nu=0.588) == pytest.approx(2**-1.764)


def test_zimm_intrinsic_viscosity():
    # Flory-Fox: [eta] = Phi R^3 / M with Phi = 0.425 N_A
    assert dy.zimm_intrinsic_viscosity(26.9, 1e5) == pytest.approx(0.425 * N_A * (26.9e-7) ** 3 / 1e5)
    assert dy.zimm_intrinsic_viscosity(26.9, 1e5) == pytest.approx(49.8, abs=0.1)


def test_diffusion_scaling():
    assert dy.diffusion_scaling(100, "rouse") == pytest.approx(0.01)
    assert dy.diffusion_scaling(100, "reptation") == pytest.approx(1e-4)
    assert dy.diffusion_scaling(100, "zimm", nu=0.5) == pytest.approx(0.1)
    with pytest.raises(ValueError):
        dy.diffusion_scaling(100, "unknown")


def test_reptation_times():
    tau0, N, Ne = 1e-10, 1000.0, 50.0
    assert dy.entanglement_time(tau0, Ne) == pytest.approx(tau0 * Ne**2)
    tau_rep = dy.reptation_time(tau0, N, Ne)
    tau_R = tau0 * N**2
    assert tau_rep / tau_R == pytest.approx(3 * dy.number_of_entanglements(N, Ne))
    assert dy.reptation_time(tau0, 2 * N, Ne) / tau_rep == pytest.approx(8.0)  # N^3
    # at N = N_e the hierarchy closes: tau_rep = 3 tau_e
    assert dy.reptation_time(tau0, Ne, Ne) == pytest.approx(3 * dy.entanglement_time(tau0, Ne))


def test_reptation_diffusion():
    N, Ne, b = 1000.0, 50.0, 1.0
    D = dy.reptation_diffusion(N, Ne, ZETA, T)
    assert dy.reptation_diffusion(2 * N, Ne, ZETA, T) / D == pytest.approx(0.25)
    # the chain diffuses its own size R^2 = N b^2 in ~ tau_rep: D tau_rep = R^2 / (3 pi^2)
    tau_rep = dy.reptation_time(dy.monomer_time(b, ZETA, T), N, Ne)
    assert D * tau_rep * 1e18 == pytest.approx(N * b**2 / (3 * math.pi**2))
    # D_rep / D_Rouse = 1/(3Z)
    assert D / dy.rouse_diffusion(N, ZETA, T) == pytest.approx(Ne / (3 * N))


def test_tube_geometry():
    assert dy.tube_diameter(1.0, 49.0) == pytest.approx(7.0)
    assert dy.tube_length(1000.0, 49.0, 1.0) == pytest.approx(dy.tube_diameter(1.0, 49.0) * 1000 / 49)


def test_plateau_modulus_round_trip():
    g = dy.plateau_modulus(0.969, 13300.0, 413.15)
    assert g / 1e6 == pytest.approx(0.20, abs=0.005)  # PS at 140 degC: Fetters et al. (1994) measure 0.20 MPa
    assert dy.plateau_modulus(0.969, 13300.0, 413.15, factor=1.0) == pytest.approx(g / 0.8)  # Ferry convention
    assert dy.entanglement_mass_from_plateau(0.969, g, 413.15) == pytest.approx(13300.0)


def test_reptation_modulus_and_viscosity():
    g0, tau = 2e5, 1.0
    assert dy.reptation_modulus(0.0, g0, tau, n_modes=20000) == pytest.approx(g0, rel=1e-4)
    # terminal relaxation is a single exponential (p = 1)
    assert dy.reptation_modulus(2.0, g0, tau) == pytest.approx(g0 * 8 / math.pi**2 * math.exp(-2.0), rel=1e-6)
    # integral of G(t) = eta_0 = (pi^2/12) G_N tau_rep
    edges = [0.0, 1e-4, 1e-2, 0.3, 3.0, 30.0]
    total = sum(integrate(lambda t: dy.reptation_modulus(t, g0, tau), a, b, n=400) for a, b in zip(edges, edges[1:]))
    assert total == pytest.approx(dy.reptation_viscosity(g0, tau), rel=1e-4)


def test_viscosity_molar_mass_scaling():
    assert dy.viscosity_molar_mass_scaling(3e4, 3e4, 100.0) == pytest.approx(100.0)
    assert dy.viscosity_molar_mass_scaling(1.5e4, 3e4, 100.0) == pytest.approx(50.0)
    assert dy.viscosity_molar_mass_scaling(6e4, 3e4, 100.0) == pytest.approx(100.0 * 2**3.4)


def test_constraint_release_and_stokes_einstein():
    assert dy.constraint_release_time(1.0, 10.0) == pytest.approx(10.0)
    D = dy.stokes_einstein_diffusion(1.0, 1e-3, 298.15)
    assert D == pytest.approx(2.18e-10, rel=0.01)  # 1 nm sphere in water


def test_entangled_melt():
    ps = POLYMERS["PS"]
    melt = dy.EntangledMelt(ps, 2e5, 433.15, 1e-9)
    assert melt.N == pytest.approx(2e5 / ps.kuhn_mass)
    assert melt.Z == pytest.approx(2e5 / ps.entanglement_mass)
    assert melt.is_entangled
    assert melt.tau_rep / melt.tau_R == pytest.approx(3 * melt.Z)
    assert melt.tau_e < melt.tau_R < melt.tau_rep
    assert melt.viscosity == pytest.approx(math.pi**2 / 12 * melt.plateau_modulus * melt.tau_rep)
    assert melt.relaxation_modulus(0.0) == pytest.approx(melt.plateau_modulus, rel=1e-2)
    assert "PS" in melt.summary() and "tau_rep" in melt.summary()
    assert not dy.EntangledMelt(ps, 2e4, 433.15, 1e-9).is_entangled
