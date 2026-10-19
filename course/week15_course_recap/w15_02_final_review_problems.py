"""Elementary Polymer Physics - Week 15 - Final-exam practice problems (Weeks 9-14) with computed solutions.

Run without arguments to print the problems; add --solutions to print the answers:
    python w15_02_final_review_problems.py
    python w15_02_final_review_problems.py --solutions
Solve by hand first (calculator and the formula sheet), then check. Reading: your notes from
Weeks 9-14 and R&C Chapters 4, 7-9; Hiemenz & Lodge Chapters 7, 10-13; Strobl Chapter 4.
"""

import math
import sys

from polyphys import blends as bl
from polyphys import crystallization as cr
from polyphys import dynamics as dy
from polyphys import glass_transition as gt
from polyphys import polyelectrolytes as pe
from polyphys import rubber as ru
from polyphys.polymers import CHI_PARAMETERS, POLYMERS


def p1():
    model = CHI_PARAMETERS[("PS", "PMMA")]  # chi = 0.028 + 3.9/T
    chi = model.chi(473.15)
    n_max = 2.0 / chi  # symmetric blend: chi_c = 2/N
    return (
        "P1. (Week 9) For PS/PMMA, chi = 0.028 + 3.9/T per monomer. A symmetric blend (N_A = N_B = N) is processed\n"
        "    at 200 C. What is the largest N for which a 50/50 blend is miscible? Is a blend of two 100 kg/mol\n"
        "    polymers (N ~ 1000) miscible?",
        f"chi(473 K) = {chi:.4f}; chi_c = 2/N -> N_max = {n_max:.0f} (only oligomers). N = 1000: chi N = "
        f"{chi * 1000:.0f} >> 2, strongly immiscible (critical_chi(1000, 1000) = {bl.critical_chi(1000, 1000):.4f})",
    )


def p2():
    model = CHI_PARAMETERS[("PI", "PS")]  # chi = -0.0857 + 71.4/T
    chi_odt = bl.order_disorder_chi_n(0.5)
    N = 200.0
    t_odt = model.B / (chi_odt / N - model.A)
    chi25 = model.chi(298.15)
    return (
        "P2. (Week 9) A symmetric PS-PI diblock (f = 0.5) has N = 200 segments, chi = -0.0857 + 71.4/T. Using the\n"
        "    mean-field ODT (chi N)_ODT = 10.5, find the order-disorder temperature. Which morphology forms at 25 C?",
        f"chi_ODT = {chi_odt:.2f}/N = {chi_odt / N:.4f} -> T_ODT = {t_odt:.0f} K ({t_odt - 273.15:.0f} C); at 25 C chi N = "
        f"{chi25 * N:.1f} > {chi_odt:.1f}: {bl.morphology(0.5, chi25 * N)}",
    )


def p3():
    G = ru.modulus_from_mx(0.91, 5000.0, 298.15)
    G_ph = ru.modulus_from_mx(0.91, 5000.0, 298.15, phantom_f=4)
    s2 = ru.uniaxial_stress(2.0, G)
    return (
        "P3. (Week 10) A natural-rubber band (density 0.91 g/cm3) has M_x = 5000 g/mol between crosslinks.\n"
        "    (a) Find the shear modulus at 25 C in the affine and phantom (f = 4) models. (b) What engineering\n"
        "    stress stretches it to twice its length (affine)? (c) What is its Young's modulus?",
        f"(a) G_aff = rho R T / M_x = {G / 1e6:.3f} MPa, G_ph = (1 - 2/f) G_aff = {G_ph / 1e6:.3f} MPa  "
        f"(b) sigma = G (lambda - 1/lambda^2) = {s2 / 1e6:.3f} MPa  (c) E = 3 G = {ru.youngs_modulus(G) / 1e6:.2f} MPa",
    )


def p4():
    N, b, zeta, T = 50.0, 1.0, 1.2e-11, 300.0
    tau0 = dy.monomer_time(b, zeta, T)
    tauR = dy.rouse_time(N, b, zeta, T)
    D = dy.rouse_diffusion(N, zeta, T)
    return (
        "P4. (Week 11) An unentangled melt chain has N = 50 Kuhn monomers (b = 1 nm, friction zeta = 1.2e-11 kg/s)\n"
        "    at 300 K. Find the Kuhn-monomer time tau_0, the Rouse time tau_R and the chain diffusion coefficient.\n"
        "    How far (rms) does the chain's centre of mass move in tau_R?",
        f"tau_0 = zeta b^2/(3 pi^2 kT) = {tau0:.2e} s, tau_R = tau_0 N^2 = {tauR:.2e} s, D = kT/(N zeta) = {D:.2e} m^2/s; "
        f"sqrt(6 D tau_R) = {math.sqrt(6 * D * tauR) * 1e9:.1f} nm = sqrt(2/pi^2) R ~ 0.45 R (R = b sqrt(N) = {b * math.sqrt(N):.1f} nm): of order its own size",
    )


def p5():
    ps = POLYMERS["PS"]
    gn = dy.plateau_modulus(ps.density, ps.entanglement_mass, 453.15)
    ratio_eta = 3.0**3.4
    return (
        "P5. (Week 12) Polystyrene (rho = 0.969 g/cm3, M_e = 13.3 kg/mol) at 180 C. (a) Find the plateau modulus.\n"
        "    (b) A 100 kg/mol melt has eta_0 = 2e4 Pa s. Estimate eta_0 and the terminal time for 300 kg/mol\n"
        "    (eta ~ M^3.4, tau ~ eta / G_N). (c) How many entanglements does each chain have?",
        f"(a) G_N = (4/5) rho R T / M_e = {gn / 1e6:.3f} MPa  (b) eta_0 = 2e4 x 3^3.4 = {2e4 * ratio_eta:.1e} Pa s, "
        f"tau ~ eta/G_N = {2e4 * ratio_eta / gn:.2f} s (vs {2e4 / gn:.3f} s)  (c) Z = {1e5 / ps.entanglement_mass:.1f} and "
        f"{3e5 / ps.entanglement_mass:.1f}",
    )


def p6():
    log_a = gt.wlf_log_shift(383.15, 373.15)  # T = 110 C relative to T_ref = Tg = 100 C
    a_t = 10**log_a
    return (
        "P6. (Weeks 12-13) Polystyrene (Tg = 100 C) creeps for 1 h at 110 C. Using WLF with the universal constants\n"
        "    (C1 = 17.44, C2 = 51.6 K, T_ref = Tg), how long at 100 C produces the same creep? Conversely, how long\n"
        "    at 110 C corresponds to 1 year at 100 C?",
        f"log a_T = -C1 dT/(C2 + dT) = {log_a:.2f}, a_T = {a_t:.2e}; 1 h at 110 C == {3600 / a_t / 86400:.0f} days at 100 C; "
        f"1 year at 100 C == {3.15e7 * a_t / 3600:.1f} h at 110 C",
    )


def p7():
    w = gt.plasticizer_fraction_for_tg(273.15, 354.0, 188.0)
    tg50 = gt.fox_equation([2.0 / 3.0, 1.0 / 3.0], [354.0, 188.0])
    return (
        "P7. (Week 13) PVC (Tg = 81 C) is plasticised with DOP (Tg = -85 C). (a) Use the Fox equation to find the\n"
        "    weight fraction (and phr) of DOP that gives Tg = 0 C. (b) What is Tg at 50 phr?",
        f"(a) w_DOP = {w:.3f} = {100 * w / (1 - w):.0f} phr  (b) 50 phr -> w = 1/3, Tg = {tg50:.1f} K = {tg50 - 273.15:.1f} C",
    )


def p8():
    a = cr.avrami_from_half_time(60.0, 3.0)
    return (
        "P8. (Week 14) Isothermal crystallisation follows Avrami kinetics with n = 3 and t_1/2 = 60 s.\n"
        "    (a) Find k. (b) How long until 90 % (relative) crystallinity? (c) What mechanism does n = 3 suggest?",
        f"(a) k = ln2 / t_1/2^3 = {a.k:.2e} s^-3  (b) t_90 = (-ln 0.1 / k)^(1/3) = {a.time_for_fraction(0.9):.0f} s  "
        f"(c) {a.mechanism}",
    )


def p9():
    lam = cr.lamellar_thickness_from_tm(403.15, 418.7, 0.090, 2.93e8)
    lc = cr.long_period(lam, 0.65)
    return (
        "P9. (Week 14) An HDPE sample melts at 130 C. With T_m^0 = 418.7 K, sigma_e = 0.090 J/m2 and\n"
        "    dH_v = 2.93e8 J/m3, find the lamellar thickness from Gibbs-Thomson. If X_c = 0.65, what long period\n"
        "    should SAXS show (two-phase stack)?",
        f"l = 2 sigma_e / (dH_v (1 - T_m/T_m^0)) = {lam:.1f} nm; L = l / X_c = {lc:.1f} nm",
    )


def p10():
    lb = pe.bjerrum_length()
    kd = pe.debye_length(0.010)
    f = pe.condensed_fraction(0.17)
    losf = pe.osf_persistence_length(0.17, 0.010)
    return (
        "P10. (Week 14) DNA (charge spacing 0.17 nm, intrinsic l_p = 50 nm) is in 10 mM NaCl at 25 C.\n"
        "     Find l_B, the Debye length, the fraction of condensed Na+ and the OSF electrostatic persistence length.",
        f"l_B = {lb:.3f} nm, 1/kappa = {kd:.2f} nm, condensed 1 - A/l_B = {f:.2f}, l_OSF = l_B/(4 kappa^2 l_B^2) = "
        f"{losf:.1f} nm -> l_p = {50 + losf:.1f} nm",
    )


if __name__ == "__main__":
    show = "--solutions" in sys.argv
    for problem in (p1, p2, p3, p4, p5, p6, p7, p8, p9, p10):
        text, answer = problem()
        print(text)
        if show:
            print(f"    ANSWER: {answer}")
        print()
    if not show:
        print("Run with --solutions to see the answers.")
