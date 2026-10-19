"""Elementary Polymer Physics - Week 7 - Midterm practice problems (Weeks 1-6) with computed solutions.

Run without arguments to print the problems; add --solutions to print the answers:
    python w07_midterm_practice.py
    python w07_midterm_practice.py --solutions
Solve by hand first (calculator and the formula sheet), then check. Reading: your notes from
Weeks 1-6 and R&C Chapters 1-5; Hiemenz & Lodge Chapters 2, 6, 7, 9.
"""

import math
import sys

from polyphys import characterization as ch
from polyphys import ideal_chain as ic
from polyphys import polymerization as pz
from polyphys import single_chain as sc
from polyphys import solutions as so
from polyphys.molar_mass import Distribution
from polyphys.polymers import CHI_PARAMETERS, MARK_HOUWINK, POLYMERS


def p1():
    d = Distribution([20_000.0, 100_000.0], weight_fractions=[0.3, 0.7])  # 30 g + 70 g of two monodisperse samples
    return (
        "P1. 30 g of a monodisperse polymer (M = 20 kg/mol) is blended with 70 g of another (M = 100 kg/mol).\n"
        "    Find M_n, M_w and the dispersity of the blend.",
        f"M_n = {d.Mn / 1e3:.1f} kg/mol, M_w = {d.Mw / 1e3:.1f} kg/mol, D = M_w/M_n = {d.dispersity:.3f}",
    )


def p2():
    p_needed = pz.conversion_for_degree(100.0)  # Carothers, stoichiometric: X_n = 1/(1-p)
    x_limit = pz.step_growth_limit(0.98)  # 2 % excess of one monomer caps X_n
    p_gel = pz.gel_point(3)  # glycerol (f = 3) + diacid, stoichiometric: p_c = 1/sqrt(f-1)
    return (
        "P2. A polyester is made from a diol and a diacid. (a) What extent of reaction p gives X_n = 100?\n"
        "    (b) If the diacid is in 2 % excess (r = 0.98), what is the largest X_n reachable? (c) If the diol\n"
        "    is replaced by glycerol (f = 3) at stoichiometric balance, at what conversion does the mixture gel?",
        f"(a) p = {p_needed:.4f}  (b) X_n,max = {x_limit:.0f}  (c) p_gel = 1/sqrt(f-1) = {p_gel:.3f}",
    )


def p3():
    ps = POLYMERS["PS"]
    M = 2.0e5
    n_k = ps.kuhn_segments(M)
    return (
        "P3. Atactic polystyrene, M = 200 kg/mol (C_inf = 9.5, b = 1.8 nm, M_K = 720 g/mol). Find the number\n"
        "    of Kuhn monomers, the maximum (contour) length R_max, the rms end-to-end distance and R_g in the melt.",
        f"N_K = {n_k:.0f}, R_max = N_K b = {ps.contour_length(M):.0f} nm, R_0 = b sqrt(N_K) = "
        f"{ps.end_to_end_distance(M):.1f} nm, R_g = R_0/sqrt(6) = {ps.radius_of_gyration(M):.1f} nm",
    )


def p4():
    n, b = 100.0, 1.0  # Kuhn monomers and Kuhn length [nm]
    r0 = b * math.sqrt(n)
    r_star = ic.most_probable_end_to_end(n, b)
    prob = ic.probability_end_to_end_below(r0, n, b)
    p_ext = 1.0 - ic.probability_end_to_end_below(3.0 * r0, n, b)
    return (
        "P4. An ideal chain has N = 100 Kuhn monomers of length b = 1 nm. (a) Find the most probable end-to-end\n"
        "    distance r*. (b) What is the probability that |R| is smaller than the rms value R_0 = b sqrt(N)?\n"
        "    (c) What is the probability that |R| exceeds 3 R_0?",
        f"(a) r* = b sqrt(2N/3) = {r_star:.2f} nm  (b) P(|R| < {r0:.0f} nm) = {prob:.3f}  (c) P(|R| > 3 R_0) = {p_ext:.2e}",
    )


def p5():
    L = ic.dna_contour_length(10_000)  # 10 kbp, 0.34 nm per base pair [nm]
    lp, T = ic.DNA_PERSISTENCE_LENGTH, 298.15
    f_half = sc.wlc_force(0.5 * L, L, lp, T)
    f_90 = sc.wlc_force(0.9 * L, L, lp, T)
    x_low = sc.wlc_extension(0.1e-12, L, lp, T)
    return (
        "P5. A 10 kbp double-stranded DNA (0.34 nm per base pair, l_p = 50 nm) is held in optical tweezers at 25 C.\n"
        "    Use the Marko-Siggia formula to find the force at 50 % and 90 % of the contour length, and the\n"
        "    extension produced by a force of 0.1 pN.",
        f"L = {L / 1e3:.2f} um; f(x = 0.5 L) = {f_half * 1e12:.3f} pN, f(x = 0.9 L) = {f_90 * 1e12:.2f} pN, "
        f"x(0.1 pN) = {x_low / 1e3:.2f} um = {x_low / L:.0%} of L",
    )


def p6():
    N = 1000.0
    phi_c, chi_c = so.critical_point(N)
    model = CHI_PARAMETERS[("PS", "cyclohexane")]  # chi = 0.2035 + 91.2/T
    t_c = model.B / (chi_c - model.A)  # UCST: chi(T_c) = chi_c
    lo, hi = so.binodal(N, 0.6)
    return (
        "P6. Polystyrene with N = 1000 lattice sites per chain is dissolved in cyclohexane, chi = 0.2035 + 91.2/T.\n"
        "    (a) Find phi_c and chi_c. (b) At what temperature does the solution first demix (UCST)?\n"
        "    (c) At chi = 0.60, what are the coexisting volume fractions?",
        f"(a) phi_c = {phi_c:.4f}, chi_c = {chi_c:.4f}  (b) T_c = {t_c:.1f} K = {t_c - 273.15:.1f} C  "
        f"(c) phi' = {lo:.2e}, phi'' = {hi:.3f}",
    )


def p7():
    M, T, c = 1.0e5, 298.15, 10.0  # g/mol, K, kg/m3 (= g/L)
    a2 = so.second_virial_fh(0.44, 1.0 / 1050.0, 106.3e-6)  # chi, v_bar [m3/kg], V_1 [m3/mol]
    pi_ideal = so.virial_osmotic_pressure(c, M, T)
    pi_real = so.virial_osmotic_pressure(c, M, T, a2)
    return (
        "P7. Polystyrene (M = 100 kg/mol, density 1.05 g/cm3) in toluene (chi = 0.44, V_1 = 106.3 cm3/mol) at\n"
        "    25 C and c = 10 g/L. (a) Estimate A_2 from Flory-Huggins theory. (b) Find the osmotic pressure with\n"
        "    and without the second-virial term, and the height of toluene (rho = 0.867 g/cm3) it supports.",
        f"(a) A_2 = {a2:.2e} mol m3/kg2  (b) Pi_ideal = {pi_ideal:.0f} Pa, Pi = {pi_real:.0f} Pa "
        f"({pi_real / pi_ideal:.2f} x ideal), h = Pi/(rho g) = {pi_real / (867.0 * 9.81) * 100:.1f} cm of toluene",
    )


def p8():
    concs = [0.0020, 0.0040, 0.0060, 0.0080]  # g/mL (illustrative Ubbelohde data)
    eta_rel = [1.1532, 1.3234, 1.5109, 1.7160]  # flow-time ratios t/t_0
    eta_int, k_h = ch.fit_huggins(concs, eta_rel)
    mh = MARK_HOUWINK[("PS", "toluene")]
    return (
        "P8. A polystyrene solution in toluene at 25 C gives relative viscosities 1.1532, 1.3234, 1.5109 and 1.7160\n"
        "    at 2, 4, 6 and 8 mg/mL. Find [eta] and the Huggins constant, then M_v from [eta] = 0.011 M^0.725 mL/g.",
        f"[eta] = {eta_int:.1f} mL/g, k_H = {k_h:.2f}, M_v = ([eta]/K)^(1/a) = {mh.molar_mass(eta_int) / 1e3:.0f} kg/mol",
    )


if __name__ == "__main__":
    show = "--solutions" in sys.argv
    for problem in (p1, p2, p3, p4, p5, p6, p7, p8):
        text, answer = problem()
        print(text)
        if show:
            print(f"    ANSWER: {answer}")
        print()
    if not show:
        print("Run with --solutions to see the answers.")
