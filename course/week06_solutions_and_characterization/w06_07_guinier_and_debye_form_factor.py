"""Elementary Polymer Physics - Week 6 - Example 7: the form factor of a coil - Guinier and Debye.

The scattered intensity of one Gaussian coil is the Debye function
    P(x) = 2 (e^-x - 1 + x) / x^2,   x = q^2 R_g^2,
which starts as 1 - x/3 (Guinier regime, any shape: P ~ exp(-q^2 R_g^2 / 3)) and ends as 2/x ~ q^-2
(the fractal regime, revealing the random-walk statistics inside the coil). The Guinier plot ln I vs q^2
gives R_g from the initial slope, but only for q R_g < ~1. SANS and SAXS reach q R_g >> 1, light
scattering usually stays below 1. The SANS data below are *illustrative* (a deuterated chain in a melt).
Reading: R&C Section 2.8; Hiemenz & Lodge Chapter 8; Higgins & Benoit, Polymers and Neutron Scattering.
"""

import math

from polyphys.scattering import debye_form_factor, fit_guinier, guinier, kratky, zimm_inverse_form_factor

Rg = 10.0  # nm
print(f"Form factors of a Gaussian coil (R_g = {Rg} nm)")
print(
    f"{'q R_g':>6} {'q [1/nm]':>9} {'Debye P':>8} {'Guinier':>8} {'Zimm 1/(1+x/3)':>15}"
    f" {'2/x (q^-2)':>11} {'(q R_g)^2 P':>13}"
)
for qrg in (0.2, 0.5, 0.8, 1.0, 1.3, 2.0, 3.0, 5.0, 10.0):
    q = qrg / Rg
    x = qrg**2
    print(
        f"{qrg:>6.1f} {q:>9.3f} {debye_form_factor(q, Rg):>8.4f} {guinier(q, Rg):>8.4f}"
        f" {1.0 / zimm_inverse_form_factor(q, Rg):>15.4f} {2 / x:>11.4f} {kratky(q, Rg):>13.4f}"
    )
print("All three agree to ~1 % for q R_g < 0.5. Guinier falls off too fast beyond q R_g ~ 1.3; Zimm too")
print("slowly. Above q R_g ~ 3 the Debye function is 2/(q R_g)^2: the Kratky plot q^2 P(q) reaches a plateau,")
print("the fingerprint of a Gaussian coil (a compact globule would fall as q^-4 instead).\n")

# illustrative SANS data (Debye form factor, I(0) = 120 cm^-1) and Guinier fits over growing q ranges
I0 = 120.0
qs = [0.005 * i for i in range(1, 61)]  # 0.005 ... 0.30 1/nm
intensity = [I0 * debye_form_factor(q, Rg) for q in qs]
print("Guinier fits of Debye-scattering data over increasing q ranges")
print(f"{'q R_g max':>10} {'points':>7} {'R_g fit [nm]':>13} {'error':>7} {'I0 fit':>7}")
for qrg_max in (0.5, 0.8, 1.0, 1.3, 2.0, 3.0):
    sel = [(q, i) for q, i in zip(qs, intensity) if q * Rg <= qrg_max + 1e-12]
    i0_fit, rg_fit = fit_guinier([s[0] for s in sel], [s[1] for s in sel])
    print(f"{qrg_max:>10.1f} {len(sel):>7d} {rg_fit:>13.2f} {rg_fit / Rg - 1:>+7.1%} {i0_fit:>7.1f}")
print("Fitting a Gaussian coil with Guinier up to q R_g = 1.3 underestimates R_g by ~6 %; keep q R_g < 1, or")
print("better, fit the whole curve with the Debye function.\n")

# what one can read from the high-q tail: R_g from the q^-2 plateau
q_hi = 0.25
print(
    f"High-q estimate: at q = {q_hi} 1/nm, I/I0 = {debye_form_factor(q_hi, Rg):.4f} -> "
    f"R_g ~ sqrt(2 I0 / I) / q = {math.sqrt(2 * I0 / (I0 * debye_form_factor(q_hi, Rg))) / q_hi:.1f} nm"
)
print("(~10 % high: P = 2/x - 2/x^2 + ..., so the q^-2 tail is reached only slowly; use q R_g > 5 for this.)")
