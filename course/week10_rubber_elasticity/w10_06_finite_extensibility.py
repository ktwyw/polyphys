"""Elementary Polymer Physics - Week 10 - Example 6: finite extensibility - the upturn of the stress-strain curve.

A strand of N Kuhn monomers cannot be stretched beyond its contour length: lambda_max = sqrt(N) (its
unstretched end-to-end distance is b sqrt(N), the fully stretched one N b). Replacing the Gaussian spring
by the freely jointed (inverse-Langevin) chain of Week 4 gives the three-chain model (James & Guth):
    sigma = (G/3) sqrt(N) [L^-1(lambda/sqrt N) - lambda^(-3/2) L^-1(1/sqrt(N lambda))]
The simpler Gent model, sigma = G (lambda - lambda^-2) J_m / (J_m - I_1 + 3), caps I_1 - 3 at J_m.
Reading: R&C Section 7.4 (Eq. 7.68-7.75); Treloar Ch. 6; Gent, Rubber Chem. Technol. 69, 59 (1996).
"""

from polyphys.polymers import get_polymer
from polyphys.rubber import finite_extensibility_stress, maximum_stretch, modulus_from_mx, uniaxial_stress


def gent_stress(lam: float, modulus: float, jm: float) -> float:
    """Gent engineering stress in uniaxial tension [Pa]; diverges when I_1 - 3 reaches J_m."""
    i1 = lam**2 + 2.0 / lam
    return modulus * (lam - lam**-2) * jm / (jm - i1 + 3.0)


G = 0.4e6  # Pa
for n in (25, 100):
    lam_max = maximum_stretch(n)
    jm = lam_max**2 + 2.0 / lam_max - 3.0  # same limiting stretch for Gent
    print(f"Strands of N = {n} Kuhn monomers: lambda_max = sqrt(N) = {lam_max:.1f};  Gent J_m = {jm:.1f}")
    print(f"{'lambda':>7} {'neo-Hookean':>12} {'3-chain Langevin':>17} {'Gent':>8} {'Langevin/neo':>13}   [MPa]")
    for frac in (0.2, 0.4, 0.6, 0.8, 0.9, 0.95):
        lam = 1.0 + frac * (lam_max - 1.0)
        s_nh = uniaxial_stress(lam, G)
        s_lv = finite_extensibility_stress(lam, G, n)
        s_g = gent_stress(lam, G, jm)
        print(f"{lam:>7.2f} {s_nh / 1e6:>12.3f} {s_lv / 1e6:>17.3f} {s_g / 1e6:>8.3f} {s_lv / s_nh:>13.2f}")
    print()

# --- what is N for a real rubber? natural rubber: Kuhn monomer M_K = 113 g/mol (R&C Table 2.1)
mk = get_polymer("PI").kuhn_mass
print(f"Natural rubber, Kuhn monomer M_K = {mk:.0f} g/mol:")
print(f"{'M_x [g/mol]':>12} {'N = M_x/M_K':>12} {'lambda_max':>11} {'G [MPa]':>8}")
for mx in (3000, 5000, 8000, 12000):
    n = mx / mk
    g = modulus_from_mx(0.92, mx, 298.15)
    print(f"{mx:>12} {n:>12.0f} {maximum_stretch(n):>11.1f} {g / 1e6:>8.2f}")
print("\nWhat this means: the upturn becomes noticeable at about half of sqrt(N); tightly crosslinked rubbers are both")
print("stiffer and less extensible. NR breaks at lambda ~ 6-7 consistent with M_x ~ 5-8 kg/mol (strain-induced")
print("crystallisation adds to the upturn). The one-parameter Gent model captures the same upturn, within")
print("~25 % of the inverse-Langevin stress until very close to the limit.")
