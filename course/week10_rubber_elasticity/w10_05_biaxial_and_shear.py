"""Elementary Polymer Physics - Week 10 - Example 5: equibiaxial, pure-shear and simple-shear deformation.

The neo-Hookean energy W = (G/2)(lambda_1^2 + lambda_2^2 + lambda_3^2 - 3) with lambda_1 lambda_2 lambda_3 = 1
gives every deformation mode from one constant G (engineering stresses, per unstretched area):
    uniaxial      (lam, lam^-1/2, lam^-1/2)   sigma = G (lam - lam^-2)
    equibiaxial   (lam, lam, lam^-2)          sigma = G (lam - lam^-5)     (balloons, blown film)
    pure shear    (lam, 1, 1/lam)             sigma = G (lam - lam^-3)     (wide strip, tear tests)
    simple shear  gamma                       sigma_12 = G gamma (exactly linear), N_1 = G gamma^2
Reading: R&C Section 7.1.2 and Problems 7.6-7.10; Treloar Ch. 5 and 11.
"""

from polyphys.rubber import equibiaxial_stress, network_free_energy, shear_stress, uniaxial_stress

G = 0.4e6  # Pa
print(f"Neo-Hookean rubber, G = {G / 1e6:.1f} MPa: engineering stress [MPa] and stored energy W [kJ/m^3]")
print(f"{'lambda':>7} {'uniaxial':>9} {'W':>7} {'pure shear':>11} {'W':>7} {'equibiaxial':>12} {'W':>7}")
for lam in (1.1, 1.25, 1.5, 2.0, 3.0, 4.0):
    s_u, w_u = uniaxial_stress(lam, G), network_free_energy((lam, lam**-0.5, lam**-0.5), G)
    s_p, w_p = G * (lam - lam**-3), network_free_energy((lam, 1.0, 1.0 / lam), G)
    s_b, w_b = equibiaxial_stress(lam, G), network_free_energy((lam, lam, lam**-2), G)
    print(
        f"{lam:>7.2f} {s_u / 1e6:>9.3f} {w_u / 1e3:>7.0f} {s_p / 1e6:>11.3f} {w_p / 1e3:>7.0f} {s_b / 1e6:>12.3f} {w_b / 1e3:>7.0f}"
    )
print("At small strain the slopes are 3G (uniaxial), 4G (pure shear) and 6G (equibiaxial, per direction):")
eps = 1e-4
for name, s in (
    ("uniaxial", uniaxial_stress(1 + eps, G)),
    ("pure shear", G * ((1 + eps) - (1 + eps) ** -3)),
    ("equibiaxial", equibiaxial_stress(1 + eps, G)),
):
    print(f"  {name:<12} d sigma / d eps = {s / eps / G:.2f} G")

print("\nSimple shear (rheometer geometry): shear stress stays linear, a normal stress difference appears:")
print(f"{'gamma':>6} {'sigma_12 [MPa]':>15} {'N_1 = G gamma^2 [MPa]':>22} {'W [kJ/m^3]':>11}")
for gamma in (0.1, 0.5, 1.0, 2.0):
    print(
        f"{gamma:>6.1f} {shear_stress(gamma, G) / 1e6:>15.3f} {G * gamma**2 / 1e6:>22.3f} {G * gamma**2 / 2 / 1e3:>11.1f}"
    )
print("The normal stress difference N_1 pushes the rheometer plates apart - the same effect makes")
print("polymer melts climb a rotating rod (Weissenberg effect, Week 12).\n")

# --- balloon: a thin spherical rubber membrane under pressure (equibiaxial stretch)
r0, t0 = 0.05, 0.5e-3  # m, unstretched radius and wall thickness
print(
    f"Inflating a rubber balloon (r_0 = {r0 * 100:.0f} cm, wall t_0 = {t0 * 1e3:.1f} mm): P = 2 G t_0 / r_0 (1/lam - 1/lam^7)"
)
print(f"{'lambda':>7} {'radius [cm]':>12} {'P [kPa]':>8}")
for lam in (1.1, 1.2, 1.383, 1.6, 2.0, 3.0, 4.0):
    p = 2.0 * G * t0 / r0 * (1.0 / lam - lam**-7)
    print(f"{lam:>7.3f} {lam * r0 * 100:>12.1f} {p / 1e3:>8.2f}")
print(f"The pressure peaks at lambda = 7^(1/6) = {7 ** (1 / 6):.3f} and then FALLS: the first puff is the hardest,")
print("and of two connected balloons the bigger one grows at the expense of the smaller (a classic instability).")
