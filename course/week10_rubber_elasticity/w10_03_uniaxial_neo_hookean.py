"""Elementary Polymer Physics - Week 10 - Example 3: uniaxial neo-Hookean stress-strain, engineering vs true stress.

An incompressible affine network stretched to lambda along x contracts to lambda^(-1/2) sideways. The
free energy density (G/2)(lambda^2 + 2/lambda - 3) gives
    engineering stress  sigma_eng = F / A_0 = G (lambda - 1/lambda^2)
    true stress         sigma_true = F / A = lambda sigma_eng = G (lambda^2 - 1/lambda)
At small strain eps = lambda - 1 both reduce to sigma = 3 G eps = E eps. The same law holds in
compression (lambda < 1), where the response is stiffer than linear.
Reading: R&C Section 7.1.2 (Eq. 7.32-7.36); Treloar Ch. 5.
"""

from polyphys.rubber import network_free_energy, stretch_for_stress, uniaxial_stress, youngs_modulus

G = 0.40e6  # Pa, a typical soft vulcanisate
print(f"Neo-Hookean rubber, G = {G / 1e6:.2f} MPa, E = 3G = {youngs_modulus(G) / 1e6:.2f} MPa")
print(
    f"{'lambda':>7} {'strain %':>9} {'sigma_eng [MPa]':>16} {'sigma_true [MPa]':>17} {'E*eps [MPa]':>12} {'W [kJ/m^3]':>11}"
)
for lam in (0.5, 0.7, 0.9, 0.99, 1.01, 1.1, 1.5, 2.0, 3.0, 4.0, 5.0):
    s_eng = uniaxial_stress(lam, G)
    s_true = uniaxial_stress(lam, G, true_stress=True)
    w = network_free_energy((lam, lam**-0.5, lam**-0.5), G)
    print(
        f"{lam:>7.2f} {(lam - 1) * 100:>9.0f} {s_eng / 1e6:>16.3f} {s_true / 1e6:>17.3f} "
        f"{youngs_modulus(G) * (lam - 1) / 1e6:>12.3f} {w / 1e3:>11.1f}"
    )
print("Hooke's law with E = 3G holds only for strains of a few % (already 10 % off at 10 % strain). In tension")
print("the engineering stress grows ever more slowly (the cross-section thins) while the true stress rises as")
print("lambda^2. In compression the rubber stiffens.\n")

# --- a rubber band
w_mm, t_mm, l0_mm = 2.0, 1.0, 80.0
a0 = w_mm * t_mm * 1e-6  # m^2
print(f"A rubber band {w_mm} mm x {t_mm} mm, unstretched length {l0_mm:.0f} mm:")
print(f"{'length [mm]':>12} {'force [N]':>10} {'width [mm]':>11}")
for lam in (1.5, 2.0, 3.0, 4.0):
    print(f"{lam * l0_mm:>12.0f} {uniaxial_stress(lam, G) * a0:>10.2f} {w_mm / lam**0.5:>11.2f}")
lam_1n = stretch_for_stress(1.0 / a0, G)
print(f"Hanging 1 N (about 100 g) on it stretches it to lambda = {lam_1n:.2f} ({lam_1n * l0_mm:.0f} mm).")
print("Real rubber bands stiffen beyond lambda ~ 4-5 (finite extensibility, strain-induced crystallisation):")
print("see Examples 6 and 12.")
