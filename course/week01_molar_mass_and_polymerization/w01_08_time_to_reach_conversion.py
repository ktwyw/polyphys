"""Elementary Polymer Physics - Week 1 - Example 8: how long does a polyesterification take?

Step growth is a sequence of ordinary condensation reactions. With an external acid
catalyst the rate is second order in functional groups, 1/(1-p) = 1 + k [M]_0 t, so
X_n = 1/(1-p) grows LINEARLY in time. Without added catalyst the acid monomer catalyses
itself (third order), 1/(1-p)^2 = 1 + 2 k [M]_0^2 t, and X_n grows only as sqrt(t).
Either way most of the reaction time is spent on the last percent of conversion.
Reading: Hiemenz & Lodge Section 2.3; Odian, Principles of Polymerization, Section 2-2.
"""

from polyphys.polymerization import carothers, step_growth_time

c0 = 5.0  # mol/L of -COOH (and -OH) groups in the bulk melt (illustrative)
k_cat = 1.0e-3  # L/(mol s), externally catalysed (p-toluenesulfonic acid), illustrative
k_self = 2.0e-5  # L^2/(mol^2 s), self-catalysed by the diacid, illustrative

print(f"[M]_0 = {c0} mol/L; catalysed k = {k_cat} L/(mol s); self-catalysed k = {k_self} L^2/(mol^2 s)\n")
print(f"{'p':>6} {'X_n':>7} {'t catalysed [h]':>16} {'t self-cat. [h]':>16}")
for p in (0.5, 0.9, 0.95, 0.98, 0.99, 0.995, 0.999):
    t_cat = step_growth_time(k_cat, c0, p, catalysed=True)  # s
    t_self = step_growth_time(k_self, c0, p, catalysed=False)  # s
    print(f"{p:>6} {carothers(p):>7.0f} {t_cat / 3600:>16.2f} {t_self / 3600:>16.1f}")

t50 = step_growth_time(k_cat, c0, 0.5)
t99 = step_growth_time(k_cat, c0, 0.99)
t999 = step_growth_time(k_cat, c0, 0.999)
print(f"\nCatalysed: 50 % conversion in {t50 / 60:.1f} min, 99 % in {t99 / 3600:.1f} h, 99.9 % in {t999 / 3600:.1f} h.")
print(f"Going from p = 0.99 to 0.999 (X_n 100 -> 1000) takes {(t999 - t99) / t99:.0f} times as long as reaching 0.99.")
print("Self-catalysed: X_n ~ sqrt(t), so doubling X_n needs four times the reaction time.")
print("\nIn practice the last stage is run under vacuum at high temperature to remove the")
print("condensate (water) and shift the equilibrium - the kinetics above assume no reverse reaction.")

# What X_n is reached in an 8 h shift?
for label, k, catalysed in (("catalysed", k_cat, True), ("self-catalysed", k_self, False)):
    t = 8 * 3600.0  # s
    p = 1 - 1 / (1 + k * c0 * t) if catalysed else 1 - (1 + 2 * k * c0**2 * t) ** -0.5  # invert the rate laws
    print(f"After 8 h, {label:<15}: p = {p:.4f}, X_n = {carothers(p):.0f}")
