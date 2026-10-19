"""Elementary Polymer Physics - Week 14 - Example 12: Donnan equilibrium - salt exclusion and swelling pressure.

A polyelectrolyte gel (or a solution behind a dialysis membrane) holds fixed charges at concentration c_p.
Mobile ions equilibrate so that the product of salt concentrations is equal on both sides,
c_+ c_- (inside) = c_s^2 (outside), while the inside stays neutral: c_+ = c_- + c_p. Salt is therefore
partly excluded from the gel and the excess counterions exert an osmotic pressure
Pi = R T [sqrt(c_p^2 + 4 c_s^2) - 2 c_s]. This is why superabsorbents swell enormously in pure water but
much less in urine or saline, and why polyelectrolyte osmometry must be done in excess salt.
Reading: Flory, Principles of Polymer Chemistry Ch. XIII (swelling of ionic networks);
Dobrynin & Rubinstein, Prog. Polym. Sci. 30, 1049 (2005).
"""

from polyphys.polyelectrolytes import donnan_osmotic_pressure, donnan_ratio

# Superabsorbent: sodium polyacrylate gel. Fixed charge ~ 0.2 mol/L of swollen gel (illustrative).
CP = 0.20  # mol/L
print(f"Sodium polyacrylate gel with fixed-charge concentration c_p = {CP} mol/L (illustrative)")
print(f"{'bath':>22} {'c_s [mM]':>9} {'salt in/out':>12} {'Na+ inside [mM]':>16} {'Pi [kPa]':>9} {'Pi [atm]':>9}")
for name, cs in (
    ("deionised water", 1e-4),
    ("tap water", 5e-3),
    ("urine (~0.15 M)", 0.15),
    ("saline 0.9 %", 0.154),
    ("seawater", 0.5),
):
    r = donnan_ratio(CP, cs)
    co_in = r * cs  # coion (Cl-) concentration inside
    pi = donnan_osmotic_pressure(CP, cs)
    print(f"{name:>22} {cs * 1e3:>9.1f} {r:>12.3f} {(co_in + CP) * 1e3:>16.1f} {pi / 1e3:>9.1f} {pi / 101325:>9.2f}")

print("\nLimits: c_s << c_p gives Pi -> c_p R T (all counterions trapped, ideal-gas pressure);")
print("        c_s >> c_p gives Pi -> R T c_p^2 / (4 c_s) (salt screens: the Donnan pressure collapses).")

print("\nMembrane osmometry of NaPSS (M = 100 kg/mol, 206 g/mol per charge): Pi/c [Pa L/g] extrapolated to c -> 0")
M, M0, T = 1.0e5, 206.0, 298.15
concs = [0.5, 1.0, 2.0, 4.0]  # g/L
print(
    f"{'c_s [M]':>8} " + " ".join(f"{'Pi/c @' + str(c) + ' g/L':>15}" for c in concs) + f" {'apparent M [kg/mol]':>20}"
)
for cs in (0.001, 0.01, 0.1, 1.0):
    ys = []
    for c in concs:
        pi = c / M * 1e3 * 8.314 * T + donnan_osmotic_pressure(c / M0, cs, T)  # polymer + Donnan counterions [Pa]
        ys.append(pi / c)  # Pa L/g
    mx, my = sum(concs) / 4, sum(ys) / 4
    slope = sum((a - mx) * (b - my) for a, b in zip(concs, ys)) / sum((a - mx) ** 2 for a in concs)
    intercept = my - slope * mx  # = R T / M
    m_app = 8.314 * T / intercept * 1e3  # g/mol
    print(f"{cs:>8.3f} " + " ".join(f"{y:>15.1f}" for y in ys) + f" {m_app / 1e3:>20.1f}")
print("In excess salt the Donnan term grows as c^2 (it looks like a large second virial coefficient) and the")
print("intercept gives the true M; at low salt the counterions count as osmotic particles and M looks tiny.")
print("\nWhat this means: in pure water the trapped counterions give an osmotic pressure of several atmospheres")
print("(the superabsorbent swells ~100-fold); in saline it drops ~3x and the equilibrium swelling")
print("ratio falls with it. For osmometry, add >= 0.1 M salt and extrapolate to zero concentration.")
