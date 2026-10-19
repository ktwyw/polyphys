"""Elementary Polymer Physics - Week 1 - Example 4: the Flory (most probable) distribution.

In step-growth polymerisation every functional group has reacted with probability p
(the extent of reaction). The chance that a chain picked at random has exactly x units is
n_x = (1 - p) p^(x-1): a geometric distribution. Its averages are X_n = 1/(1-p),
X_w = (1+p)/(1-p) and D = 1 + p -> 2 at high conversion. The same distribution describes
radical polymerisation dominated by chain transfer.
Reading: R&C Chapter 1 (molar mass distributions); Hiemenz & Lodge Section 2.4.
"""

from polyphys.molar_mass import flory, flory_averages
from polyphys.polymerization import flory_number_fraction, flory_weight_fraction

m0 = 113.0  # g/mol, repeat unit of nylon-6 (-NH-(CH2)5-CO-)

print(
    f"{'p':>6} {'X_n':>7} {'X_w':>7} {'D':>6} {'M_n [g/mol]':>12} {'M_w [g/mol]':>12}   (discrete sum vs exact formula)"
)
for p in (0.5, 0.9, 0.95, 0.99, 0.995, 0.999):
    d = flory(p, m0)  # discrete distribution summed by polyphys
    mn, mw, disp = flory_averages(p, m0)  # exact closed forms
    xn, xw = d.degree_of_polymerization(m0)
    print(f"{p:>6} {xn:>7.1f} {xw:>7.1f} {d.dispersity:>6.3f} {mn:>12,.0f} {mw:>12,.0f}   exact D = {disp:.3f}")
print("X_n = 1/(1-p): 99 % conversion gives only 100 units; 99.9 % is needed for 1000 units.")
print("Step-growth polymers must therefore be made with extremely clean, balanced chemistry.\n")

p = 0.99
print(f"Number and weight fractions of x-mers at p = {p}:")
print(f"{'x':>5} {'n_x':>9} {'w_x':>9}")
for x in (1, 2, 5, 10, 50, 100, 200, 500):
    print(f"{x:>5} {flory_number_fraction(x, p):>9.5f} {flory_weight_fraction(x, p):>9.5f}")
print("Unreacted monomer (x = 1) is the MOST NUMEROUS species even at 99 % conversion (n_1 = 1 - p),")
print("but it carries almost no mass. The weight fraction peaks near x = X_n = 100.")

d = flory(p, m0)
print(f"\nAt p = {p}: weight fraction of chains below M_n = {d.cumulative_weight_fraction(d.Mn):.3f};")
print(f"            weight fraction of oligomers (x <= 10) = {d.cumulative_weight_fraction(10 * m0):.4f}")
print("The oligomers would be removed (or reacted on) during melt devolatilisation.")
