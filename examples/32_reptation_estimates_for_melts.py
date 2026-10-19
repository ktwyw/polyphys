"""Example 32 - Reptation estimates for entangled melts of PS, PE, PI and PDMS.

In an entangled melt each chain is confined to a tube of diameter a = b sqrt(N_e) by its neighbours.
It relaxes in stages: Rouse motion of entanglement strands up to tau_e = tau_0 N_e^2, Rouse motion
of the whole chain inside the tube up to tau_R = tau_0 N^2, and escape from the tube by reptation at
tau_rep = 3 tau_0 N^3 / N_e = 3 Z tau_R. Then eta_0 = (pi^2/12) G_N tau_rep ~ M^3 and D ~ M^-2.
The only material input besides the database is the Kuhn-monomer friction zeta, calibrated here from
one representative zero-shear viscosity per polymer.

Reading: R&C Sections 9.1-9.4; Doi & Edwards, "The Theory of Polymer Dynamics", Chapters 6-7.
"""

from polyphys.dynamics import EntangledMelt
from polyphys.polymers import POLYMERS

# Representative zero-shear viscosities of linear, narrow-ish melts (order-of-magnitude literature values)
references = {
    # polymer: (T [K], M_ref [g/mol], eta_0(M_ref) [Pa s], note)
    "PS": (453.15, 1.0e5, 2.0e3, "180 degC"),
    "PE": (463.15, 1.0e5, 3.4e3, "190 degC, eta_0 = 3.4e-15 M_w^3.6"),
    "PI": (298.15, 1.0e5, 2.0e4, "25 degC"),
    "PDMS": (298.15, 1.0e5, 4.0e1, "25 degC"),
}
masses = [1.0e5, 2.0e5, 5.0e5, 1.0e6]

for abbr, (T, m_ref, eta_ref, note) in references.items():
    poly = POLYMERS[abbr]
    trial = EntangledMelt(poly, m_ref, T, 1.0e-10)
    zeta = 1.0e-10 * eta_ref / trial.viscosity  # eta_0 is proportional to zeta
    ref = EntangledMelt(poly, m_ref, T, zeta)
    print(
        f"{poly.name} at {T - 273.15:.0f} degC: calibrated to eta_0 = {eta_ref:.3g} Pa s at {m_ref:.0e} g/mol ({note})"
    )
    print(
        f"  zeta = {zeta:.2e} kg/s, tau_0 = {ref.tau_0:.2e} s, N_e = {ref.N_e:.1f}, a = {poly.tube_diameter:.1f} nm, "
        f"G_N = {ref.plateau_modulus / 1e6:.2f} MPa"
    )
    print(
        f"{'M [g/mol]':>10} {'Z':>6} {'tau_e [s]':>10} {'tau_R [s]':>10} {'tau_rep [s]':>11} {'D [m^2/s]':>10} "
        f"{'eta_0 DE [Pa s]':>15} {'eta_0 ~M^3.4':>13}"
    )
    for m in masses:
        melt = EntangledMelt(poly, m, T, zeta)
        eta_34 = eta_ref * (m / m_ref) ** 3.4
        print(
            f"{m:>10.0e} {melt.Z:>6.1f} {melt.tau_e:>10.2e} {melt.tau_R:>10.2e} {melt.tau_rep:>11.2e} "
            f"{melt.D:>10.2e} {melt.viscosity:>15.3g} {eta_34:>13.3g}"
        )
    print()

melt = EntangledMelt(POLYMERS["PS"], 1e6, 453.15, 1.0)
print(f"Ratios are material-independent: tau_rep / tau_R = 3 Z (= {melt.tau_rep / melt.tau_R:.0f} for PS 1e6),")
print(f"tau_R / tau_e = Z^2 (= {melt.tau_R / melt.tau_e:.0f}).")
print("\nWhat this means: one friction coefficient per polymer fixes all time scales. Reptation predicts")
print("eta_0 ~ M^3; real melts follow M^3.4 because contour-length fluctuations and constraint release")
print("speed up relaxation of moderately entangled chains, so the DE column falls below the empirical one")
print("at large M by (Z_ref/Z)^0.4. For the same reason, calibrating zeta with pure reptation underestimates")
print("tau_0 and tau_e (possibly several-fold). PE (N_e ~ 7) is 12x more entangled than PS at equal M, and PDMS,")
print("150 K above its T_g at room temperature, has a 13x shorter tau_0 than PI.")
