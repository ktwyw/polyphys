"""Example 1 - The polymer database: chain statistics and thermal data of common polymers.

Every flexible polymer is characterised on large scales by two numbers: the Kuhn length b
and the molar mass M_K of a Kuhn monomer, so that <R^2> = N_K b^2 with N_K = M / M_K.
Flory's characteristic ratio C_inf = <R^2> / (n l^2) measures the local stiffness relative
to a freely jointed chain of n backbone bonds of length l. Melts are also described by the
entanglement molar mass M_e, the tube diameter a = b sqrt(M_e / M_K) and the packing length p.

Reading: R&C Table 2.1 and Section 2.3 (Kuhn length); Section 9.1 (entanglements).
"""

from polyphys.polymers import CHI_PARAMETERS, MARK_HOUWINK, POLYMERS

print("Chain statistics (Rubinstein & Colby, Table 2.1)")
print(
    f"{'polymer':>8} {'M_mon [g/mol]':>13} {'C_inf':>6} {'b [nm]':>7} {'M_K [g/mol]':>12} {'rho [g/cm3]':>12} {'v_K [nm3]':>10}"
)
for key, p in POLYMERS.items():
    print(
        f"{key:>8} {p.monomer_mass:>13.2f} {p.characteristic_ratio:>6.1f} {p.kuhn_length:>7.2f} "
        f"{p.kuhn_mass:>12.0f} {p.density:>12.3f} {p.kuhn_volume:>10.3f}"
    )

print("\nThermal transitions and entanglements")
print(f"{'polymer':>8} {'Tg [K]':>7} {'Tm [K]':>7} {'M_e [g/mol]':>12} {'N_e':>6} {'a [nm]':>7} {'p [nm]':>7}")
for key, p in POLYMERS.items():
    tm = f"{p.Tm:.0f}" if p.Tm else "amorph."
    me = f"{p.entanglement_mass:.0f}" if p.entanglement_mass else "-"
    ne = f"{p.entanglement_segments:.1f}" if p.entanglement_segments else "-"
    a = f"{p.tube_diameter:.1f}" if p.tube_diameter else "-"
    print(f"{key:>8} {p.Tg:>7.0f} {tm:>7} {me:>12} {ne:>6} {a:>7} {p.packing_length:>7.3f}")

print("\nMark-Houwink parameters ([eta] = K M^a, [eta] in mL/g):")
for (poly, solv), mh in MARK_HOUWINK.items():
    print(f"  {poly:>5} in {solv:<12} T = {mh.temperature - 273.15:5.1f} degC  K = {mh.K:.4f}  a = {mh.a:.3f}")

print("\nFlory interaction parameters chi(T) = A + B/T:")
for pair, cm in CHI_PARAMETERS.items():
    theta = f", theta = {cm.theta_temperature - 273.15:.1f} degC" if cm.theta_temperature else ""
    print(f"  {pair[0]}/{pair[1]:<12} A = {cm.A:+.4f}, B = {cm.B:+7.1f} K  -> chi(298 K) = {cm.chi(298.15):.3f}{theta}")

print("\nReading the tables:")
print("  - Bulky side groups (PS, PMMA) raise C_inf and b: the chain is locally stiffer.")
print("  - M_e ranges from ~1 kg/mol (PE, PB) to ~13 kg/mol (PS): thin chains entangle more easily.")
print("  - The tube diameter a ~ 3-9 nm is a few Kuhn lengths; the packing length p < 1 nm.")
