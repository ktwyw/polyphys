"""Elementary Polymer Physics - Week 14 - Example 11: electrostatic stiffening - the OSF persistence length.

Bending a charged rod brings its charges closer together; screened at range 1/kappa, this costs energy
and adds an electrostatic contribution to the persistence length, l_OSF = l_B / (4 kappa^2 A_eff^2)
(Odijk; Skolnick and Fixman), with A_eff the Manning-renormalised charge spacing. Because kappa^2 is
proportional to the ionic strength, l_OSF ~ 1/I: tiny in physiological salt, dominant in deionised water.
We compute the total persistence length of DNA (intrinsic 50 nm) and of NaPSS (intrinsic ~1 nm) and the
resulting coil size of a 10 kbp DNA.
Reading: Odijk, J. Polym. Sci. Polym. Phys. 15, 477 (1977); Skolnick & Fixman, Macromolecules 10, 944 (1977);
Baumann et al., PNAS 94, 6185 (1997); Dobrynin & Rubinstein (2005) Section 4.
"""

import math

from polyphys.polyelectrolytes import debye_length, osf_persistence_length, total_persistence_length

L_DNA = 10_000 * 0.34  # nm, contour length of 10 kbp DNA
print(
    f"{'I [mM]':>7} {'1/kappa [nm]':>13} {'DNA l_OSF [nm]':>15} {'DNA l_p [nm]':>13} {'R (10 kbp) [nm]':>16}"
    f" {'NaPSS l_p [nm]':>15}"
)
for i_mm in (0.1, 1.0, 5.0, 10.0, 50.0, 150.0, 1000.0):
    i_s = i_mm * 1e-3
    l_osf = osf_persistence_length(0.17, i_s)
    lp = total_persistence_length(50.0, 0.17, i_s)
    # Worm-like chain mean-square end-to-end distance (no excluded volume)
    r2 = 2.0 * lp * L_DNA - 2.0 * lp**2 * (1.0 - math.exp(-L_DNA / lp))
    lp_pss = total_persistence_length(1.0, 0.25, i_s)
    print(f"{i_mm:>7.1f} {debye_length(i_s):>13.2f} {l_osf:>15.2f} {lp:>13.1f} {math.sqrt(r2):>16.0f} {lp_pss:>15.1f}")

print("\nExperiments (Baumann et al. 1997, single-molecule stretching) find l_p of DNA ~ 50 nm above ~10 mM")
print("rising to ~70-80 nm at ~1 mM; OSF with the Manning-renormalised charge gives the right trend but")
print("overshoots at very low salt (where the chain is no longer a weakly bent rod).")
print("\nWhat this means: in buffer DNA's stiffness is mechanical (base stacking), not electrostatic. Flexible")
print("polyelectrolytes like NaPSS change by two orders of magnitude: from ~1 nm in brine to hundreds of nm at 0.1 mM, so their")
print("solution viscosity and coil size depend strongly on salt - the polyelectrolyte effect.")
