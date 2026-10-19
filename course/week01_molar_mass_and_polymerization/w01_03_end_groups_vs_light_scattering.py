"""Elementary Polymer Physics - Week 1 - Example 3: M_n from end groups, M_w from light scattering.

Counting chain ends (titration, NMR) counts molecules, so it gives M_n = mass / moles of chains.
Light scattering weights each chain by its mass, so it gives M_w. Measuring both on the same
sample gives the dispersity. We also show how the averages of a blend of two samples follow
from the weight fractions: 1/M_n = sum w_i / M_n,i and M_w = sum w_i M_w,i.
Reading: R&C Chapter 1 (molar mass distributions); Hiemenz & Lodge Sections 1.7 and 8.4.
"""

from polyphys.molar_mass import Distribution, flory

# --- end-group titration of a polyester with one -COOH end per chain (illustrative data)
sample_mass = 2.000  # g of polymer dissolved
koh_conc = 0.0500  # mol/L of KOH titrant
koh_volume = 3.85  # mL used to neutralise the -COOH groups
moles_chains = koh_conc * koh_volume / 1000  # mol of COOH = mol of chains (one COOH per chain)
mn = sample_mass / moles_chains  # g/mol
print(
    f"End-group titration: {koh_volume} mL of {koh_conc} M KOH neutralise {moles_chains * 1e3:.3f} mmol of chain ends"
)
print(f"  M_n = {sample_mass} g / {moles_chains:.3e} mol = {mn:,.0f} g/mol")

# --- light scattering on the same sample
mw = 20600.0  # g/mol from the Zimm plot (Week 6)
print(f"Light scattering:   M_w = {mw:,.0f} g/mol")
print(
    f"Dispersity D = M_w / M_n = {mw / mn:.2f}  -> close to 2, as expected for a step-growth polyester (Flory distribution)"
)

# --- sensitivity: a 5 % error in the titre moves M_n by 5 %
print(
    f"A 5 % titration error changes M_n to {sample_mass / (1.05 * moles_chains):,.0f} or {sample_mass / (0.95 * moles_chains):,.0f} g/mol."
)
print("End-group analysis loses precision above M_n ~ 20-50 kg/mol: there are too few ends to count.")

# --- blending two samples (weight fractions w1 + w2 = 1)
mn1, mw1 = mn, mw
mn2, mw2 = 60000.0, 120000.0  # a higher-M sample, also D = 2
w1 = 0.5
mn_blend = 1.0 / (w1 / mn1 + (1 - w1) / mn2)
mw_blend = w1 * mw1 + (1 - w1) * mw2
print(
    f"\n50/50 blend by mass with a 60/120 kg/mol sample: M_n = {mn_blend:,.0f} g/mol, M_w = {mw_blend:,.0f} g/mol, D = {mw_blend / mn_blend:.2f}"
)

# cross-check with two explicit Flory distributions mixed with polyphys
m0 = 100.0  # g/mol per repeat unit (illustrative)
blend = flory(1 - m0 / mn1, m0).mixed_with(flory(1 - m0 / mn2, m0), weight_ratio=(1 - w1) / w1)
print(f"Check with explicit distributions: {blend.summary()}")
print("Blending raises M_w linearly in w but M_n harmonically: a blend is always broader than its parts.")

# which average matters where?
d = Distribution([mn1, mn2], weight_fractions=[w1, 1 - w1])
print(
    f"\n(For a two-component mixture of uniform chains the same rules give M_n = {d.Mn:,.0f}, M_w = {d.Mw:,.0f} g/mol.)"
)
