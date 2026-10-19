"""Example 40 - Glass transition of miscible blends and plasticised PVC (Fox and Gordon-Taylor).

A miscible blend shows a single T_g between those of its components. The Fox equation
1/T_g = w_1/T_g1 + w_2/T_g2 needs no adjustable parameter; the Gordon-Taylor equation
T_g = (w_1 T_g1 + k w_2 T_g2)/(w_1 + k w_2) has one (k; k = 1 is the linear rule and Fox is the
special case k = T_g1/T_g2). Plasticisers are low-T_g miscible diluents: dioctyl phthalate (DOP)
turns rigid PVC (T_g ~ 81 degC) into flexible PVC for cables, hoses and flooring. Plasticiser
contents are quoted in phr (parts per hundred parts of resin by mass).

Reading: Fox, Bull. Am. Phys. Soc. 1, 123 (1956); Gordon & Taylor, J. Appl. Chem. 2, 493 (1952);
Sperling, "Introduction to Physical Polymer Science", Section 8.8.
"""

from polyphys.constants import KELVIN_OFFSET
from polyphys.glass_transition import fox_equation, gordon_taylor, plasticizer_fraction_for_tg

C = KELVIN_OFFSET

# ---------------------------------------------------------------------------- 1) PS / PPO blend
tg_ps, tg_ppo = 373.15, 488.15  # K; PPO = poly(2,6-dimethyl-1,4-phenylene oxide), miscible with PS
k_fox = tg_ps / tg_ppo
print("1) PS / PPO, a classic miscible blend (T_g: PS 100 degC, PPO 215 degC)")
print(f"{'w_PPO':>6} {'Fox [degC]':>11} {'linear k=1':>11} {'G-T k=0.5':>10} {'G-T k=T_g1/T_g2':>16}")
for w in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0):
    fox = fox_equation([1 - w, w], [tg_ps, tg_ppo])
    print(
        f"{w:>6.1f} {fox - C:>11.1f} {gordon_taylor(1 - w, tg_ps, tg_ppo, 1.0) - C:>11.1f} "
        f"{gordon_taylor(1 - w, tg_ps, tg_ppo, 0.5) - C:>10.1f} {gordon_taylor(1 - w, tg_ps, tg_ppo, k_fox) - C:>16.1f}"
    )
print(f"   The last column (k = {k_fox:.3f}) is identical to Fox: Fox is Gordon-Taylor with k = T_g1/T_g2.")
print("   Commercial PS/PPO blends (e.g. 50/50) are used where PS alone would soften in boiling water.")

# ---------------------------------------------------------------------------- 2) plasticised PVC
tg_pvc, tg_dop = 354.0, 190.0  # K (81 degC; DOP about -83 degC)
print("\n2) PVC plasticised with DOP (Fox equation)")
print(f"{'DOP [phr]':>9} {'w_DOP':>6} {'T_g [K]':>8} {'T_g [degC]':>11}   state at 23 degC")
for phr in (0, 10, 20, 30, 40, 50, 60, 80, 100):
    w = phr / (100.0 + phr)
    tg = fox_equation([1 - w, w], [tg_pvc, tg_dop])
    state = (
        "rigid (glassy)" if tg > 296.15 + 10 else ("leathery (near T_g)" if tg > 296.15 - 10 else "flexible (rubbery)")
    )
    print(f"{phr:>9.0f} {w:>6.3f} {tg:>8.1f} {tg - C:>11.1f}   {state}")

print("\n   How much DOP for a given T_g?")
for target_c in (40.0, 20.0, 0.0, -20.0):
    w = plasticizer_fraction_for_tg(target_c + C, tg_pvc, tg_dop)
    print(f"   T_g = {target_c:>5.0f} degC needs w_DOP = {w:.3f}  ({100 * w / (1 - w):.0f} phr)")

print("\nWhat this means:")
print("  - A single, composition-dependent T_g is the usual practical test of blend miscibility.")
print("  - About 30-50 phr DOP brings T_g below room temperature: flexible PVC is 25-35 % plasticiser by mass.")
print("  - Fox is a first estimate; measured PVC/DOP transitions broaden and deviate from it, so Gordon-Taylor")
print("    with k fitted to DSC data is used for design. Plasticiser migration slowly reverses the effect.")
