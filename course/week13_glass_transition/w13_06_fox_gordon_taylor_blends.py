"""Elementary Polymer Physics - Week 13 - Example 6: Tg of miscible blends and random copolymers.

A miscible blend or a random copolymer shows ONE glass transition between those of the components.
The Fox equation 1/Tg = w1/Tg1 + w2/Tg2 has no adjustable parameter; Gordon-Taylor,
Tg = (w1 Tg1 + k w2 Tg2)/(w1 + k w2), adds k ~ (rho1 Delta alpha_2)/(rho2 Delta alpha_1) in theory but
in practice a fit parameter. Part A fits k to illustrative DSC data of PS/PPO blends (a classic miscible pair, used in
Noryl). Part B designs a styrene / n-butyl acrylate latex copolymer that forms a film at room temperature.
A single, composition-dependent Tg is the standard test for blend miscibility (Week 9).
Reading: Hiemenz & Lodge Chapter 12; Fox, Bull. Am. Phys. Soc. 1, 123 (1956); Gordon & Taylor, J. Appl. Chem. 2, 493 (1952).
"""

from polyphys.glass_transition import fox_equation, gordon_taylor

TG_PS, TG_PPO = 373.0, 489.0  # K
# Illustrative DSC midpoints for PS/PPO blends (w = weight fraction PS); generated with Gordon-Taylor k ~ 0.55.
W_PS = [1.0, 0.8, 0.6, 0.5, 0.4, 0.2, 0.0]
TG_DATA = [373.0, 387.6, 403.5, 414.9, 424.6, 453.3, 489.0]


def sse(k):
    return sum((gordon_taylor(w, TG_PS, TG_PPO, k) - t) ** 2 for w, t in zip(W_PS, TG_DATA))


k_best = min((0.2 + 0.001 * i for i in range(1800)), key=sse)
print("Part A - PS/PPO miscible blends (illustrative DSC data)")
print(f"{'w_PS':>5} {'Tg data [K]':>12} {'Fox [K]':>8} {'linear [K]':>11} {f'G-T k={k_best:.2f} [K]':>15}")
for w, t in zip(W_PS, TG_DATA):
    fox = fox_equation([w, 1.0 - w], [TG_PS, TG_PPO])
    lin = w * TG_PS + (1.0 - w) * TG_PPO
    gt = gordon_taylor(w, TG_PS, TG_PPO, k_best)
    print(f"{w:>5.2f} {t:>12.1f} {fox:>8.1f} {lin:>11.1f} {gt:>15.1f}")
rms_fox = (sum((fox_equation([w, 1 - w], [TG_PS, TG_PPO]) - t) ** 2 for w, t in zip(W_PS, TG_DATA)) / len(W_PS)) ** 0.5
rms_gt = (sse(k_best) / len(W_PS)) ** 0.5
print(f"rms deviation: Fox {rms_fox:.1f} K, Gordon-Taylor {rms_gt:.1f} K")
print(f"Note: Gordon-Taylor with k = Tg1/Tg2 = {TG_PS / TG_PPO:.3f} reproduces Fox almost exactly.")

print("\nPart B - styrene (S) / n-butyl acrylate (BA) latex for a room-temperature coating")
TG_PBA = 219.0  # K (-54 degC)
print(f"{'w_S':>5} {'Tg Fox [K]':>11} {'Tg [degC]':>10}")
for w in (0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0):
    t = fox_equation([w, 1.0 - w], [TG_PS, TG_PBA])
    print(f"{w:>5.1f} {t:>11.1f} {t - 273.15:>10.1f}")
target = 273.15 + 10.0  # Tg ~ 10 degC so particles coalesce at room temperature but the film is not tacky
w_s = (1.0 / target - 1.0 / TG_PBA) / (1.0 / TG_PS - 1.0 / TG_PBA)
print(
    f"Target Tg = 10 degC -> w_S = {w_s:.3f} (check: {fox_equation([w_s, 1 - w_s], [TG_PS, TG_PBA]) - 273.15:.1f} degC)"
)
print("\nWhat this means: the Tg of a random copolymer or miscible blend is tunable continuously between the")
print("component values - the main formulation lever for coatings, adhesives and impact-modified plastics.")
print("Two separate Tg's in a blend, unchanged from the pure components, signal phase separation.")
