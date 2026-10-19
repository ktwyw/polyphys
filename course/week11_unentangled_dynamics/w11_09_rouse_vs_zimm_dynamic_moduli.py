"""Elementary Polymer Physics - Week 11 - Example 9: dynamic moduli G'(w), G''(w) - Rouse (slope 1/2) versus Zimm (slope 2/3).

Each normal mode is a Maxwell element of strength kT per chain, so in oscillatory shear
    G'(w) = nu kT sum_p (w t_p)^2 / (1 + (w t_p)^2),     G''(w) = nu kT sum_p w t_p / (1 + (w t_p)^2)
with stress times t_p = tau_p / 2. Rouse: tau_p ~ p^-2 gives G' = G'' ~ w^(1/2) at intermediate w.
Zimm (theta): tau_p ~ p^-3/2 gives G', G'' ~ w^(2/3) with G''/G' = tan(pi/3) = sqrt(3).
Below the slowest mode both are terminal: G' ~ w^2, G'' ~ w. Saves rouse_zimm_moduli.png.
Reading: R&C Section 8.7 (Eq. 8.143-8.150, Fig. 8.14); Ferry "Viscoelastic Properties of Polymers" Ch. 9-10.

# requires: numpy, matplotlib
"""

import math

import matplotlib.pyplot as plt
import numpy as np

from polyphys.dynamics import zimm_mode_time

N_MODES = 100_000  # modes p = 1..N (a long chain gives a wide power-law window); reduced units nu kT = 1, tau_1 = 1


def moduli(omega: float, stress_times) -> tuple[float, float]:
    x = omega * stress_times
    return float(np.sum(x**2 / (1 + x**2))), float(np.sum(x / (1 + x**2)))


p = np.arange(1, N_MODES + 1, dtype=float)
models = {
    "Rouse": 1.0 / (2 * p**2),
    "Zimm (theta)": zimm_mode_time(p, 1.0, 0.5) / 2,  # works element-wise on a numpy array
    "Zimm (good, nu=0.588)": zimm_mode_time(p, 1.0, 0.588) / 2,
}
omegas = [10 ** (k / 10) for k in range(-20, 71)]  # 0.01 .. 1e7 in units of 1/tau_1
curves = {name: [moduli(w, ts) for w in omegas] for name, ts in models.items()}

print("Local slopes d ln G / d ln w and loss tangent (reduced units: tau_1 = 1, nu kT = 1, N = 10^5 modes):")
hdr = ["slope G'", "slope G''", "tan d"]
print(
    f"{'w tau_1':>8} | {'Rouse ' + hdr[0]:>14} {hdr[1]:>10} {hdr[2]:>6} | {'Zimm ' + hdr[0]:>13} {hdr[1]:>10} {hdr[2]:>6}"
)
for w in [0.01, 1.0, 1e2, 1e3, 1e4, 1e5]:
    row = []
    for name in ["Rouse", "Zimm (theta)"]:
        g1, g2 = moduli(w, models[name]), moduli(1.05 * w, models[name])
        row += [math.log(g2[0] / g1[0]) / math.log(1.05), math.log(g2[1] / g1[1]) / math.log(1.05), g1[1] / g1[0]]
    print(
        f"{w:>8.0e} | {row[0]:>14.3f} {row[1]:>10.3f} {row[2]:>6.2f} | {row[3]:>13.3f} {row[4]:>10.3f} {row[5]:>6.2f}"
    )
print("\nPredictions: terminal slopes 2 and 1; Rouse 1/2 with tan d = 1; Zimm 2/3 with tan d = sqrt(3) = 1.73;")
g1, g2 = moduli(1e4, models["Zimm (good, nu=0.588)"]), moduli(1.05e4, models["Zimm (good, nu=0.588)"])
print(
    f"good-solvent Zimm: slope of G' at w tau_1 = 1e4 is {math.log(g2[0] / g1[0]) / math.log(1.05):.3f}, 1/(3 nu) = {1 / (3 * 0.588):.3f}."
)
print("(G''/G' approaches sqrt(3) only slowly: the high-frequency end of the finite mode spectrum pulls it down.)")
print("Interpretation: oscillatory shear of dilute solutions (extrapolated to c -> 0, 'intrinsic moduli') follows")
print("Zimm, and melts of short chains follow Rouse - the frequency exponent tells which friction dominates.")

fig, ax = plt.subplots(figsize=(6.5, 4.6))
colors = {"Rouse": "C0", "Zimm (theta)": "C3", "Zimm (good, nu=0.588)": "C2"}
for name, vals in curves.items():
    if "good" in name:
        continue
    ax.loglog(omegas, [g[0] for g in vals], "-", c=colors[name], label=f"{name} G'")
    ax.loglog(omegas, [g[1] for g in vals], "--", c=colors[name], label=f"{name} G''")
w_ref = [1e2, 1e5]
ax.loglog(w_ref, [3 * (w / 1e2) ** 0.5 for w in w_ref], "k:", lw=1)
ax.text(1e4, 3 * 100**0.5 * 0.35, "slope 1/2")
ax.loglog(w_ref, [30 * (w / 1e2) ** (2 / 3) for w in w_ref], "k:", lw=1)
ax.text(3e2, 30 * 3 ** (2 / 3) * 3.0, "slope 2/3")
ax.set(
    xlabel=r"$\omega \tau_1$",
    ylabel=r"$G', G''$ / $\nu kT$",
    title="Rouse versus Zimm dynamic moduli (N = $10^5$ modes)",
)
ax.grid(alpha=0.3, which="both")
ax.legend(loc="upper left", fontsize="small")
fig.tight_layout()
fig.savefig("rouse_zimm_moduli.png", dpi=150)
print("Saved rouse_zimm_moduli.png")
