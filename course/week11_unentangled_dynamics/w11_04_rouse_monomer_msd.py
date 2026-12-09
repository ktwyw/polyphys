"""Elementary Polymer Physics - Week 11 - Example 4: mean-square displacement of a Rouse monomer.

A monomer in a chain does not diffuse freely. In scaling terms (continuous at t = tau_0 and t = tau_R),
MSD grows linearly up to b^2 at tau_0, subdiffusively as b^2 (t / tau_0)^(1/2) for tau_0 < t < tau_R,
and as N b^2 + 6 D_R (t - tau_R) for t > tau_R; we also plot the exact Rouse normal-mode sum.
Saves rouse_msd.png.
Reading: R&C Section 8.4.2 (Eq. 8.69-8.72) and Fig. 8.6.

# requires: matplotlib
"""

import matplotlib.pyplot as plt

from polyphys.dynamics import Rouse
from polyphys.polymers import POLYMERS

ps = POLYMERS["PS"]
T, zeta = 413.15, 1e-6  # 140 degC; illustrative Kuhn friction [kg/s]
chain = Rouse(N=100, b=ps.kuhn_length, zeta=zeta, temperature=T)  # a 72 kg/mol chain, entanglements ignored
print(f"Rouse chain: N = {chain.N:.0f}, b = {chain.b} nm, tau_0 = {chain.tau_0:.2e} s, tau_R = {chain.tau_R:.2e} s")
print(f"D_R = {chain.D:.2e} m2/s, coil size R = b sqrt(N) = {chain.b * chain.N**0.5:.1f} nm\n")

times = [10 ** (k / 8) for k in range(-56, 17)]  # 1e-7 .. ~1e2 s
msd = [chain.mean_square_displacement(t) for t in times]  # nm^2 (continuous 3-regime scaling)
msd_exact = [chain.monomer_msd_exact(t) for t in times]  # nm^2 (exact Rouse mode sum)
print(f"{'t [s]':>9} {'MSD [nm2]':>10} {'sqrt(MSD) [nm]':>15}  regime")
for t in [1e-6, chain.tau_0, 1e-3, 1e-2, chain.tau_R, 10.0, 100.0]:
    m = chain.mean_square_displacement(t)
    regime = (
        "free monomer (t^1)"
        if t < chain.tau_0
        else ("subdiffusive (t^1/2)" if t < chain.tau_R else "chain diffusion (t^1)")
    )
    print(f"{t:>9.2e} {m:>10.3g} {m**0.5:>15.2f}  {regime}")
print("\nInterpretation: between tau_0 and tau_R the monomer travels only ~b (t/tau_0)^(1/4) - the chain's")
print("connectivity slows it down; it reaches the coil size R only at t ~ tau_R, after which the whole")
print("chain moves together. Sub-diffusive monomer motion is a hallmark of polymers (seen in NMR, neutron spin echo).")

fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.loglog(times, msd, "k", lw=2, label="3-regime scaling MSD")
ax.loglog(times, msd_exact, "-.", c="C2", lw=1.6, label="exact Rouse mode sum")
t_sub = [t for t in times if chain.tau_0 < t < chain.tau_R]
ax.loglog(t_sub, [chain.b**2 * (t / chain.tau_0) ** 0.5 for t in t_sub], "--", c="C1", label=r"$b^2 (t/\tau_0)^{1/2}$")
ax.loglog(times, [6 * chain.D * t * 1e18 for t in times], ":", c="C0", label=r"$6 D_R t$ (centre of mass)")
ax.axvline(chain.tau_0, c="grey", lw=0.8)
ax.axvline(chain.tau_R, c="grey", lw=0.8)
ax.axhline(chain.b**2, c="grey", lw=0.8, ls="-.")
ax.axhline(chain.b**2 * chain.N, c="grey", lw=0.8, ls="-.")
ax.text(chain.tau_0 * 1.3, 1e-3, r"$\tau_0$")
ax.text(chain.tau_R * 1.3, 1e-3, r"$\tau_R$")
ax.text(2e-7, chain.b**2 * 1.3, r"$b^2$")
ax.text(2e-7, chain.b**2 * chain.N * 1.3, r"$R^2 = N b^2$")
ax.set(
    xlabel="t [s]",
    ylabel=r"$\langle \Delta r^2 \rangle$ [nm$^2$]",
    title="Monomer MSD in the Rouse model (PS, N = 100)",
)
ax.grid(alpha=0.3, which="both")
ax.legend(loc="upper left")
fig.tight_layout()
fig.savefig("rouse_msd.png", dpi=130)
print("Saved rouse_msd.png")
