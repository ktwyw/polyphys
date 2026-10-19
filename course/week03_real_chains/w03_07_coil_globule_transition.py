"""Elementary Polymer Physics - Week 3 - Example 7: the theta temperature and the coil-globule transition.

Below theta the two-body term is attractive (v < 0) and a single chain collapses; it is stopped
by the three-body repulsion w ~ b^6. With alpha = R / R_0 the mean-field free energy is
    F / kT = (3/2)(alpha^2 + alpha^-2) + (v/b^3) N^(1/2) alpha^-3 + (w/b^6) alpha^-6 .
The control parameter is x = (v/b^3) N^(1/2) ~ tau N^(1/2) with tau = (T - theta)/T: the transition
width shrinks as N^(-1/2), so long chains collapse abruptly just below theta. Saves coil_globule.png.
Reading: R&C Sections 3.3-3.4; Grosberg & Khokhlov, Statistical Physics of Macromolecules, Chapter 3.

# requires: numpy, matplotlib
"""

import matplotlib.pyplot as plt
import numpy as np

from polyphys.real_chain import flory_radius, globule_size

w = 1.0  # three-body coefficient w / b^6
alphas = np.logspace(-1.5, 1.5, 6000)


def alpha_min(v, N):
    """Global minimum of the mean-field free energy on a fine grid (lengths in units of b)."""
    f = 1.5 * (alphas**2 + alphas**-2) + v * np.sqrt(N) * alphas**-3 + w * alphas**-6
    return alphas[np.argmin(f)]


Ns = (100, 1000, 10000, 100000)
taus = np.linspace(-0.3, 0.3, 241)  # v / b^3 = tau (excluded volume in Kuhn units)
curves = {N: np.array([alpha_min(t, N) for t in taus]) for N in Ns}

print(f"alpha = R / R_0 versus v/b^3 = tau, three-body w = {w} b^6\n")
print(f"{'v/b^3':>7}" + "".join(f" {'N = ' + str(N):>11}" for N in Ns))
for t in (-0.3, -0.1, -0.03, -0.01, 0.0, 0.01, 0.03, 0.1, 0.3):
    i = int(np.argmin(np.abs(taus - t)))
    print(f"{t:>7.2f}" + "".join(f" {curves[N][i]:>11.3f}" for N in Ns))

print("\nAsymptotes for N = 10000:")
N = 10000
for t in (0.3, -0.3):
    i = int(np.argmin(np.abs(taus - t)))
    ref = flory_radius(N, 1.0, t) if t > 0 else globule_size(N, 1.0, t) * 2 ** (1 / 3)
    label = "Flory R_F = (v/b^3)^(1/5) N^(3/5) b" if t > 0 else "globule (2 w N/|v|)^(1/3)"
    print(f"  v/b^3 = {t:+.1f}: mean-field R = {curves[N][i] * N**0.5:.1f} b, {label} = {ref:.1f} b")

# transition width: tau where alpha = 0.75, scaled by N^(1/2)
print(f"\n{'N':>7} {'tau at alpha = 0.75':>20} {'tau * N^(1/2)':>14}")
for N in Ns:
    if curves[N].min() > 0.75:
        print(f"{N:>7} {'< ' + format(taus[0], '.2f'):>20} {'-':>14}   (short chain: collapse is very gradual)")
        continue
    t_half = float(np.interp(0.75, curves[N], taus))
    print(f"{N:>7} {t_half:>20.4f} {t_half * N**0.5:>14.2f}")
print("The collapse happens at |v|/b^3 ~ 5 N^(-1/2): the longer the chain, the closer to theta it collapses")
print("(for 2.6e7 g/mol PS, N ~ 36 000 Kuhn monomers, already at |v|/b^3 ~ 0.03).")
print("At theta itself alpha = 1.19 rather than 1: the three-body term still swells the chain slightly.")
print("In mean field the transition is continuous but sharpens with N; on the coil side alpha^5 ~ z,")
print("on the globule side R ~ N^(1/3) (a dense liquid droplet).")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
for N in Ns:
    ax1.plot(taus, curves[N], label=f"N = {N}")
    ax2.plot(taus * np.sqrt(N), curves[N], label=f"N = {N}")
ax1.set(xlabel="v / b^3  (~ (T - theta)/T)", ylabel="alpha = R / R_0", title="coil-globule transition")
ax2.set(xlabel="z ~ (v / b^3) N^(1/2)", ylabel="alpha", xlim=(-30, 30), title="scaled with N^(1/2)")
for ax in (ax1, ax2):
    ax.axvline(0, color="grey", lw=0.8, ls=":")
    ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig("coil_globule.png", dpi=150)
print("Saved coil_globule.png")
