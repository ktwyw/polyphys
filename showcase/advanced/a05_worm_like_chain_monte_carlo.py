"""Advanced 5: Monte Carlo of worm-like chains - Kratky-Porod size and Marko-Siggia force-extension.

A worm-like chain (WLC) is a semiflexible filament with bending stiffness kappa and persistence length l_p
(dsDNA: l_p = 50 nm). Part 1 samples discrete WLCs with polyphys.simulation.worm_like_chain and compares
<R^2> with the Kratky-Porod result 2 l_p L - 2 l_p^2 (1 - exp(-L/l_p)) (R&C sec. 2.3.3). Part 2 pulls on the
chain: a checkerboard Metropolis simulation (numpy, many chains in parallel) of E/kT = -kappa sum t_i.t_(i+1)
- (f l / kT) sum t_i,z, validated against the exact transfer-matrix solution of the same discrete chain.
The exact continuum WLC (Marko & Siggia, Macromolecules 28, 8759 (1995)) is then used to show the ~10 %
error of their widely used interpolation formula f l_p/kT = 1/(4(1 - x/L)^2) - 1/4 + x/L (Bouchiat et al. 1999).
Saves wlc_monte_carlo.pdf/.png.

# requires: numpy, scipy, matplotlib
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from scipy.linalg import expm  # noqa: E402
from scipy.special import spherical_in  # noqa: E402

from polyphys import ideal_chain, simulation, single_chain, viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(11)
t_start = time.perf_counter()

KAPPA = 10.0  # bending stiffness in kT (bond length l = 1)
c_bond = 1 / np.tanh(KAPPA) - 1 / KAPPA  # <cos theta> between successive bonds (Langevin function)
LP = -1 / np.log(c_bond)  # persistence length of the discrete chain, in bonds (<t_i . t_j> = exp(-|i-j|/l_p))
print(f"Discrete WLC: kappa = {KAPPA:g} kT, <cos theta> = {c_bond:.4f}, persistence length l_p = {LP:.3f} bonds")

# ---------------------------------------------------------------------------- Part 1: chain size
n_bonds, n_chains = 200, (40 if QUICK else 300)
chains = [simulation.worm_like_chain(n_bonds, KAPPA, rng=rng) for _ in range(n_chains)]
seg = np.unique(np.geomspace(1, n_bonds, 18).astype(int))
r2_sim, r2_sem = [], []
for n in seg:  # the discrete WLC is a stationary Markov chain: every sub-chain of n bonds is a sample
    per_chain = np.array([((c[n:] - c[:-n]) ** 2).sum(axis=1).mean() for c in chains])
    r2_sim.append(per_chain.mean())
    r2_sem.append(per_chain.std(ddof=1) / np.sqrt(n_chains))
r2_sim, r2_sem = np.array(r2_sim), np.array(r2_sem)
r2_exact = seg * (1 + c_bond) / (1 - c_bond) - 2 * c_bond * (1 - c_bond**seg) / (1 - c_bond) ** 2  # discrete chain
r2_kp = np.array([ideal_chain.wlc_mean_square_end_to_end(n, LP) for n in seg])
r2_kp_nominal = np.array([ideal_chain.wlc_mean_square_end_to_end(n, KAPPA) for n in seg])

print(f"{'L/l_p':>7} {'<R^2> MC':>16} {'exact discrete':>15} {'Kratky-Porod':>13}")
show = {int(np.argmin(np.abs(seg / LP - v))) for v in (0.1, 0.3, 1, 3, 10, 30)}
for i, (n, a, e, d, k) in enumerate(zip(seg, r2_sim, r2_sem, r2_exact, r2_kp)):
    if i in show:
        print(f"{n / LP:>7.2f} {a:>9.2f} +/- {e:<4.2f} {d:>15.2f} {k:>13.2f}")
chi2 = float(np.mean(((r2_sim[1:] - r2_exact[1:]) / r2_sem[1:]) ** 2))  # n = 1 is exact (bond length 1)


# ---------------------------------------------------------------------------- exact force-extension curves
def discrete_extension(F, n, lmax=90, dh=1e-4):
    """Exact <z>/L of an n-bond discrete WLC at force F = f l_p / kT by a transfer matrix in the Y_l0 basis."""
    ell = np.arange(lmax + 1)
    cmat = np.zeros((lmax + 1, lmax + 1))
    off = (ell[:-1] + 1) / np.sqrt((2 * ell[:-1] + 1) * (2 * ell[:-1] + 3))  # <l|cos theta|l+1>
    cmat[ell[:-1], ell[:-1] + 1] = off
    cmat[ell[:-1] + 1, ell[:-1]] = off
    bend = 4 * np.pi * spherical_in(ell, KAPPA) * np.exp(-KAPPA)  # exp(kappa t.t') = sum 4 pi i_l Y_lm Y_lm*

    def log_z(h):
        a = expm(h * cmat)  # multiplication by exp(h cos theta)
        v = a[:, 0].copy()
        log_norm = 0.0
        for _ in range(n - 1):
            v = a @ (bend * v)
            s = np.abs(v).max()
            v /= s
            log_norm += np.log(s)
        return log_norm + np.log(v[0])

    h = F / LP
    return (log_z(h + dh) - log_z(h - dh)) / (2 * dh) / n


def continuum_extension(F, lmax=120):
    """Exact <z>/L of an infinitely long continuous WLC: ground state of H = l(l+1)/2 - F cos theta."""
    ell = np.arange(lmax + 1)
    off = (ell[:-1] + 1) / np.sqrt((2 * ell[:-1] + 1) * (2 * ell[:-1] + 3))
    cmat = np.diag(off, 1) + np.diag(off, -1)
    _, vecs = np.linalg.eigh(np.diag(ell * (ell + 1) / 2.0) - F * cmat)
    psi = vecs[:, 0]
    return float(psi @ cmat @ psi)  # Hellmann-Feynman: x/L = -dE0/dF


def marko_siggia_F(x):
    """Dimensionless Marko-Siggia force f l_p/kT, evaluated with the library in SI units (DNA, 298 K)."""
    kT_over_lp = 1.380649e-23 * 298.0 / 50e-9
    return single_chain.wlc_force(x * 1000.0, 1000.0, 50.0, 298.0) / kT_over_lp


# ---------------------------------------------------------------------------- Part 2: Metropolis under tension
def random_rotations(m, max_angle):
    """m rotation matrices about random axes by angles uniform in (-max_angle, max_angle) (Rodrigues)."""
    axis = rng.normal(size=(m, 3))
    axis /= np.linalg.norm(axis, axis=1, keepdims=True)
    ang = rng.uniform(-max_angle, max_angle, size=m)
    kx = np.zeros((m, 3, 3))
    kx[:, 0, 1], kx[:, 0, 2], kx[:, 1, 2] = -axis[:, 2], axis[:, 1], -axis[:, 0]
    kx -= kx.transpose(0, 2, 1)
    s, c = np.sin(ang)[:, None, None], np.cos(ang)[:, None, None]
    return np.eye(3) + s * kx + (1 - c) * kx @ kx


def pivot_moves(t, h, max_angle=0.6):
    """Rotate the tangents i >= k of every chain rigidly (a pivot). Only the bend at k and the field energy
    change; these collective moves relax the slow overall orientation that local moves barely touch."""
    m, n, _ = t.shape
    k = rng.integers(0, n, size=m)
    rot = random_rotations(m, max_angle)
    tail = np.arange(n)[None, :] >= k[:, None]  # (m, n)
    rotated = np.einsum("mij,mnj->mni", rot, t)
    d_field = -h * ((rotated[..., 2] - t[..., 2]) * tail).sum(axis=1)
    rows = np.arange(m)
    has_prev = k > 0
    prev = t[rows, np.maximum(k - 1, 0)]
    d_bend = -KAPPA * ((rotated[rows, k] - t[rows, k]) * prev).sum(axis=1) * has_prev
    accept = rng.random(m) < np.exp(-np.clip(d_field + d_bend, -50, 50))
    move = tail & accept[:, None]
    t[move] = rotated[move]
    return accept.mean()


def metropolis(F, t, sweeps, burn_in, step=0.45):
    """Checkerboard Metropolis (local tangent moves + pivots) for M chains of N tangents t (M, N, 3).
    Returns the per-chain mean z-extension and the acceptance rate of the local moves."""
    h = F / LP
    m, n, _ = t.shape
    zsum, count, acc = np.zeros(m), 0, 0.0
    for sweep in range(burn_in + sweeps):
        for _ in range(2):
            pivot_moves(t, h)
        for parity in (0, 1):
            idx = np.arange(parity, n, 2)
            nb = np.zeros((m, len(idx), 3))
            left, right = idx - 1, idx + 1
            ok_l, ok_r = left >= 0, right < n
            nb[:, ok_l] += t[:, left[ok_l]]
            nb[:, ok_r] += t[:, right[ok_r]]
            old = t[:, idx]
            new = old + step * rng.normal(size=old.shape)
            new /= np.linalg.norm(new, axis=2, keepdims=True)  # symmetric proposal on the sphere
            d_e = -KAPPA * ((new - old) * nb).sum(axis=2) - h * (new[..., 2] - old[..., 2])
            accept = rng.random(d_e.shape) < np.exp(-np.clip(d_e, -50, 50))
            t[:, idx] = np.where(accept[..., None], new, old)
            acc += accept.mean() / 2
        if sweep >= burn_in:
            zsum += t[:, :, 2].mean(axis=1)
            count += 1
    return zsum / max(count, 1), acc / max(burn_in + sweeps, 1)


M, N = (40, 100) if QUICK else (128, 150)
forces = [0.2, 1.0, 5.0, 30.0] if QUICK else [0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
sweeps, burn_in = (250, 200) if QUICK else (700, 300)
t = np.diff(np.array(chains[:M] * (M // len(chains[:M]) + 1))[:M, : N + 1], axis=1)  # equilibrium start (Part 1)
metropolis(0.0, t, 0, 4 * burn_in)  # thermalise at zero force

print()
print(f"Force-extension, {M} chains of N = {N} bonds (L/l_p = {N / LP:.1f}); x/L = <z>/L")
print(f"{'f l_p/kT':>9} {'MC':>16} {'exact (N bonds)':>16} {'continuum WLC':>14} {'Marko-Siggia':>13} {'acc.':>5}")
mc, mc_err, exact_n, exact_inf, ms = [], [], [], [], []
for F in forces:
    z, acc = metropolis(F, t, sweeps, burn_in)
    mc.append(z.mean())
    mc_err.append(z.std(ddof=1) / np.sqrt(M))
    exact_n.append(discrete_extension(F, N))
    exact_inf.append(continuum_extension(F))
    ms.append(single_chain.wlc_extension(F * 1.380649e-23 * 298.0 / 50e-9, 1000.0, 50.0, 298.0) / 1000.0)
    print(
        f"{F:>9.2f} {mc[-1]:>9.4f} +/- {mc_err[-1]:<5.4f} {exact_n[-1]:>15.4f} {exact_inf[-1]:>14.4f} {ms[-1]:>13.4f} {acc:>5.2f}"
    )
mc, mc_err, exact_n = np.array(mc), np.array(mc_err), np.array(exact_n)
z_score = np.abs(mc - exact_n) / mc_err

# Error of the interpolation formula against the exact continuum curve, compared at the same extension.
F_grid = np.geomspace(0.01, 1000, 300 if QUICK else 1000)
x_exact = np.array([continuum_extension(F) for F in F_grid])
F_ms = np.array([marko_siggia_F(x) for x in x_exact])
rel_err = F_ms / F_grid - 1
k = int(np.argmax(np.abs(rel_err)))
F_chk = F_grid[(F_grid > 0.03) & (F_grid < 300)][:: (3 if QUICK else 10)]
x_err = np.array(
    [
        single_chain.wlc_extension(F * 1.380649e-23 * 298.0 / 50e-9, 1e3, 50.0, 298.0) / 1e3 / continuum_extension(F)
        - 1
        for F in F_chk
    ]
)
kx = int(np.argmax(np.abs(x_err)))

print()
print(f"{'check':<46} {'result':>10} {'reference':>10}")
print(f"{'<R^2> MC vs exact discrete chain, chi^2/point':<46} {chi2:>10.2f} {'~1':>10}")
print(f"{'<R^2>(L = 200 l) vs Kratky-Porod with l_p':<46} {r2_sim[-1] / r2_kp[-1]:>10.3f} {1.0:>10.3f}")
print(f"{'  ... with the nominal l_p = kappa l':<46} {r2_sim[-1] / r2_kp_nominal[-1]:>10.3f} {1.0:>10.3f}")
print(f"{'force-extension: max |MC - exact| / sigma':<46} {z_score.max():>10.2f} {'< 3':>10}")
low_f_label = f"low force slope (x/L)/(f l_p/kT), F = {forces[0]:g}"
print(f"{low_f_label:<46} {exact_inf[0] / forces[0]:>10.3f} {2 / 3:>10.3f}")
print(f"{'max error of Marko-Siggia x/L at fixed force':<46} {x_err[kx]:>+10.1%} {'~ -10%':>10}")
print(f"{'  ... located at f l_p/kT':<46} {F_chk[kx]:>10.2f} {'':>10}")
print(f"{'max error of Marko-Siggia force at fixed x/L':<46} {rel_err[k]:>+10.1%} {'':>10}")
print(f"{'  ... located at x/L':<46} {x_exact[k]:>10.2f} {'':>10}")
print("The simulation and the transfer matrix agree within statistics; the interpolation formula is exact at")
print("both ends (linear spring and 1 - x/L ~ f^(-1/2)) but in between underestimates the extension by up to")
print("~8% (equivalently, overestimates the force at a given extension by up to ~17%) near f ~ kT / l_p.")
print("Note: simulation.worm_like_chain(N, l_p) uses kappa = l_p / l, giving an actual l_p = kappa - 1/2 approx.")

with viz.style("paper"):
    fig, (ax1, ax2, ax3) = viz.figure("double", aspect=0.33, ncols=3)
    L = seg.astype(float)
    ax1.errorbar(
        L / LP,
        r2_sim / (2 * LP * L),
        yerr=r2_sem / (2 * LP * L),
        fmt="o",
        ms=3,
        color=viz.COLORS["vermillion"],
        label="Monte Carlo",
    )
    ll = np.geomspace(0.05, 30, 100) * LP
    kp = np.array([ideal_chain.wlc_mean_square_end_to_end(x, LP) for x in ll])
    ax1.semilogx(ll / LP, kp / (2 * LP * ll), "k-", lw=0.8, label="Kratky-Porod")
    ax1.semilogx(ll / LP, ll / (2 * LP), ":", color="0.5", lw=0.8, label="rigid rod")
    ax1.axhline(1.0, color="0.5", lw=0.6, ls="--")
    ax1.set(xlabel=r"$L / l_p$", ylabel=r"$\langle R^2\rangle / (2 l_p L)$", ylim=(0, 1.1))
    ax1.legend(loc="lower right", fontsize="x-small")
    ff = np.geomspace(0.02, 100, 80)
    ax2.semilogx(ff, [continuum_extension(F) for F in ff], "-", color=viz.COLORS["blue"], label="exact continuum WLC")
    ax2.semilogx(
        ff,
        [single_chain.wlc_extension(F * 1.380649e-23 * 298 / 50e-9, 1e3, 50.0, 298.0) / 1e3 for F in ff],
        "--",
        color=viz.COLORS["green"],
        label="Marko-Siggia formula",
    )
    ax2.semilogx(forces, exact_n, "k+", ms=6, label=f"exact, {N} bonds")
    ax2.errorbar(
        forces, mc, yerr=mc_err, fmt="o", ms=3, mfc="none", color=viz.COLORS["vermillion"], label="Metropolis MC"
    )
    ax2.set(xlabel=r"$f\,l_p / kT$", ylabel=r"extension $x / L$", ylim=(0, 1))
    ax2.legend(loc="upper left", fontsize="xx-small")
    ax3.plot(x_exact, 100 * rel_err, color=viz.COLORS["green"])
    ax3.axhline(0, color="0.5", lw=0.6)
    ax3.set(xlabel=r"extension $x / L$", ylabel=r"$f_{MS} / f_{exact} - 1$ [%]", xlim=(0, 1))
    ax3.set_title("error of the interpolation formula", fontsize="small")
    viz.label_panels([ax1, ax2, ax3], y=1.03)
    files = viz.savefig(fig, "wlc_monte_carlo")
print("Saved", ", ".join(str(f) for f in files))
print(f"Run time {time.perf_counter() - t_start:.1f} s")
