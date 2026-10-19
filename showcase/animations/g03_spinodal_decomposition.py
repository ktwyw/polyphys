"""Animation 3: spinodal decomposition of a quenched symmetric polymer blend (Cahn-Hilliard-Cook without noise).

A 50/50 blend of two polymers with N_A = N_B = N is quenched to chi N = 3, inside the spinodal (chi_s N = 2).
Composition waves of wavevector q_max = q_c / sqrt(2) grow fastest and form a bicontinuous pattern that then
coarsens as L(t) ~ t^(1/3). The model is d phi/dt = lap[ df/dphi - 2 kappa lap phi ] with the Flory-Huggins
free energy f = [phi ln phi + (1-phi) ln(1-phi)]/N + chi phi(1-phi) and the de Gennes (RPA) gradient
coefficient kappa = b^2 / (36 phi(1-phi)) taken at phi = 1/2 (R&C sec. 4.5; Strobl ch. 3). It is integrated
with a stabilised semi-implicit Fourier spectral scheme (numpy FFT). Prints the dominant wavevector against
linear theory and the late-stage domain compositions against the binodal. Saves spinodal_decomposition.gif.

# requires: numpy, matplotlib, pillow
"""

import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from PIL import Image  # noqa: E402

from polyphys import solutions, viz  # noqa: E402

QUICK = os.environ.get("POLYPHYS_QUICK") == "1"
rng = np.random.default_rng(3)
t_start = time.perf_counter()

# Free energy per site multiplied by N (units kT/N); lengths in R_g = b sqrt(N/6), so N kappa = 2/3 R_g^2.
N, chi_N, phi0 = 100, 3.0, 0.5
kappa = 2.0 / 3.0
n = 64 if QUICK else 128
dx = 0.5  # grid spacing [R_g]
t_end = 300.0 if QUICK else 800.0
n_frames = 30 if QUICK else 72

f2 = 1 / phi0 + 1 / (1 - phi0) - 2 * chi_N  # N f''(phi0) < 0 inside the spinodal
q_c = np.sqrt(-f2 / (2 * kappa))
q_max = q_c / np.sqrt(2)
k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
q2 = k[:, None] ** 2 + k[None, :] ** 2
q_abs = np.sqrt(q2)
A_stab = 10.0  # stabilising linear term >= max N f''(phi) over the compositions that occur


class CompactPillowWriter(PillowWriter):
    """PillowWriter that quantises each frame to 64 colours without dithering: smooth colour fields then
    compress far better in GIF (about 3x smaller files than the default dithered conversion)."""

    def grab_frame(self, **savefig_kwargs):
        super().grab_frame(**savefig_kwargs)
        frame = self._frames[-1].convert("RGB")
        self._frames[-1] = frame.quantize(colors=64, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)


def mu(phi):
    p = np.clip(phi, 1e-9, 1 - 1e-9)
    return np.log(p / (1 - p)) + chi_N * (1 - 2 * p)


def radial_average(field_hat2):
    """Circular average of |phi_q|^2 in shells of width 2 pi / (n dx)."""
    dq = 2 * np.pi / (n * dx)
    idx = np.rint(q_abs / dq).astype(int).ravel()
    s = np.bincount(idx, weights=field_hat2.ravel()) / np.maximum(np.bincount(idx), 1)
    return np.arange(len(s)) * dq, s


phi = phi0 + 0.005 * rng.standard_normal((n, n))
frame_times = np.r_[0.0, np.geomspace(2.0, t_end, n_frames - 1)]
frames, spectra, sizes = [], [], []
t, fi = 0.0, 0
lin_times, lin_spectra = (0.5, 3.0), []
while fi < len(frame_times):
    dt = 0.002 if t < 3.5 else min(0.5, 0.05 + 0.01 * t)  # small steps for an accurate linear regime
    if lin_times and len(lin_spectra) < 2 and t >= lin_times[len(lin_spectra)] - 1e-9:
        lin_spectra.append(radial_average(np.abs(np.fft.fft2(phi - phi.mean())) ** 2)[1])
    if t >= frame_times[fi] - 1e-9:
        qq, s = radial_average(np.abs(np.fft.fft2(phi - phi.mean())) ** 2)
        s_mean = float((qq[1:] * s[1:]).sum() / s[1:].sum())  # first moment <q> of S(q)
        frames.append((t, phi.copy()))
        spectra.append(s)
        sizes.append((t, 2 * np.pi / s_mean))
        fi += 1
    phi_hat = np.fft.fft2(phi)
    rhs = phi_hat - dt * q2 * (np.fft.fft2(mu(phi)) - A_stab * phi_hat)
    phi = np.real(np.fft.ifft2(rhs / (1 + dt * q2 * (A_stab + 2 * kappa * q2))))
    t += dt

# Linear regime: S(q, t2) / S(q, t1) = exp(2 R(q) (t2 - t1)) with R = q^2 (-N f'' - 2 kappa q^2); fit R(q).
qq = radial_average(np.ones((n, n)))[0]
good = (qq > 0) & (qq < 1.2 * q_c)  # beyond q_c the modes decay to round-off level
R = np.log(lin_spectra[1][good] / lin_spectra[0][good]) / (2 * (lin_times[1] - lin_times[0]))
a, b = np.linalg.lstsq(np.vstack([qq[good] ** 2, -(qq[good] ** 4)]).T, R, rcond=None)[0]
q_max_sim = np.sqrt(a / (2 * b))
ts, Ls = np.array(sizes[1:]).T
late = ts > 0.15 * t_end
coarsening = np.polyfit(np.log(ts[late]), np.log(Ls[late]), 1)[0]
hist, edges = np.histogram(frames[-1][1], bins=200, range=(0, 1))
centres = 0.5 * (edges[1:] + edges[:-1])
phi_rich = centres[100 + np.argmax(hist[100:])]
phi_bin = solutions.binodal_symmetric(N, chi_N / N)[1]

print(f"Symmetric blend N = {N}, chi N = {chi_N}, {n}x{n} grid, box {n * dx:g} R_g, t_end = {t_end:g}")
print(f"{'quantity':<42} {'simulation':>11} {'theory':>9}")
print(f"{'fastest-growing q_max R_g (from R(q) fit)':<42} {q_max_sim:>11.3f} {q_max:>9.3f}")
print(f"{'growth-rate prefactor -N f-dprime':<42} {a:>11.3f} {-f2:>9.3f}")
print(f"{'gradient coefficient 2 N kappa / R_g^2':<42} {b:>11.3f} {2 * kappa:>9.3f}")
print(f"{'domain size exponent L ~ t^x (late)':<42} {coarsening:>11.3f} {1 / 3:>9.3f}")
print(f"{'composition of A-rich domains':<42} {phi_rich:>11.3f} {phi_bin:>9.3f}")
print(
    f"q_max = q_c / sqrt(2) = {q_max:.3f} / R_g: initial wavelength {2 * np.pi / q_max:.1f} R_g; final L = {Ls[-1]:.1f} R_g."
)
print("Interfaces become sharp and the domains reach the binodal compositions while the pattern coarsens.")

cmap = LinearSegmentedColormap.from_list(
    "blend", ["#0d1b3e", "#1d4e89", "#5fa8d3", "#f6f1e7", "#f4a261", "#d1495b", "#5c1a33"]
)
with viz.style("slides"):
    fig = plt.figure(figsize=(6, 4.5))
    ax = fig.add_axes((0.01, 0.06, 0.62, 0.83))
    axs = fig.add_axes((0.74, 0.58, 0.24, 0.32))
    axl = fig.add_axes((0.74, 0.12, 0.24, 0.32))
    img = ax.imshow(frames[0][1], cmap=cmap, vmin=0.0, vmax=1.0, interpolation="bicubic", origin="lower")
    ax.set_axis_off()
    title = ax.set_title("", fontsize=13)
    fig.text(
        0.01, 0.955, rf"Spinodal decomposition of a polymer blend, $\chi N$ = {chi_N:g}", fontsize=13, weight="bold"
    )
    fig.text(0.01, 0.025, "Cahn-Hilliard + Flory-Huggins, polyphys showcase", fontsize=8, color="0.45")
    qplot = qq[1:] / q_max
    (sline,) = axs.plot([], [], color=viz.COLORS["vermillion"], lw=1.6)
    axs.axvline(1.0, color="0.4", lw=0.8, ls=":")
    s_top = max(s.max() for s in spectra)
    axs.set(xlim=(0, 2.2), yscale="log", ylim=(s_top * 1e-6, s_top * 3))
    axs.set_xlabel(r"$q / q_{max}$", fontsize=10)
    axs.set_ylabel("S(q)", fontsize=10)
    axs.tick_params(labelsize=8)
    axs.set_yticks([])
    axs.minorticks_off()
    (lline,) = axl.loglog([], [], "o-", color=viz.COLORS["blue"], ms=2, lw=1.2)
    tt = np.geomspace(0.15 * t_end, t_end, 10)
    axl.loglog(tt, Ls[-1] * (tt / t_end) ** (1 / 3), "k--", lw=0.8)
    axl.text(0.1 * t_end, Ls[-1] * 1.1, r"$t^{1/3}$", fontsize=9)
    axl.set(xlim=(1.5, t_end * 1.3), ylim=(0.7 * Ls.min(), 1.6 * Ls.max()))
    axl.set_xlabel("t", fontsize=10)
    axl.set_ylabel(r"$L(t)/R_g$", fontsize=10)
    axl.tick_params(labelsize=8, which="both")
    axl.set_yticks([5, 10, 20, 40], ["5", "10", "20", "40"])
    axl.set_yticks([], minor=True)
    axl.yaxis.labelpad = 1

    def draw(i):
        tt_i, field = frames[i]
        img.set_data(field)
        title.set_text(f"t = {tt_i:7.1f}")
        if i > 0:
            sline.set_data(qplot, spectra[i][1:])
            lline.set_data(ts[:i], Ls[:i])
        return img, title, sline, lline

    anim = FuncAnimation(fig, draw, frames=len(frames), blit=False)
    anim.save("spinodal_decomposition.gif", writer=CompactPillowWriter(fps=12), dpi=75)
    draw(len(frames) - 1)
    fig.savefig("spinodal_decomposition_final.png", dpi=150)
size_mb = os.path.getsize("spinodal_decomposition.gif") / 1e6
print(f"Saved spinodal_decomposition.gif ({len(frames)} frames, {size_mb:.1f} MB) and spinodal_decomposition_final.png")
print(f"Run time {time.perf_counter() - t_start:.1f} s")
