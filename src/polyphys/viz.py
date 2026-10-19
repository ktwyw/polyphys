"""Publication-quality figures for polymer physics (optional; requires matplotlib).

The rest of polyphys has no dependencies; this module imports matplotlib only when used.

Features
--------
* :func:`style` - a context manager with journal-ready settings (font sizes, inward ticks,
  thin lines, tight layout, 300 dpi) in ``"paper"``, ``"slides"`` or ``"poster"`` flavours.
* :data:`COLORS` - the Okabe-Ito palette, distinguishable by readers with colour-vision deficiency
  and still readable when printed in greyscale.
* :func:`savefig` - save one figure as vector (PDF/SVG) and raster (PNG) in one call.
* Ready-made charts: :func:`phase_diagram_chart`, :func:`force_extension_chart`,
  :func:`dynamic_moduli_chart`, :func:`distribution_chart`, :func:`chain_conformation`.
* :func:`label_panels` - add (a), (b), (c) labels to multi-panel figures.

Example
-------
>>> import matplotlib
>>> matplotlib.use("Agg")
>>> from polyphys import viz
>>> with viz.style("paper"):
...     fig, ax = viz.figure(width="single")
...     _ = viz.phase_diagram_chart(ax, N=100)
"""

from __future__ import annotations

import contextlib
import logging
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path

COLORS = {
    "black": "#000000",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
}
"""Okabe-Ito colour-blind-safe palette."""

CYCLE = [COLORS[c] for c in ("blue", "vermillion", "green", "orange", "purple", "sky", "black")]

WIDTHS = {"single": 3.5, "onehalf": 5.5, "double": 7.2}
"""Figure widths in inches for typical journal layouts."""

_PRESETS = {
    "paper": {
        "font.size": 8,
        "axes.labelsize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "lines.linewidth": 1.1,
        "axes.linewidth": 0.6,
    },
    "slides": {
        "font.size": 14,
        "axes.labelsize": 14,
        "legend.fontsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "lines.linewidth": 2.2,
        "axes.linewidth": 1.0,
    },
    "poster": {
        "font.size": 20,
        "axes.labelsize": 20,
        "legend.fontsize": 16,
        "xtick.labelsize": 16,
        "ytick.labelsize": 16,
        "lines.linewidth": 3.0,
        "axes.linewidth": 1.4,
    },
}


def _mpl():
    try:
        import matplotlib
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError("polyphys.viz needs matplotlib: pip install matplotlib") from exc
    return matplotlib, plt


@contextlib.contextmanager
def style(kind: str = "paper") -> Iterator[None]:
    """Temporarily apply publication settings: ``with viz.style("paper"): ...``."""
    if kind not in _PRESETS:
        raise ValueError(f"kind must be one of {sorted(_PRESETS)}")
    matplotlib, _ = _mpl()
    from cycler import cycler

    params = {
        "axes.prop_cycle": cycler(color=CYCLE),
        "axes.spines.top": True,
        "axes.spines.right": True,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "legend.frameon": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "font.family": "sans-serif",
        "mathtext.fontset": "dejavusans",
    }
    params.update(_PRESETS[kind])
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    with matplotlib.rc_context(params):
        yield


def figure(width: str | float = "single", aspect: float = 0.75, nrows: int = 1, ncols: int = 1, **kwargs):
    """Create a figure sized for a journal column. ``width`` is 'single', 'onehalf', 'double' or inches."""
    _, plt = _mpl()
    w = WIDTHS.get(width, width) if isinstance(width, str) else width
    return plt.subplots(nrows, ncols, figsize=(w, w * aspect), constrained_layout=True, **kwargs)


def savefig(fig, path: str | Path, formats: Iterable[str] = ("pdf", "png")) -> list[Path]:
    """Save ``fig`` in several formats (``path`` without extension). Returns the files written."""
    base = Path(path)
    base.parent.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in formats:
        target = base.with_suffix("." + fmt)
        fig.savefig(target)
        written.append(target)
    return written


def label_panels(axes, labels: str = "abcdefgh", x: float = 0.0, y: float = 1.02) -> None:
    """Write (a), (b), ... just above the top-left corner of each axis."""
    for ax, letter in zip(list(getattr(axes, "flat", axes)), labels):
        ax.text(x, y, f"({letter})", transform=ax.transAxes, fontweight="bold", va="bottom", ha="left")


# ---------------------------------------------------------------------------- #
# Ready-made polymer-physics charts
# ---------------------------------------------------------------------------- #
def phase_diagram_chart(ax=None, N: float = 100, N_B: float = 1.0, chi_max: float | None = None, n_points: int = 40):
    """Binodal and spinodal of a Flory-Huggins solution (N_B = 1) or blend in the chi-phi plane."""
    from .solutions import binodal, critical_point, spinodal_compositions

    _, plt = _mpl()
    ax = ax or plt.gca()
    phi_c, chi_c = critical_point(N, N_B)
    chi_max = chi_max or chi_c * 1.6
    chis = [chi_c + (chi_max - chi_c) * (i / n_points) ** 1.5 for i in range(1, n_points + 1)]
    bl, bh, sl, sh, cs = [], [], [], [], []
    for chi in chis:
        b = binodal(N, chi, N_B)
        s = spinodal_compositions(N, chi, N_B)
        if b and s:
            bl.append(b[0])
            bh.append(b[1])
            sl.append(s[0])
            sh.append(s[1])
            cs.append(chi)
    ax.plot(bl[::-1] + [phi_c] + bh, cs[::-1] + [chi_c] + cs, color=COLORS["blue"], label="binodal")
    ax.plot(sl[::-1] + [phi_c] + sh, cs[::-1] + [chi_c] + cs, "--", color=COLORS["vermillion"], label="spinodal")
    ax.plot(phi_c, chi_c, "o", color=COLORS["black"], ms=4, zorder=5)
    ax.set(xlabel=r"volume fraction $\phi$", ylabel=r"$\chi$", xlim=(0, 1))
    ax.invert_yaxis()  # chi decreases with temperature for UCST systems: hot at the top
    ax.legend(loc="lower right")
    return ax


def force_extension_chart(
    ax=None, N: float = 100, b: float = 1.0, temperature: float = 300.0, models=("gaussian", "fjc", "wlc")
):
    """Force-extension curves of the Gaussian, freely jointed and worm-like chain models (pN vs x/L)."""
    from .single_chain import force_extension_curve

    _, plt = _mpl()
    ax = ax or plt.gca()
    names = {"gaussian": "Gaussian spring", "fjc": "freely jointed (Langevin)", "wlc": "worm-like (Marko-Siggia)"}
    for m in models:
        if m == "wlc":
            rows = force_extension_curve("wlc", N * b, b / 2.0, temperature)
        else:
            rows = force_extension_curve(m, N, b, temperature)
        xs, fs = zip(*rows)
        ax.semilogy(xs, fs, label=names[m])
    ax.set(xlabel=r"extension $x / R_{max}$", ylabel="force [pN]", xlim=(0, 1))
    ax.legend(loc="upper left")
    return ax


def dynamic_moduli_chart(ax, model, omegas: Sequence[float] | None = None, labels=("G'", "G''")):
    """G' and G'' of any object with ``storage_modulus`` and ``loss_modulus`` methods on log-log axes."""
    omegas = omegas or [10 ** (i / 10) for i in range(-30, 31)]
    ax.loglog(omegas, [model.storage_modulus(w) for w in omegas], color=COLORS["blue"], label=labels[0])
    ax.loglog(omegas, [model.loss_modulus(w) for w in omegas], "--", color=COLORS["vermillion"], label=labels[1])
    ax.set(xlabel=r"$\omega$ [rad/s]", ylabel="modulus [Pa]")
    ax.legend(loc="lower right")
    return ax


def distribution_chart(ax, distribution, label: str | None = None, log_x: bool = True, kind: str = "weight"):
    """Weight (or number) fraction versus molar mass for a :class:`~polyphys.molar_mass.Distribution`."""
    ms = distribution.molar_masses
    ws = distribution.weight_fractions if kind == "weight" else distribution.number_fractions
    if log_x:
        import math

        # convert to a density per log M so that areas are comparable
        pts = sorted(zip(ms, ws))
        xs = [m for m, _ in pts]
        ys = []
        for i, (m, w) in enumerate(pts):
            left = pts[i - 1][0] if i > 0 else None
            right = pts[i + 1][0] if i + 1 < len(pts) else None
            if left and right:
                dln = 0.5 * math.log(right / left)
            elif right:
                dln = math.log(right / m)
            elif left:
                dln = math.log(m / left)
            else:
                dln = 1.0
            ys.append(w / dln if dln > 0 else w)
        ax.semilogx(xs, ys, label=label)
        ax.set(xlabel="M [g/mol]", ylabel=f"{kind} fraction per ln M")
    else:
        ax.plot(ms, ws, label=label)
        ax.set(xlabel="M [g/mol]", ylabel=f"{kind} fraction")
    if label:
        ax.legend()
    return ax


def chain_conformation(ax, coords, color=None, lw: float = 1.0, project: tuple[int, int] = (0, 1), ends: bool = True):
    """Draw a chain conformation (array of shape (n, 3) or list of points) projected on two axes."""
    i, j = project
    xs = [p[i] for p in coords]
    ys = [p[j] for p in coords]
    ax.plot(xs, ys, "-", color=color or COLORS["blue"], lw=lw)
    if ends:
        ax.plot(xs[0], ys[0], "o", color=COLORS["green"], ms=5, zorder=5)
        ax.plot(xs[-1], ys[-1], "s", color=COLORS["vermillion"], ms=5, zorder=5)
    ax.set_aspect("equal")
    ax.set(xlabel="x", ylabel="y")
    return ax


def master_curve_chart(
    ax,
    isotherms: Sequence[tuple[float, Sequence[float], Sequence[float]]],
    shifts: Sequence[float],
    reference: float,
    ylabel: str = "G' [Pa]",
):
    """Overlay shifted isotherms (T, omega, G) with shift factors a_T to show a master curve."""
    _, plt = _mpl()
    cmap = plt.get_cmap("viridis")
    temps = [t for t, _, _ in isotherms]
    lo, hi = min(temps), max(temps)
    for (t, ws, gs), a_t in zip(isotherms, shifts):
        c = cmap((t - lo) / (hi - lo) if hi > lo else 0.5)
        ax.loglog([w * a_t for w in ws], gs, "o-", ms=3, color=c, label=f"{t:.0f} K")
    ax.set(xlabel=rf"$\omega a_T$ [rad/s] (ref. {reference:.0f} K)", ylabel=ylabel)
    ax.legend(fontsize="x-small", ncol=2)
    return ax
