"""Desktop explorer: a one- or two-mode Maxwell model in the time and frequency domains.

Run:  python showcase/apps/explorer_maxwell.py   (opens a window; needs a desktop, not a server)
Only matplotlib is required - no web framework.

Left: stress relaxation modulus G(t) after a step strain. Right: storage and loss moduli G'(omega), G''(omega).
Set G2 = 0 for a single Maxwell element: G' and G'' then cross at omega = 1/tau1 and the terminal slopes are 2 and 1.
A second, slower mode adds a shoulder - the first step towards the plateau of an entangled melt.

# requires: matplotlib, numpy
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.widgets import Slider

from polyphys import viz
from polyphys.viscoelasticity import GeneralizedMaxwell


def build():
    """Create the figure and widgets; returns (fig, widgets dict, update function)."""
    with viz.style("slides"):
        fig = plt.figure(figsize=(12, 6.5))
        ax_t = fig.add_axes([0.07, 0.40, 0.33, 0.52])
        ax_w = fig.add_axes([0.48, 0.40, 0.33, 0.52])
    ts = np.logspace(-4, 4, 300)
    ws = np.logspace(-4, 4, 300)
    (g_t,) = ax_t.loglog([], [], color=viz.COLORS["blue"], lw=2)
    ax_t.set(xlabel="t [s]", ylabel="G(t) [Pa]", xlim=(ts[0], ts[-1]), ylim=(1e2, 1e7))
    (g1,) = ax_w.loglog([], [], color=viz.COLORS["blue"], lw=2, label="G'")
    (g2,) = ax_w.loglog([], [], "--", color=viz.COLORS["vermillion"], lw=2, label="G''")
    (cross,) = ax_w.loglog([], [], "o", color=viz.COLORS["black"], ms=8)
    ax_w.set(xlabel=r"$\omega$ [rad/s]", ylabel="modulus [Pa]", xlim=(ws[0], ws[-1]), ylim=(1e0, 1e7))
    ax_w.legend(loc="lower right", fontsize=11)
    readout = fig.text(0.83, 0.90, "", family="monospace", fontsize=10, va="top")
    s_g1 = Slider(fig.add_axes([0.14, 0.24, 0.55, 0.03]), "log10 G1 [Pa]", 3.0, 7.0, valinit=6.0)
    s_t1 = Slider(fig.add_axes([0.14, 0.18, 0.55, 0.03]), "log10 tau1 [s]", -3.0, 3.0, valinit=-1.0)
    s_g2 = Slider(fig.add_axes([0.14, 0.12, 0.55, 0.03]), "G2 / G1", 0.0, 1.0, valinit=0.0)
    s_t2 = Slider(fig.add_axes([0.14, 0.06, 0.55, 0.03]), "log10 tau2 [s]", -3.0, 3.0, valinit=1.0)

    def model() -> GeneralizedMaxwell:
        G1, tau1 = 10**s_g1.val, 10**s_t1.val
        return GeneralizedMaxwell([G1, s_g2.val * G1], [tau1, 10**s_t2.val])

    def update(_=None):
        m = model()
        g_t.set_data(ts, [max(m.relaxation_modulus(t), 1e-30) for t in ts])
        g1.set_data(ws, [m.storage_modulus(w) for w in ws])
        g2.set_data(ws, [m.loss_modulus(w) for w in ws])
        wc = m.crossover_frequency()
        cross.set_data(([wc], [m.storage_modulus(wc)]) if wc else ([], []))
        wc_txt = f"{wc:.3g} rad/s" if wc else "none"
        readout.set_text(
            f"eta_0  = {m.zero_shear_viscosity:.3g} Pa s\n"
            f"tau_w  = {m.terminal_time:.3g} s\n"
            f"J_e^0  = {m.steady_state_compliance:.3g} 1/Pa\n"
            f"G'=G'' at\n  {wc_txt}\n"
            f"1/tau1 = {1 / 10**s_t1.val:.3g} rad/s"
        )
        fig.canvas.draw_idle()

    for s in (s_g1, s_t1, s_g2, s_t2):
        s.on_changed(update)
    update()
    return fig, {"G1": s_g1, "tau1": s_t1, "G2": s_g2, "tau2": s_t2}, update


if __name__ == "__main__":
    build()
    plt.show()
