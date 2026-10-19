"""Figures (matplotlib, Agg backend): the style presets apply and restore rcParams, every ready-made chart
draws the expected artists without error, and savefig writes each requested format into tmp_path."""

import pytest

matplotlib = pytest.importorskip("matplotlib")
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from polyphys import viz  # noqa: E402
from polyphys.molar_mass import flory  # noqa: E402
from polyphys.viscoelasticity import GeneralizedMaxwell, Maxwell  # noqa: E402


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_palette():
    assert len(viz.COLORS) == 8
    assert all(c.startswith("#") and len(c) == 7 for c in viz.COLORS.values())
    assert len(viz.CYCLE) == len(set(viz.CYCLE))


@pytest.mark.parametrize("kind", ["paper", "slides", "poster"])
def test_style_applies_and_restores(kind):
    before = matplotlib.rcParams["font.size"]
    with viz.style(kind):
        assert matplotlib.rcParams["font.size"] == viz._PRESETS[kind]["font.size"]
        assert matplotlib.rcParams["xtick.direction"] == "in"
    assert matplotlib.rcParams["font.size"] == before


def test_style_rejects_unknown_kind():
    with pytest.raises(ValueError):
        with viz.style("billboard"):
            pass


@pytest.mark.parametrize("width, inches", [("single", 3.5), ("double", 7.2), (5.0, 5.0)])
def test_figure_size(width, inches):
    fig, ax = viz.figure(width=width, aspect=0.5)
    assert fig.get_size_inches() == pytest.approx((inches, inches * 0.5))


def test_figure_grid_and_panel_labels():
    fig, axes = viz.figure("double", nrows=1, ncols=3)
    viz.label_panels(axes)
    texts = [t.get_text() for ax in axes for t in ax.texts]
    assert texts == ["(a)", "(b)", "(c)"]


def test_phase_diagram_chart():
    with viz.style("paper"):
        fig, ax = viz.figure()
        out = viz.phase_diagram_chart(ax, N=100)
    assert out is ax
    labels = [line.get_label() for line in ax.get_lines()]
    assert "binodal" in labels and "spinodal" in labels
    assert ax.yaxis_inverted()
    binodal = next(line for line in ax.get_lines() if line.get_label() == "binodal")
    xs = binodal.get_xdata()
    assert min(xs) > 0 and max(xs) < 1 and len(xs) > 10


def test_phase_diagram_chart_blend_without_axes():
    plt.figure()
    ax = viz.phase_diagram_chart(N=50, N_B=50, n_points=10)
    assert ax.get_xlim() == (0.0, 1.0)


def test_force_extension_chart():
    fig, ax = viz.figure()
    viz.force_extension_chart(ax, N=100, b=1.0)
    assert len(ax.get_lines()) == 3
    assert ax.get_yscale() == "log"
    fig2, ax2 = viz.figure()
    viz.force_extension_chart(ax2, models=("fjc",))
    assert len(ax2.get_lines()) == 1


def test_dynamic_moduli_chart():
    fig, ax = viz.figure()
    viz.dynamic_moduli_chart(ax, Maxwell(1e5, 0.1))
    g1, g2 = ax.get_lines()
    assert len(g1.get_xdata()) == 61
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    fig, ax = viz.figure()
    viz.dynamic_moduli_chart(ax, GeneralizedMaxwell([1e5, 1e4], [0.1, 10.0]), omegas=[0.1, 1.0, 10.0])
    assert len(ax.get_lines()[0].get_xdata()) == 3


@pytest.mark.parametrize("log_x, kind", [(True, "weight"), (False, "number")])
def test_distribution_chart(log_x, kind):
    fig, ax = viz.figure()
    viz.distribution_chart(ax, flory(0.99, 100.0, max_degree=2000), label="Flory", log_x=log_x, kind=kind)
    (line,) = ax.get_lines()
    assert len(line.get_xdata()) > 100
    assert ax.get_legend() is not None


def test_chain_conformation():
    np = pytest.importorskip("numpy")
    from polyphys.simulation import freely_jointed_chain

    fig, ax = viz.figure()
    viz.chain_conformation(ax, freely_jointed_chain(50, seed=1), project=(0, 2))
    assert len(ax.get_lines()) == 3  # backbone plus two end markers
    fig, ax = viz.figure()
    viz.chain_conformation(ax, np.zeros((3, 3)).tolist(), ends=False)
    assert len(ax.get_lines()) == 1


def test_master_curve_chart():
    fig, ax = viz.figure()
    ws = [0.1, 1.0, 10.0]
    isotherms = [(t, ws, [Maxwell(1e5, 1.0).storage_modulus(w) for w in ws]) for t in (400.0, 420.0, 440.0)]
    viz.master_curve_chart(ax, isotherms, [1.0, 0.1, 0.01], reference=400.0)
    assert len(ax.get_lines()) == 3
    assert ax.get_lines()[1].get_xdata()[0] == pytest.approx(0.01)


def test_savefig_writes_formats(tmp_path):
    with viz.style("paper"):
        fig, ax = viz.figure()
        viz.dynamic_moduli_chart(ax, Maxwell(1e5, 0.1))
        written = viz.savefig(fig, tmp_path / "sub" / "moduli", formats=("png", "pdf", "svg"))
    assert [p.suffix for p in written] == [".png", ".pdf", ".svg"]
    for p in written:
        assert p.exists() and p.stat().st_size > 0
    assert (tmp_path / "sub" / "moduli.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
