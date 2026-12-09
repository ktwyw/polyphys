"""GUIs: the Streamlit app is driven headlessly with AppTest; the matplotlib explorers through build()."""

import sys
from pathlib import Path

import pytest

APPS = Path(__file__).resolve().parent.parent / "showcase" / "apps"
PAGES = [
    "Chain dimensions",
    "Molar-mass distribution",
    "Flory–Huggins",
    "Force–extension",
    "Viscoelastic models",
    "Time–temperature superposition",
]


@pytest.fixture(scope="module")
def studio():
    pytest.importorskip("streamlit")
    pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(APPS / "polyphys_studio.py"), default_timeout=120).run()
    assert not at.exception
    return at


def test_streamlit_studio_all_pages(studio):
    at = studio
    assert list(at.sidebar.radio(key="page").options) == PAGES
    for page in PAGES:
        at.sidebar.radio(key="page").set_value(page).run()
        assert not at.exception, page
        assert len(at.metric) >= 1, page
        assert not at.error, page


def test_streamlit_studio_edge_cases(studio):
    at = studio
    # pure solvent: no mixing free energy -> message, not a crash
    at.sidebar.radio(key="page").set_value("Flory–Huggins").run()
    at.slider(key="fh_phi").set_value(0.0).run()
    assert at.error and not at.exception
    at.slider(key="fh_phi").set_value(0.1).run()
    at.slider(key="fh_chi").set_value(0.4).run()  # good solvent: miscible
    assert not at.error and not at.exception
    assert any(m.value == "one phase" for m in at.metric)
    # below the WLF divergence
    at.sidebar.radio(key="page").set_value("Time–temperature superposition").run()
    at.slider(key="tts_T").set_value(20.0).run()
    assert at.error and not at.exception
    # complete conversion is not a finite distribution
    at.sidebar.radio(key="page").set_value("Molar-mass distribution").run()
    at.slider(key="mmd_p").set_value(1.0).run()
    assert at.error and not at.exception
    # Standard linear solid with G_e = 0 reduces to Maxwell without ZeroDivisionError
    at.sidebar.radio(key="page").set_value("Viscoelastic models").run()
    at.selectbox(key="ve_kind").set_value("Standard linear solid").run()
    at.slider(key="ve_ge").set_value(0.0).run()
    assert not at.error and not at.exception
    # DNA overstretching warning above 60 pN is reachable
    at.sidebar.radio(key="page").set_value("Force–extension").run()
    at.slider(key="fe_f").set_value(70.0).run()
    assert not at.exception and len(at.warning) >= 1
    # High temperature above T_g + 150 K stays on the plotted WLF curve
    at.sidebar.radio(key="page").set_value("Time–temperature superposition").run()
    at.slider(key="tts_T").set_value(350.0).run()
    assert not at.error and not at.exception


def test_matplotlib_explorers():
    matplotlib = pytest.importorskip("matplotlib")
    pytest.importorskip("numpy")
    matplotlib.use("Agg")
    sys.path.insert(0, str(APPS))
    import explorer_flory_huggins
    import explorer_maxwell

    fig, widgets, _ = explorer_flory_huggins.build()
    widgets["N"].set_val(100.0)
    widgets["phi"].set_val(0.5)
    widgets["chi"].set_val(0.015)  # chi N = 1.5 < 2: one phase
    assert "miscible" in fig.texts[-1].get_text()
    widgets["chi"].set_val(0.03)  # chi N = 3 > 2: phase separation
    assert "two phases" in fig.texts[-1].get_text()
    widgets["N"].set_val(50.0)  # shorter chains mix again (chi_c = 2 / N = 0.04)
    assert "miscible" in fig.texts[-1].get_text()
    widgets["N"].set_val(20.0)  # minimum slider N = 20 must not raise IndexError
    assert "chi_c" in fig.texts[-1].get_text()
    phib, _phis, _chis = explorer_flory_huggins.phase_boundary(5.0)
    assert len(phib) == 1

    fig2, sliders, _ = explorer_maxwell.build()
    sliders["G2"].set_val(0.0)
    sliders["tau1"].set_val(-1.0)  # single Maxwell mode: G' = G'' at omega = 1/tau = 10 rad/s
    assert "10 rad/s" in fig2.texts[-1].get_text().split("at")[1]
    sliders["G2"].set_val(0.5)
    sliders["tau2"].set_val(2.0)  # a slow second mode raises the viscosity: eta_0 = 1e5 + 5e7 Pa s
    assert "5.01e+07 Pa s" in fig2.texts[-1].get_text()
