import importlib.util
from pathlib import Path
import subprocess
import sys

if importlib.util.find_spec("polyphys") is None or not hasattr(__import__("polyphys"), "plotting"):
    root_candidates = [Path.cwd(), Path.cwd().parent, Path.cwd().parent.parent]
    installed_local = False
    for candidate in root_candidates:
        if (candidate / "src" / "polyphys").is_dir():
            sys.path.insert(0, str(candidate / "src"))
            installed_local = True
            break
    if not installed_local:
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "git+https://github.com/ktwyw/polyphys.git",
            ]
        )

from IPython.display import Image, display
import matplotlib.pyplot as plt
import numpy as np
import polyphys
from polyphys.plotting import (
    COLORS,
    JOSEY_CMAP,
    LINE_CYCLE,
    figure,
    palette,
    panel_label,
    slope_triangle,
    use_style,
)

use_style()

ROOT = Path.cwd()
for _candidate in (ROOT, ROOT.parent, ROOT.parent.parent):
    if (_candidate / "pyproject.toml").is_file():
        ROOT = _candidate
        break
FIGURES = ROOT / "_build" / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)


def show_figure(fig, stem: str) -> None:
    """Save publication raster/vector figures and embed the exact 200-dpi PNG in the cell output."""
    png_path = FIGURES / f"{stem}.png"
    fig.savefig(png_path, dpi=200)
    fig.savefig(FIGURES / f"{stem}.svg")
    display(Image(filename=str(png_path)))
    plt.close(fig)


print(f"polyphys {polyphys.__version__} ready")
