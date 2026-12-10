"""polyphys: a dependency-free toolkit for elementary polymer physics.

Units: lengths in nm, molar masses in g/mol, temperatures in K, energies in J, moduli and
pressures in Pa, concentrations in kg/m^3 (= g/L) unless a docstring says otherwise. Dilute-
solution viscometry follows the lab convention ([eta] in mL/g, c in g/mL). See
:mod:`polyphys.units` for conversions.

Modules
-------
polymers          database of common polymers (Kuhn length, C_inf, Tg, Tm, M_e, Mark-Houwink, chi)
molar_mass        Mn, Mw, Mz, dispersity; Flory, Poisson, Schulz-Zimm and log-normal distributions
polymerization    Carothers equation, gel point, radical kinetics, Mayo-Lewis copolymerisation
ideal_chain       freely jointed, freely rotating, Kuhn and worm-like chains; Gaussian statistics
real_chain        excluded volume, solvent quality, Flory theory, thermal and tension blobs
single_chain      force-extension: Gaussian, Langevin (FJC) and Marko-Siggia (WLC)
solutions         Flory-Huggins, osmotic pressure, virial coefficients, overlap and semidilute scaling
characterization  viscometry, light scattering (Zimm), osmometry, SEC calibration
rubber            affine and phantom networks, Mooney-Rivlin, finite extensibility, Flory-Rehner swelling
dynamics          Rouse, Zimm and reptation models; plateau modulus; viscosity-M scaling
viscoelasticity   Maxwell, Kelvin-Voigt, Zener and Prony series; G', G''; Boltzmann superposition; shift factors
glass_transition  WLF, VFT, free volume, fragility; Fox, Gordon-Taylor and Flory-Fox equations
crystallization   crystallinity, Avrami kinetics, Gibbs-Thomson, Lauritzen-Hoffman, melting-point depression
blends            blend miscibility and phase diagrams, interfaces, block-copolymer RPA and morphologies
scattering        form factors (Debye, sphere, rod), Guinier, Kratky, Ornstein-Zernike, RPA
polyelectrolytes  Bjerrum and Debye lengths, Manning condensation, OSF persistence length, Donnan
plotting          (optional, matplotlib) boxed four-spine Josey (2024) publication style for book notebooks
simulation        (optional, numpy) random walks, self-avoiding walks, worm-like chains, Rouse dynamics
viz               (optional, matplotlib) publication-quality figures
units             unit conversion
solvers           root finding, linear systems, curve fitting
"""

import importlib

__version__ = "1.0.0"

from . import (  # noqa: E402
    blends,
    characterization,
    crystallization,
    dynamics,
    glass_transition,
    ideal_chain,
    molar_mass,
    polyelectrolytes,
    polymerization,
    polymers,
    real_chain,
    rubber,
    scattering,
    single_chain,
    solutions,
    solvers,
    units,
    viscoelasticity,
)
from .constants import K_B, N_A, R_GAS  # noqa: E402
from .ideal_chain import IdealChain  # noqa: E402
from .molar_mass import Distribution  # noqa: E402
from .polymers import POLYMERS, Polymer, get_polymer  # noqa: E402
from .solutions import FloryHuggins  # noqa: E402
from .viscoelasticity import GeneralizedMaxwell, Maxwell  # noqa: E402

__all__ = [
    "K_B",
    "N_A",
    "R_GAS",
    "POLYMERS",
    "Distribution",
    "FloryHuggins",
    "GeneralizedMaxwell",
    "IdealChain",
    "Maxwell",
    "Polymer",
    "get_polymer",
    "blends",
    "characterization",
    "crystallization",
    "dynamics",
    "glass_transition",
    "ideal_chain",
    "molar_mass",
    "plotting",
    "polyelectrolytes",
    "polymerization",
    "polymers",
    "real_chain",
    "rubber",
    "scattering",
    "simulation",
    "single_chain",
    "solutions",
    "solvers",
    "units",
    "viscoelasticity",
    "viz",
    "__version__",
]


def __getattr__(name: str):
    if name in ("plotting", "simulation", "viz"):
        return importlib.import_module(f"polyphys.{name}")
    raise AttributeError(f"module 'polyphys' has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(__all__)
