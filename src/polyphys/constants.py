"""Physical constants used throughout the package (SI units)."""

K_B = 1.380649e-23
"""Boltzmann constant [J/K]."""

N_A = 6.02214076e23
"""Avogadro constant [1/mol]."""

R_GAS = 8.314462618
"""Molar gas constant R = N_A k_B [J/(mol K)]."""

E_CHARGE = 1.602176634e-19
"""Elementary charge [C]."""

EPS_0 = 8.8541878128e-12
"""Vacuum permittivity [F/m]."""

KELVIN_OFFSET = 273.15
"""Offset between Celsius and Kelvin temperature scales [K]."""

T_ROOM = 298.15
"""Reference 'room temperature' 25 degC [K]."""

C_C_BOND = 0.154
"""Carbon-carbon single-bond length [nm]."""

TETRAHEDRAL_ANGLE_DEG = 68.0
"""Supplement of the tetrahedral bond angle, theta = 180 - 109.5 ~ 68 degrees (used in the freely rotating chain)."""

FLORY_EXPONENT_GOOD = 0.588
"""Flory exponent nu for a self-avoiding walk in three dimensions (renormalisation-group value)."""

FLORY_EXPONENT_THETA = 0.5
"""Flory exponent for an ideal (theta-solvent or melt) chain."""

FLORY_EXPONENT_POOR = 1.0 / 3.0
"""Flory exponent of a collapsed globule."""


def _real(x: float, name: str = "value") -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise TypeError(f"{name} must be a real number, not {type(x).__name__}.")
    return float(x)


def kT(temperature: float) -> float:
    """Thermal energy k_B T [J] at ``temperature`` [K].

    >>> round(kT(300.0) * 1e21, 3)
    4.142
    """
    t = _real(temperature, "temperature")
    if t <= 0:
        raise ValueError("temperature must be positive (kelvin).")
    return K_B * t


def celsius(temperature_c: float) -> float:
    """Convert degrees Celsius to kelvin.

    >>> celsius(25.0)
    298.15
    """
    tc = _real(temperature_c, "temperature_c")
    return tc + KELVIN_OFFSET
