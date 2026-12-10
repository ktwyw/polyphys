"""Unit conversion for the quantities of polymer physics.

Examples
--------
>>> convert(1.0, "kDa", "g/mol")
1000.0
>>> round(convert(2.5, "kcal/mol", "kT"), 3)     # at 298.15 K
4.22
>>> round(convert(50.0, "mL/g", "m3/kg"), 3)
0.05
>>> convert(100, "degC", "K")
373.15
"""

from __future__ import annotations

from .constants import K_B, KELVIN_OFFSET, N_A, T_ROOM

_KT_298 = K_B * T_ROOM  # J
_CAL = 4.184

UNITS: dict[str, dict[str, float]] = {
    "length": {"m": 1.0, "cm": 1e-2, "mm": 1e-3, "um": 1e-6, "nm": 1e-9, "A": 1e-10, "pm": 1e-12},
    "molar_mass": {"g/mol": 1.0, "kg/mol": 1e3, "Da": 1.0, "kDa": 1e3, "MDa": 1e6},
    "energy": {
        "J": 1.0,
        "kJ": 1e3,
        "eV": 1.602176634e-19,
        "kT": _KT_298,
        "kcal/mol": _CAL * 1e3 / N_A,
        "kJ/mol": 1e3 / N_A,
        "J/mol": 1.0 / N_A,
        "erg": 1e-7,
    },
    "force": {"N": 1.0, "pN": 1e-12, "nN": 1e-9, "uN": 1e-6, "mN": 1e-3, "dyn": 1e-5},
    "pressure": {
        "Pa": 1.0,
        "kPa": 1e3,
        "MPa": 1e6,
        "GPa": 1e9,
        "bar": 1e5,
        "atm": 101325.0,
        "psi": 6894.757293168,
        "dyn/cm2": 0.1,
        "mmHg": 133.322387415,
        "cmH2O": 98.0665,
    },
    "viscosity": {"Pa s": 1.0, "mPa s": 1e-3, "cP": 1e-3, "P": 0.1},
    "intrinsic_viscosity": {"m3/kg": 1.0, "mL/g": 1e-3, "dL/g": 1e-1, "cm3/g": 1e-3, "L/g": 1.0},
    "concentration": {
        "kg/m3": 1.0,
        "g/L": 1.0,
        "mg/mL": 1.0,
        "g/mL": 1e3,
        "g/cm3": 1e3,
        "g/dL": 10.0,
        "mg/L": 1e-3,
        "ug/mL": 1e-3,
    },
    "density": {"kg/m3": 1.0, "g/cm3": 1e3, "g/mL": 1e3},
    "time": {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9, "ps": 1e-12, "min": 60.0, "h": 3600.0, "day": 86400.0},
    "frequency": {"rad/s": 1.0, "Hz": 6.283185307179586, "rpm": 6.283185307179586 / 60.0},
    "diffusivity": {"m2/s": 1.0, "cm2/s": 1e-4, "um2/s": 1e-12, "nm2/s": 1e-18},
    "volume": {"m3": 1.0, "L": 1e-3, "mL": 1e-6, "cm3": 1e-6, "nm3": 1e-27, "A3": 1e-30},
    "second_virial": {"mol m3/kg2": 1.0, "mol mL/g2": 1.0, "mol cm3/g2": 1.0},
    "surface_tension": {"N/m": 1.0, "mN/m": 1e-3, "dyn/cm": 1e-3, "J/m2": 1.0, "mJ/m2": 1e-3},
}
"""Conversion factors to the SI base unit of each quantity (energy also offers molar and kT units)."""

_TEMPERATURE = ("K", "degC", "degF")


def _dimension_of(unit: str) -> str:
    for dim, table in UNITS.items():
        if unit in table:
            return dim
    raise ValueError(f"Unknown unit {unit!r}. Known units: {', '.join(available_units())}")


def available_units() -> list[str]:
    units = {u for table in UNITS.values() for u in table}
    return sorted(units | set(_TEMPERATURE))


def _to_kelvin(value: float, unit: str) -> float:
    return {"K": value, "degC": value + KELVIN_OFFSET, "degF": (value - 32.0) * 5.0 / 9.0 + KELVIN_OFFSET}[unit]


def _from_kelvin(value: float, unit: str) -> float:
    return {"K": value, "degC": value - KELVIN_OFFSET, "degF": (value - KELVIN_OFFSET) * 9.0 / 5.0 + 32.0}[unit]


def convert(value: float, from_unit: str, to_unit: str) -> float:
    """Convert ``value`` between two units of the same kind (see :data:`UNITS`)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be a real number, not {type(value).__name__}.")
    val = float(value)
    if from_unit in _TEMPERATURE or to_unit in _TEMPERATURE:
        if not (from_unit in _TEMPERATURE and to_unit in _TEMPERATURE):
            raise ValueError("Cannot convert between temperature and a non-temperature unit.")
        kelvin = _to_kelvin(val, from_unit)
        if kelvin < -1e-12:
            raise ValueError(f"Temperature {value} {from_unit} lies below absolute zero (0 K).")
        if from_unit == to_unit:
            return val
        return _from_kelvin(max(0.0, kelvin), to_unit)
    dim_from = _dimension_of(from_unit)
    if to_unit not in UNITS[dim_from]:
        dim_to = _dimension_of(to_unit)
        raise ValueError(f"Cannot convert {dim_from} ({from_unit}) to {dim_to} ({to_unit}).")
    return val * UNITS[dim_from][from_unit] / UNITS[dim_from][to_unit]


def to_si(value: float, unit: str) -> float:
    """Convert ``value`` in ``unit`` to the SI base unit of that quantity (K for temperatures)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"value must be a real number, not {type(value).__name__}.")
    if unit in _TEMPERATURE:
        return convert(value, unit, "K")
    return float(value) * UNITS[_dimension_of(unit)][unit]


def kT_in(unit: str, temperature: float = T_ROOM) -> float:
    """The thermal energy k_B T at ``temperature`` expressed in ``unit`` ('kJ/mol', 'kcal/mol', 'eV', 'J').

    >>> round(kT_in("kJ/mol"), 3)
    2.479
    """
    return convert(K_B * temperature, "J", unit)
