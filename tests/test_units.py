"""Unit conversion: every unit round-trips through SI, factors match exact definitions (1 atm = 101325 Pa,
1 cP = 1 mPa s, 1 dL/g = 100 mL/g, 1 Hz = 2 pi rad/s), kT at 298.15 K is 2.479 kJ/mol = 0.593 kcal/mol =
4.12 pN nm, temperature scales are affine, and mismatched or unknown units raise ValueError."""

import math

import pytest

from polyphys import units as un
from polyphys.constants import K_B

ALL_UNITS = [(dim, u) for dim, table in un.UNITS.items() for u in table]


@pytest.mark.parametrize("dim, unit", ALL_UNITS, ids=[f"{d}:{u}" for d, u in ALL_UNITS])
def test_round_trip_through_si(dim, unit):
    base = next(u for u, f in un.UNITS[dim].items() if f == 1.0)
    x = 3.7
    assert un.convert(un.convert(x, unit, base), base, unit) == pytest.approx(x, rel=1e-12)
    assert un.to_si(x, unit) == pytest.approx(x * un.UNITS[dim][unit], rel=1e-12)


def test_units_shared_between_tables_have_equal_factors():
    seen = {}
    for dim, unit in ALL_UNITS:
        factor = un.UNITS[dim][unit]
        assert seen.setdefault(unit, factor) == factor, f"{unit} differs between tables"


def test_exact_factors():
    assert un.convert(1.0, "atm", "Pa") == pytest.approx(101325.0)
    assert un.convert(1.0, "bar", "kPa") == pytest.approx(100.0)
    assert un.convert(1.0, "cP", "mPa s") == pytest.approx(1.0)
    assert un.convert(1.0, "P", "Pa s") == pytest.approx(0.1)
    assert un.convert(1.0, "dL/g", "mL/g") == pytest.approx(100.0)
    assert un.convert(50.0, "mL/g", "m3/kg") == pytest.approx(0.05)
    assert un.convert(1.0, "Hz", "rad/s") == pytest.approx(2 * math.pi)
    assert un.convert(60.0, "rpm", "Hz") == pytest.approx(1.0)
    assert un.convert(1.0, "A", "nm") == pytest.approx(0.1)
    assert un.convert(1.0, "kDa", "g/mol") == 1000.0
    assert un.convert(1.0, "g/mL", "g/L") == pytest.approx(1000.0)
    assert un.convert(1.0, "g/dL", "mg/mL") == pytest.approx(10.0)
    assert un.convert(1.0, "dyn/cm", "mN/m") == pytest.approx(1.0)
    assert un.convert(1.0, "cm2/s", "um2/s") == pytest.approx(1e8)
    assert un.convert(1.0, "day", "h") == pytest.approx(24.0)
    assert un.convert(1.0, "nm3", "A3") == pytest.approx(1000.0)


def test_thermal_energy_units():
    assert un.kT_in("kJ/mol") == pytest.approx(2.479, abs=1e-3)
    assert un.kT_in("kcal/mol") == pytest.approx(0.5925, abs=1e-4)
    assert un.kT_in("J") == pytest.approx(K_B * 298.15)
    assert un.kT_in("eV") == pytest.approx(0.02569, abs=1e-5)
    assert un.kT_in("kT") == pytest.approx(1.0)
    assert un.kT_in("kJ/mol", 300.0) / un.kT_in("kJ/mol") == pytest.approx(300 / 298.15)
    # 4.12 pN nm at room temperature
    assert un.kT_in("J") / 1e-21 == pytest.approx(4.116, abs=1e-3)
    assert un.convert(2.5, "kcal/mol", "kT") == pytest.approx(4.22, abs=0.01)


def test_temperature_conversion():
    assert un.convert(100, "degC", "K") == pytest.approx(373.15)
    assert un.convert(0.0, "K", "degC") == pytest.approx(-273.15)
    assert un.convert(212.0, "degF", "degC") == pytest.approx(100.0)
    assert un.convert(-40.0, "degC", "degF") == pytest.approx(-40.0)
    assert un.to_si(25.0, "degC") == pytest.approx(298.15)
    for t in (-50.0, 0.0, 37.0, 500.0):
        assert un.convert(un.convert(t, "degC", "degF"), "degF", "degC") == pytest.approx(t)


def test_errors():
    with pytest.raises(ValueError, match="Unknown unit"):
        un.convert(1.0, "furlong", "m")
    with pytest.raises(ValueError, match="Cannot convert"):
        un.convert(1.0, "nm", "kDa")
    with pytest.raises(ValueError):
        un.convert(1.0, "K", "Pa")
    with pytest.raises(ValueError):
        un.convert(1.0, "Pa", "degC")
    with pytest.raises(ValueError):
        un.to_si(1.0, "parsec")


def test_available_units():
    units = un.available_units()
    assert units == sorted(units)
    for u in ("K", "degC", "degF", "nm", "kDa", "Pa s", "mL/g", "kT"):
        assert u in units
    assert len(units) == len(set(units))
