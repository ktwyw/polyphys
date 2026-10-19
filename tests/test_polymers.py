"""Polymer database integrity: every entry is positive and physically ordered, the Kuhn description
reproduces C_inf n l^2 = N_K b^2 (M_K from C_inf within 10 %) and R_max = n l cos(theta/2) = N_K b, the
derived quantities (R_0, R_g = R_0/sqrt 6, monomer and Kuhn volumes, N_e, tube diameter, packing length)
are mutually consistent, and R&C Table 2.1 values are reproduced (PS b = 1.8 nm, C_inf = 9.5; PE b = 1.4 nm)."""

import math

import pytest

from polyphys import polymers as pm
from polyphys.constants import C_C_BOND, N_A

ENTRIES = list(pm.POLYMERS.values())
IDS = [p.abbreviation for p in ENTRIES]


@pytest.mark.parametrize("p", ENTRIES, ids=IDS)
def test_entries_are_positive_and_ordered(p):
    for value in (p.monomer_mass, p.bond_length, p.characteristic_ratio, p.kuhn_length, p.kuhn_mass, p.density):
        assert value > 0
    assert p.bonds_per_monomer >= 2
    assert 0.6 < p.density < 1.5
    assert 3.0 < p.characteristic_ratio < 12.0  # flexible chains
    assert p.kuhn_mass > p.monomer_mass  # a Kuhn monomer holds several repeat units
    assert p.kuhn_length > p.bond_length
    assert p.density_temperature > 250.0
    if p.Tg is not None and p.Tm is not None:
        assert p.Tg < p.Tm
    if p.entanglement_mass is not None:
        assert p.entanglement_mass > p.kuhn_mass
    assert p.name and p.repeat_unit.startswith("-(")


@pytest.mark.parametrize("p", ENTRIES, ids=IDS)
def test_kuhn_mass_consistent_with_characteristic_ratio(p):
    m_k = pm.kuhn_mass_from_characteristic_ratio(
        p.monomer_mass, p.bonds_per_monomer, p.characteristic_ratio, p.kuhn_length, p.bond_length
    )
    assert p.kuhn_mass == pytest.approx(m_k, rel=0.10)


@pytest.mark.parametrize("p", ENTRIES, ids=IDS)
def test_contour_length_consistent_with_backbone(p):
    # R_max = n l cos(theta/2) with the all-trans zig-zag projection (cos 34 deg)
    m = 1e5
    r_max_backbone = p.backbone_bonds(m) * p.bond_length * math.cos(math.radians(34.0))
    assert p.contour_length(m) == pytest.approx(r_max_backbone, rel=0.10)


@pytest.mark.parametrize("p", ENTRIES, ids=IDS)
def test_derived_quantities(p):
    m = 2e5
    assert p.degree_of_polymerization(m) == pytest.approx(m / p.monomer_mass)
    assert p.backbone_bonds(m) == pytest.approx(p.bonds_per_monomer * m / p.monomer_mass)
    assert p.kuhn_segments(m) == pytest.approx(m / p.kuhn_mass)
    assert p.mean_square_end_to_end(m) == pytest.approx(p.kuhn_segments(m) * p.kuhn_length**2)
    assert p.end_to_end_distance(m) ** 2 == pytest.approx(p.mean_square_end_to_end(m))
    assert p.radius_of_gyration(m) == pytest.approx(p.end_to_end_distance(m) / math.sqrt(6))
    assert p.contour_length(m) > p.end_to_end_distance(m)
    assert p.monomer_volume == pytest.approx(p.monomer_mass / (p.density * N_A) * 1e21)
    assert p.kuhn_volume / p.monomer_volume == pytest.approx(p.kuhn_mass / p.monomer_mass)
    assert p.packing_length == pytest.approx(p.kuhn_volume / p.kuhn_length**2)
    assert 0.1 < p.packing_length < 0.6  # Fetters et al. (1994): 0.15 - 0.5 nm for common polymers


@pytest.mark.parametrize("p", [q for q in ENTRIES if q.entanglement_mass], ids=lambda q: q.abbreviation)
def test_entanglement_quantities(p):
    assert p.entanglement_segments == pytest.approx(p.entanglement_mass / p.kuhn_mass)
    assert p.tube_diameter == pytest.approx(p.kuhn_length * math.sqrt(p.entanglement_segments))
    assert 2.0 < p.tube_diameter < 12.0  # 3 - 9 nm for common melts


def test_textbook_values():
    ps, pe = pm.POLYMERS["PS"], pm.POLYMERS["PE"]
    assert (ps.kuhn_length, ps.characteristic_ratio, ps.kuhn_mass) == (1.8, 9.5, 720.0)
    assert ps.Tg == pytest.approx(373.0)
    assert pe.kuhn_length == 1.4
    assert pe.characteristic_ratio == 7.4
    assert ps.kuhn_segments(1e5) == pytest.approx(138.9, abs=0.1)
    assert ps.monomer_volume == pytest.approx(0.1785, abs=1e-4)
    assert ps.tube_diameter == pytest.approx(7.7, abs=0.1)
    assert pm.POLYMERS["PIB"].Tm is None


def test_helper_functions():
    assert pm.kuhn_mass_from_characteristic_ratio(104.15, 2, 9.5, 1.8) == pytest.approx(749.0, abs=0.5)
    assert pm.kuhn_length_from_characteristic_ratio(9.5) == pytest.approx(9.5 * C_C_BOND / math.cos(math.radians(34)))
    assert pm.kuhn_length_from_characteristic_ratio(9.5) == pytest.approx(1.76, abs=0.01)


@pytest.mark.parametrize("name", ["PS", "ps", " Ps ", "polystyrene", "POLYSTYRENE"])
def test_get_polymer_aliases(name):
    assert pm.get_polymer(name) is pm.POLYMERS["PS"]


def test_get_polymer_by_name_and_unknown():
    assert pm.get_polymer("pdms").name == "poly(dimethylsiloxane)"
    assert pm.get_polymer("poly(methyl methacrylate)").abbreviation == "PMMA"
    for p in ENTRIES:
        assert pm.get_polymer(p.name) is p
        assert pm.get_polymer(p.abbreviation.lower()) is p
    with pytest.raises(KeyError, match="Unknown polymer"):
        pm.get_polymer("unobtainium")


def test_keys_match_abbreviations():
    for key, p in pm.POLYMERS.items():
        assert key == p.abbreviation


def test_mark_houwink_table():
    for (poly, solvent), mh in pm.MARK_HOUWINK.items():
        assert (mh.polymer, mh.solvent) == (poly, solvent)
        assert poly in pm.POLYMERS
        assert mh.K > 0
        assert 0.5 <= mh.a <= 0.8  # flexible coils: theta 0.5 to good solvent ~0.8
        assert mh.molar_mass(mh.intrinsic_viscosity(1.234e5)) == pytest.approx(1.234e5)
    theta = pm.MARK_HOUWINK[("PS", "cyclohexane")]
    assert theta.a == 0.5
    assert theta.temperature == pytest.approx(307.65)
    assert pm.MARK_HOUWINK[("PS", "toluene")].intrinsic_viscosity(1e5) == pytest.approx(0.011 * 1e5**0.725)


def test_chi_parameters():
    ps_chx = pm.CHI_PARAMETERS[("PS", "cyclohexane")]
    assert ps_chx.chi(ps_chx.theta_temperature) == pytest.approx(0.5)
    assert ps_chx.theta_temperature == pytest.approx(307.65, abs=1.0)  # 34.5 degC
    assert pm.CHI_PARAMETERS[("PS", "toluene")].theta_temperature is None
    assert pm.CHI_PARAMETERS[("PS", "PMMA")].chi(450.0) == pytest.approx(0.028 + 3.9 / 450)
    # LCST blend: chi increases on heating
    ps_pvme = pm.CHI_PARAMETERS[("PS", "PVME")]
    assert ps_pvme.chi(450.0) > ps_pvme.chi(300.0)
    for pair, model in pm.CHI_PARAMETERS.items():
        assert model.pair == pair


def test_polymer_is_frozen():
    with pytest.raises(AttributeError):
        pm.POLYMERS["PS"].kuhn_length = 2.0
