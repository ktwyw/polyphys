"""A small database of common polymers: chain statistics, thermal and rheological data.

Chain-statistics data (characteristic ratio, Kuhn length, Kuhn monomer mass, density) follow
Table 2.1 of Rubinstein & Colby, *Polymer Physics* (2003). Glass-transition, melting and
entanglement data are representative literature values (Fetters et al., *Macromolecules* 27,
4639 (1994); Brandrup, Immergut & Grulke, *Polymer Handbook*, 4th ed.). They are adequate for
teaching and estimates; consult the original sources for design work.

Units: lengths in nm, molar masses in g/mol, temperatures in K, densities in g/cm3.

Examples
--------
>>> ps = POLYMERS["PS"]
>>> ps.kuhn_length, ps.characteristic_ratio
(1.8, 9.5)
>>> round(ps.kuhn_segments(1.0e5), 1)   # Kuhn monomers in a 100 kg/mol chain
138.9
>>> round(ps.monomer_volume, 4)         # nm^3 per chemical repeat unit
0.1785
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .constants import C_C_BOND, N_A, TETRAHEDRAL_ANGLE_DEG


@dataclass(frozen=True)
class Polymer:
    """Properties of a flexible polymer.

    Attributes
    ----------
    name, abbreviation : str
    repeat_unit : str
        Chemical formula of the repeat unit.
    monomer_mass : float
        Molar mass of the chemical repeat unit [g/mol].
    bonds_per_monomer : int
        Backbone bonds per repeat unit.
    bond_length : float
        Mean backbone bond length [nm].
    characteristic_ratio : float
        Flory's C_inf = <R^2> / (n l^2).
    kuhn_length : float
        Kuhn length b [nm].
    kuhn_mass : float
        Molar mass of a Kuhn monomer M_K [g/mol]; the number of Kuhn monomers is M / M_K.
    density : float
        Density [g/cm3] at ``density_temperature`` [K] (melt or amorphous state).
    Tg, Tm : float or None
        Glass-transition and equilibrium melting temperatures [K] (None if not applicable).
    entanglement_mass : float or None
        Entanglement molar mass M_e [g/mol] in the melt (Fetters convention G_N^0 = (4/5) rho R T / M_e).
    """

    name: str
    abbreviation: str
    repeat_unit: str
    monomer_mass: float
    bonds_per_monomer: int
    bond_length: float
    characteristic_ratio: float
    kuhn_length: float
    kuhn_mass: float
    density: float
    density_temperature: float
    Tg: float | None = None
    Tm: float | None = None
    entanglement_mass: float | None = None
    notes: str = ""

    # ----------------------------------------------------------------- derived quantities
    def degree_of_polymerization(self, molar_mass: float) -> float:
        """Number of chemical repeat units N = M / M_mon."""
        return molar_mass / self.monomer_mass

    def backbone_bonds(self, molar_mass: float) -> float:
        """Number of backbone bonds n."""
        return self.degree_of_polymerization(molar_mass) * self.bonds_per_monomer

    def kuhn_segments(self, molar_mass: float) -> float:
        """Number of Kuhn monomers N_K = M / M_K."""
        return molar_mass / self.kuhn_mass

    def contour_length(self, molar_mass: float) -> float:
        """Maximum end-to-end distance R_max = N_K b [nm] (all-trans backbone)."""
        return self.kuhn_segments(molar_mass) * self.kuhn_length

    def mean_square_end_to_end(self, molar_mass: float) -> float:
        """Ideal-chain <R^2> = C_inf n l^2 = N_K b^2 [nm^2]."""
        return self.kuhn_segments(molar_mass) * self.kuhn_length**2

    def end_to_end_distance(self, molar_mass: float) -> float:
        """Ideal-chain root-mean-square end-to-end distance R_0 [nm]."""
        return math.sqrt(self.mean_square_end_to_end(molar_mass))

    def radius_of_gyration(self, molar_mass: float) -> float:
        """Ideal-chain radius of gyration R_g = R_0 / sqrt(6) [nm]."""
        return self.end_to_end_distance(molar_mass) / math.sqrt(6.0)

    @property
    def monomer_volume(self) -> float:
        """Volume of one chemical repeat unit v_mon = M_mon / (rho N_A) [nm^3]."""
        return self.monomer_mass / (self.density * N_A) * 1e21  # cm3 -> nm3

    @property
    def kuhn_volume(self) -> float:
        """Volume of one Kuhn monomer v_K = M_K / (rho N_A) [nm^3]."""
        return self.kuhn_mass / (self.density * N_A) * 1e21

    @property
    def entanglement_segments(self) -> float | None:
        """Kuhn monomers per entanglement strand N_e = M_e / M_K."""
        return None if self.entanglement_mass is None else self.entanglement_mass / self.kuhn_mass

    @property
    def tube_diameter(self) -> float | None:
        """Tube diameter a = b sqrt(N_e) [nm] (ideal entanglement strand)."""
        n_e = self.entanglement_segments
        return None if n_e is None else self.kuhn_length * math.sqrt(n_e)

    @property
    def packing_length(self) -> float:
        """Packing length p = v_K / b^2 [nm] (Fetters et al. 1994)."""
        return self.kuhn_volume / self.kuhn_length**2


def kuhn_mass_from_characteristic_ratio(
    monomer_mass: float,
    bonds_per_monomer: int,
    characteristic_ratio: float,
    kuhn_length: float,
    bond_length: float = C_C_BOND,
) -> float:
    """Kuhn monomer mass M_K = M_mon b^2 / (n_b C_inf l^2), from <R^2> = C_inf n l^2 = N_K b^2.

    >>> round(kuhn_mass_from_characteristic_ratio(104.15, 2, 9.5, 1.8), 0)
    749.0
    """
    return monomer_mass / bonds_per_monomer * kuhn_length**2 / (characteristic_ratio * bond_length**2)


def kuhn_length_from_characteristic_ratio(
    characteristic_ratio: float, bond_length: float = C_C_BOND, bond_angle_deg: float = TETRAHEDRAL_ANGLE_DEG
) -> float:
    """Kuhn length b = C_inf l / cos(theta/2) for an all-carbon backbone [nm].

    >>> round(kuhn_length_from_characteristic_ratio(9.5), 2)
    1.76
    """
    return characteristic_ratio * bond_length / math.cos(math.radians(bond_angle_deg) / 2.0)


def _p(
    name,
    abbr,
    unit,
    m_mon,
    n_b,
    c_inf,
    b,
    m_k,
    rho,
    t_rho,
    tg=None,
    tm=None,
    me=None,
    notes="",
    bond_length=C_C_BOND,
):
    return Polymer(name, abbr, unit, m_mon, n_b, bond_length, c_inf, b, m_k, rho, t_rho, tg, tm, me, notes)


POLYMERS: dict[str, Polymer] = {
    "PE": _p(
        "polyethylene",
        "PE",
        "-(CH2-CH2)-",
        28.05,
        2,
        7.4,
        1.4,
        150.0,
        0.784,
        413.15,
        150.0,
        408.0,
        828.0,
        "linear (HDPE); Tg is debated (-120 degC commonly quoted); Tm of HDPE",
    ),
    "PP": _p(
        "polypropylene",
        "PP",
        "-(CH2-CH(CH3))-",
        42.08,
        2,
        5.9,
        1.1,
        180.0,
        0.791,
        413.15,
        263.0,
        438.0,
        6900.0,
        "atactic chain statistics; Tm refers to the isotactic polymer",
    ),
    "PIB": _p(
        "polyisobutylene",
        "PIB",
        "-(CH2-C(CH3)2)-",
        56.11,
        2,
        6.6,
        1.24,
        274.0,
        0.849,
        413.15,
        200.0,
        None,
        6700.0,
        "b and M_K computed from C_inf (Flory 1969)",
    ),
    "PS": _p(
        "polystyrene",
        "PS",
        "-(CH2-CH(C6H5))-",
        104.15,
        2,
        9.5,
        1.8,
        720.0,
        0.969,
        413.15,
        373.0,
        None,
        13300.0,
        "atactic; M_e from Fetters et al. (1994)",
    ),
    "PMMA": _p(
        "poly(methyl methacrylate)",
        "PMMA",
        "-(CH2-C(CH3)(COOCH3))-",
        100.12,
        2,
        9.0,
        1.7,
        655.0,
        1.13,
        413.15,
        378.0,
        None,
        13600.0,
        "atactic",
    ),
    "PDMS": _p(
        "poly(dimethylsiloxane)",
        "PDMS",
        "-(Si(CH3)2-O)-",
        74.15,
        2,
        6.3,
        1.3,
        381.0,
        0.895,
        413.15,
        148.0,
        233.0,
        12000.0,
        "Si-O bond length 0.164 nm; C_inf = 6.3 per bond (Fetters et al. 1994)",
        bond_length=0.164,
    ),
    "PEO": _p(
        "poly(ethylene oxide)",
        "PEO",
        "-(CH2-CH2-O)-",
        44.05,
        3,
        5.6,
        1.1,
        137.0,
        1.064,
        413.15,
        213.0,
        339.0,
        2000.0,
        "also called PEG at low molar mass; mean backbone bond length 0.147 nm (1 C-C + 2 C-O)",
        bond_length=0.147,
    ),
    "PI": _p(
        "1,4-polyisoprene",
        "PI",
        "-(CH2-C(CH3)=CH-CH2)-",
        68.12,
        4,
        4.6,
        0.82,
        113.0,
        0.830,
        413.15,
        200.0,
        301.0,
        6400.0,
        "cis-1,4 (natural rubber); mean backbone bond length 0.147 nm; Tm of strain-free crystals is low",
        bond_length=0.147,
    ),
    "PB": _p(
        "1,4-polybutadiene",
        "PB",
        "-(CH2-CH=CH-CH2)-",
        54.09,
        4,
        5.3,
        0.96,
        105.0,
        0.826,
        413.15,
        178.0,
        None,
        1900.0,
        "mixed cis/trans 1,4; mean backbone bond length 0.147 nm; high-cis grades crystallise near 0 degC",
        bond_length=0.147,
    ),
}
"""Database keyed by abbreviation. ``POLYMERS["PS"]`` is atactic polystyrene."""


@dataclass(frozen=True)
class MarkHouwink:
    """Mark-Houwink-Sakurada parameters [eta] = K M^a with [eta] in mL/g and M in g/mol."""

    polymer: str
    solvent: str
    temperature: float
    K: float
    a: float

    def intrinsic_viscosity(self, molar_mass: float) -> float:
        """[eta] = K M^a [mL/g]."""
        return self.K * molar_mass**self.a

    def molar_mass(self, intrinsic_viscosity: float) -> float:
        """Viscosity-average molar mass from [eta] [mL/g]."""
        return (intrinsic_viscosity / self.K) ** (1.0 / self.a)


MARK_HOUWINK: dict[tuple[str, str], MarkHouwink] = {
    ("PS", "toluene"): MarkHouwink("PS", "toluene", 298.15, 0.011, 0.725),
    ("PS", "THF"): MarkHouwink("PS", "THF", 298.15, 0.0141, 0.70),
    ("PS", "cyclohexane"): MarkHouwink("PS", "cyclohexane", 307.65, 0.082, 0.50),
    ("PMMA", "THF"): MarkHouwink("PMMA", "THF", 298.15, 0.0128, 0.69),
    ("PMMA", "acetone"): MarkHouwink("PMMA", "acetone", 298.15, 0.0075, 0.70),
    ("PE", "decalin"): MarkHouwink("PE", "decalin", 408.15, 0.062, 0.70),
    ("PIB", "cyclohexane"): MarkHouwink("PIB", "cyclohexane", 303.15, 0.026, 0.70),
    ("PEO", "water"): MarkHouwink("PEO", "water", 298.15, 0.0125, 0.78),
    ("PDMS", "toluene"): MarkHouwink("PDMS", "toluene", 298.15, 0.0215, 0.65),
}
"""Representative Mark-Houwink parameters (Polymer Handbook). PS/cyclohexane at 34.5 degC is a theta system."""


@dataclass(frozen=True)
class ChiModel:
    """Temperature dependence of the Flory interaction parameter, chi = A + B / T."""

    pair: tuple[str, str]
    A: float
    B: float
    notes: str = ""

    def chi(self, temperature: float) -> float:
        """chi at ``temperature`` [K]."""
        return self.A + self.B / temperature

    @property
    def theta_temperature(self) -> float | None:
        """Temperature at which chi = 1/2 (theta temperature for a dilute solution) [K]."""
        if self.B == 0.0:
            return None
        t = self.B / (0.5 - self.A)
        return t if t > 0 else None


CHI_PARAMETERS: dict[tuple[str, str], ChiModel] = {
    ("PS", "cyclohexane"): ChiModel(("PS", "cyclohexane"), 0.2035, 91.2, "theta temperature 34.5 degC (UCST)"),
    ("PS", "toluene"): ChiModel(("PS", "toluene"), 0.44, 0.0, "good solvent, roughly athermal"),
    ("PEO", "water"): ChiModel(("PEO", "water"), 0.45, 0.0, "good solvent at room temperature (LCST near 100 degC)"),
    ("PS", "PMMA"): ChiModel(("PS", "PMMA"), 0.028, 3.9, "Russell et al. (1990), per monomer, UCST-type"),
    ("PS", "PVME"): ChiModel(("PS", "PVME"), 0.103, -43.0, "approximate; LCST blend, miscible at room temperature"),
    ("PI", "PS"): ChiModel(("PI", "PS"), -0.0857, 71.4, "Khandpur et al. (1995), per segment, diblock copolymers"),
}
"""Flory-Huggins interaction parameters chi(T) = A + B/T for a few polymer-solvent and polymer-polymer pairs."""


def get_polymer(name: str) -> Polymer:
    """Look up a polymer by abbreviation (case-insensitive) or full name.

    >>> get_polymer("pdms").name
    'poly(dimethylsiloxane)'
    """
    key = name.strip()
    if key.upper() in POLYMERS:
        return POLYMERS[key.upper()]
    for p in POLYMERS.values():
        if p.name.lower() == key.lower():
            return p
    raise KeyError(f"Unknown polymer {name!r}; choose from {', '.join(POLYMERS)}")
