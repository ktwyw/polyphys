"""Command-line interface: quick polymer-physics calculations from the terminal.

Run ``polyphys --help`` (or ``python -m polyphys --help``) for usage.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections.abc import Sequence

from . import __version__, dynamics, polymerization, rubber, solutions
from . import characterization as ch
from .molar_mass import Distribution, flory, poisson
from .polymers import MARK_HOUWINK, POLYMERS, get_polymer
from .real_chain import polymer_chain_size
from .units import available_units, convert


def _cmd_props(args: argparse.Namespace) -> None:
    if args.list:
        for p in POLYMERS.values():
            print(f"{p.abbreviation:5s} {p.name}")
        return
    p = get_polymer(args.polymer)
    print(f"{p.name} ({p.abbreviation}), repeat unit {p.repeat_unit}")
    print(f"  monomer molar mass     {p.monomer_mass:.2f} g/mol ({p.bonds_per_monomer} backbone bonds)")
    print(f"  characteristic ratio   {p.characteristic_ratio:.1f}")
    print(f"  Kuhn length            {p.kuhn_length:.2f} nm")
    print(f"  Kuhn monomer mass      {p.kuhn_mass:.0f} g/mol")
    print(f"  density                {p.density:.3f} g/cm3 at {p.density_temperature - 273.15:.0f} degC")
    print(f"  Tg                     {'-' if p.Tg is None else f'{p.Tg:.0f} K ({p.Tg - 273.15:.0f} degC)'}")
    print(f"  Tm                     {'-' if p.Tm is None else f'{p.Tm:.0f} K ({p.Tm - 273.15:.0f} degC)'}")
    print(f"  entanglement mass      {'-' if p.entanglement_mass is None else f'{p.entanglement_mass:.0f} g/mol'}")
    if p.tube_diameter:
        print(f"  tube diameter          {p.tube_diameter:.2f} nm")
    print(f"  packing length         {p.packing_length:.3f} nm")
    if p.notes:
        print(f"  notes: {p.notes}")


def _cmd_chain(args: argparse.Namespace) -> None:
    p = get_polymer(args.polymer)
    m = args.molar_mass
    n = p.kuhn_segments(m)
    print(f"{p.abbreviation} chain, M = {m:,.0f} g/mol")
    print(f"  repeat units           {p.degree_of_polymerization(m):.0f}")
    print(f"  Kuhn monomers          {n:.1f}")
    print(f"  contour length R_max   {p.contour_length(m):.1f} nm")
    print(f"  ideal R_0 = b sqrt(N)  {p.end_to_end_distance(m):.2f} nm")
    print(f"  ideal R_g              {p.radius_of_gyration(m):.2f} nm")
    if args.chi is not None:
        cs = polymer_chain_size(p, m, args.chi)
        print(f"  solvent chi = {args.chi:.3f}: {cs.regime}, R = {cs.size:.2f} nm (v = {cs.excluded_volume:.3f} nm3)")
    rg = p.radius_of_gyration(m)
    print(f"  overlap concentration  {solutions.overlap_concentration(m, rg):.2f} kg/m3 (ideal R_g)")
    if p.entanglement_segments:
        print(f"  entanglements Z        {n / p.entanglement_segments:.1f}")


def _cmd_mmd(args: argparse.Namespace) -> None:
    if args.flory is not None:
        d = flory(args.flory, args.monomer_mass)
        print(f"Flory (most probable) distribution at conversion p = {args.flory}, M_0 = {args.monomer_mass} g/mol")
    elif args.poisson is not None:
        d = poisson(args.poisson, args.monomer_mass)
        print(f"Poisson distribution with nu = {args.poisson}, M_0 = {args.monomer_mass} g/mol")
    else:
        if not args.masses or not args.weights or len(args.masses) != len(args.weights):
            raise SystemExit("mmd: give --flory P, --poisson NU, or matching --masses and --weights lists.")
        d = Distribution(args.masses, weight_fractions=args.weights)
        print("Discrete distribution from weight fractions")
    print(f"  Mn          {d.Mn:,.0f} g/mol")
    print(f"  Mw          {d.Mw:,.0f} g/mol")
    print(f"  Mz          {d.Mz:,.0f} g/mol")
    print(f"  Mv (a=0.7)  {d.Mv(0.7):,.0f} g/mol")
    print(f"  dispersity  {d.dispersity:.4f}")


def _cmd_fh(args: argparse.Namespace) -> None:
    n, chi = args.N, args.chi
    phi_c, chi_c = solutions.critical_point(n, args.NB)
    print(f"Flory-Huggins: N_A = {n:g}, N_B = {args.NB:g}, chi = {chi:g}")
    print(f"  critical point   phi_c = {phi_c:.4f}, chi_c = {chi_c:.4f}")
    if chi <= chi_c:
        print("  single phase at this chi (chi <= chi_c)")
        return
    sp = solutions.spinodal_compositions(n, chi, args.NB)
    bn = solutions.binodal(n, chi, args.NB)
    print(f"  spinodal         phi = {sp[0]:.4g} .. {sp[1]:.4g}")
    print(f"  binodal          phi = {bn[0]:.4g} .. {bn[1]:.4g}")
    if args.phi is not None:
        if bn[0] < args.phi < bn[1]:
            w_hi = (args.phi - bn[0]) / (bn[1] - bn[0])
            inside = sp[0] < args.phi < sp[1]
            print(
                f"  phi = {args.phi:g}: two phases, {1 - w_hi:.1%} dilute + {w_hi:.1%} concentrated; "
                f"{'spinodal decomposition' if inside else 'nucleation and growth'}"
            )
        else:
            print(f"  phi = {args.phi:g}: single phase")


def _cmd_visc(args: argparse.Namespace) -> None:
    p_in, s_in = args.polymer.strip().upper(), args.solvent.strip().lower()
    mh = next((v for (p, s), v in MARK_HOUWINK.items() if p.upper() == p_in and s.lower() == s_in), None)
    if mh is None:
        pairs = ", ".join(f"{p}/{s}" for p, s in MARK_HOUWINK)
        raise SystemExit(f"visc: no Mark-Houwink data for {p_in}/{args.solvent}; available: {pairs}")
    print(f"{mh.polymer} in {mh.solvent} at {mh.temperature - 273.15:.1f} degC: K = {mh.K} mL/g, a = {mh.a}")
    if args.molar_mass is not None:
        iv = mh.intrinsic_viscosity(args.molar_mass)
        print(f"  [eta] = {iv:.1f} mL/g for M = {args.molar_mass:,.0f} g/mol")
        print(f"  hydrodynamic volume {ch.hydrodynamic_volume(iv, args.molar_mass):,.0f} nm3")
    if args.intrinsic_viscosity is not None:
        print(
            f"  M_v = {mh.molar_mass(args.intrinsic_viscosity):,.0f} g/mol for [eta] = {args.intrinsic_viscosity} mL/g"
        )


def _cmd_rubber(args: argparse.Namespace) -> None:
    t = args.temperature
    if args.Mx is not None:
        g = rubber.modulus_from_mx(args.density, args.Mx, t)
        print(f"Network with M_x = {args.Mx:,.0f} g/mol, rho = {args.density} g/cm3 at {t:.0f} K")
    elif args.modulus is not None:
        g = args.modulus
        print(
            f"Network with G = {g / 1e6:.3f} MPa: M_x = {rubber.mx_from_modulus(args.density, g, t):,.0f} g/mol (affine)"
        )
    else:
        raise SystemExit("rubber: give --Mx or --modulus.")
    print(f"  affine modulus   G = {g / 1e6:.4f} MPa, E = 3G = {3 * g / 1e6:.4f} MPa")
    print(f"  phantom (f = 4)  G = {g * 0.5 / 1e6:.4f} MPa")
    print(f"  strand density   {rubber.strand_density_from_modulus(g, t):.3e} /m3")
    if args.stretch:
        for lam in args.stretch:
            print(
                f"  lambda = {lam:4.2f}: sigma_eng = {rubber.uniaxial_stress(lam, g) / 1e6:.4f} MPa, "
                f"sigma_true = {rubber.uniaxial_stress(lam, g, true_stress=True) / 1e6:.4f} MPa"
            )


def _cmd_melt(args: argparse.Namespace) -> None:
    p = get_polymer(args.polymer)
    melt = dynamics.EntangledMelt(p, args.molar_mass, args.temperature, args.zeta)
    print(melt.summary())
    print(f"  tube diameter a = {p.tube_diameter:.2f} nm, D_rep = {melt.D:.3e} m2/s")
    print(f"  viscosity scaling: eta ~ M^3 (reptation), M^3.4 (experiment); Z = {melt.Z:.1f} entanglements")


def _cmd_step(args: argparse.Namespace) -> None:
    xn = polymerization.carothers(args.conversion, args.r)
    print(f"Step growth: p = {args.conversion}, r = {args.r}")
    print(f"  X_n = {xn:.2f}")
    if args.r == 1:
        xw = math.inf if args.conversion >= 1.0 else (1.0 + args.conversion) / (1.0 - args.conversion)
        print(f"  X_w = {xw:.2f}, dispersity = 1 + p = {1 + args.conversion:.3f}")
    if args.monomer_mass:
        print(f"  M_n = {xn * args.monomer_mass:,.0f} g/mol")
    if args.f:
        print(f"  gel point for f = {args.f} branching units: p_c = {polymerization.gel_point(args.f, args.r):.4f}")


def _cmd_convert(args: argparse.Namespace) -> None:
    if args.list:
        print(" ".join(available_units()))
        return
    if args.value is None or args.from_unit is None or args.to_unit is None:
        raise SystemExit("convert: usage: polyphys convert VALUE FROM TO   (or --list)")
    print(f"{args.value:g} {args.from_unit} = {convert(args.value, args.from_unit, args.to_unit):.6g} {args.to_unit}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="polyphys", description="Elementary polymer physics calculator.")
    parser.add_argument("--version", action="version", version=f"polyphys {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("props", help="polymer database (chain statistics, Tg, Tm, Me)")
    p.add_argument("polymer", nargs="?", default="PS", help="abbreviation, e.g. PS, PE, PDMS")
    p.add_argument("--list", action="store_true", help="list the available polymers")
    p.set_defaults(func=_cmd_props)

    p = sub.add_parser("chain", help="size of a chain: Kuhn monomers, R_0, R_g, overlap concentration")
    p.add_argument("-p", "--polymer", default="PS")
    p.add_argument("-M", "--molar-mass", type=float, required=True, help="molar mass [g/mol]")
    p.add_argument("--chi", type=float, help="solvent interaction parameter (real-chain size)")
    p.set_defaults(func=_cmd_chain)

    p = sub.add_parser("mmd", help="molar-mass averages of a distribution")
    p.add_argument("--flory", type=float, help="conversion p of a most-probable distribution")
    p.add_argument("--poisson", type=float, help="mean degree of polymerisation of a Poisson distribution")
    p.add_argument("--monomer-mass", type=float, default=100.0, help="repeat-unit molar mass [g/mol]")
    p.add_argument("--masses", type=float, nargs="*", help="molar masses of a discrete distribution")
    p.add_argument("--weights", type=float, nargs="*", help="weight fractions matching --masses")
    p.set_defaults(func=_cmd_mmd)

    p = sub.add_parser("fh", help="Flory-Huggins phase behaviour")
    p.add_argument("-N", type=float, required=True, help="chain length (sites) of the polymer")
    p.add_argument("--NB", type=float, default=1.0, help="chain length of the second component (1 = solvent)")
    p.add_argument("--chi", type=float, required=True)
    p.add_argument("--phi", type=float, help="overall composition to classify")
    p.set_defaults(func=_cmd_fh)

    p = sub.add_parser("visc", help="Mark-Houwink intrinsic viscosity / viscosity-average molar mass")
    p.add_argument("-p", "--polymer", default="PS")
    p.add_argument("-s", "--solvent", default="THF")
    p.add_argument("-M", "--molar-mass", type=float)
    p.add_argument("--intrinsic-viscosity", type=float, help="[eta] in mL/g")
    p.set_defaults(func=_cmd_visc)

    p = sub.add_parser("rubber", help="network modulus and stress-strain")
    p.add_argument("--Mx", type=float, help="molar mass between crosslinks [g/mol]")
    p.add_argument("--modulus", type=float, help="shear modulus [Pa]")
    p.add_argument("--density", type=float, default=0.97, help="[g/cm3]")
    p.add_argument("-T", "--temperature", type=float, default=298.15, help="[K]")
    p.add_argument("--stretch", type=float, nargs="*", help="stretch ratios to evaluate")
    p.set_defaults(func=_cmd_rubber)

    p = sub.add_parser("melt", help="reptation estimates for an entangled melt")
    p.add_argument("-p", "--polymer", default="PS")
    p.add_argument("-M", "--molar-mass", type=float, required=True)
    p.add_argument("-T", "--temperature", type=float, default=433.15)
    p.add_argument("--zeta", type=float, default=1e-9, help="Kuhn-monomer friction coefficient [kg/s]")
    p.set_defaults(func=_cmd_melt)

    p = sub.add_parser("step", help="step-growth polymerisation (Carothers, gel point)")
    p.add_argument("-p", "--conversion", type=float, required=True)
    p.add_argument("-r", type=float, default=1.0, help="stoichiometric ratio")
    p.add_argument("--monomer-mass", type=float)
    p.add_argument("-f", type=int, help="functionality of branching units (gel point)")
    p.set_defaults(func=_cmd_step)

    p = sub.add_parser("convert", help="unit conversion")
    p.add_argument("value", type=float, nargs="?")
    p.add_argument("from_unit", nargs="?")
    p.add_argument("to_unit", nargs="?")
    p.add_argument("--list", action="store_true", help="list the known units")
    p.set_defaults(func=_cmd_convert)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, KeyError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except SystemExit as exc:  # sub-commands report bad option combinations with SystemExit("message")
        if isinstance(exc.code, str):
            print(f"error: {exc.code}", file=sys.stderr)
            return 2
        raise
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
