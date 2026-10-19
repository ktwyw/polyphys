"""Command-line interface: every sub-command of ``polyphys`` runs through ``main([...])`` and prints the
expected numbers (PS Kuhn data, Flory Mw/Mn = 1 + p, Flory-Huggins chi_c = 0.605 for N = 100, Mark-Houwink,
affine/phantom moduli, reptation, Carothers X_n = 1/(1-p), unit conversion); bad input returns exit code 2."""

import subprocess
import sys

import pytest

from polyphys import __version__, cli


def run(capsys, *argv):
    code = cli.main(list(argv))
    out, err = capsys.readouterr()
    return code, out, err


def test_props(capsys):
    code, out, _ = run(capsys, "props", "PS")
    assert code == 0
    assert "polystyrene (PS)" in out
    assert "Kuhn length            1.80 nm" in out
    assert "characteristic ratio   9.5" in out
    assert "373 K (100 degC)" in out
    assert "13300 g/mol" in out


def test_props_default_and_list(capsys):
    assert run(capsys, "props")[1].startswith("polystyrene")
    code, out, _ = run(capsys, "props", "--list")
    assert code == 0
    for abbr in ("PE", "PS", "PMMA", "PDMS", "PI"):
        assert abbr in out
    assert len(out.strip().splitlines()) == 9


def test_props_polymer_without_tm(capsys):
    _, out, _ = run(capsys, "props", "pmma")
    assert "Tm                     -" in out


def test_chain(capsys):
    code, out, _ = run(capsys, "chain", "-p", "PS", "-M", "1e5")
    assert code == 0
    assert "Kuhn monomers          138.9" in out
    assert "contour length R_max   250.0 nm" in out
    assert "ideal R_0 = b sqrt(N)  21.21 nm" in out
    assert "ideal R_g              8.66 nm" in out
    assert "entanglements Z        7.5" in out
    assert "solvent chi" not in out


def test_chain_with_solvent(capsys):
    _, out, _ = run(capsys, "chain", "-M", "1e5", "--chi", "0.4")
    assert "solvent chi = 0.400" in out
    assert "swollen" in out


def test_mmd_flory(capsys):
    code, out, _ = run(capsys, "mmd", "--flory", "0.99")
    assert code == 0
    assert "Mn          10,000 g/mol" in out
    assert "dispersity  1.9900" in out


def test_mmd_poisson_and_discrete(capsys):
    _, out, _ = run(capsys, "mmd", "--poisson", "100")
    assert "dispersity  1.0098" in out
    _, out, _ = run(capsys, "mmd", "--masses", "1e4", "1e5", "--weights", "0.5", "0.5")
    assert "Mw          55,000 g/mol" in out
    assert "Mn          18,182 g/mol" in out


def test_mmd_missing_input_returns_2(capsys):
    code, _, err = run(capsys, "mmd")
    assert code == 2
    assert "mmd:" in err
    code, _, _ = run(capsys, "mmd", "--masses", "1e4", "1e5", "--weights", "1")
    assert code == 2


def test_fh_two_phase(capsys):
    code, out, _ = run(capsys, "fh", "-N", "100", "--chi", "0.7", "--phi", "0.1")
    assert code == 0
    assert "phi_c = 0.0909, chi_c = 0.6050" in out
    assert "spinodal         phi = 0.02685 .. 0.266" in out
    assert "binodal" in out
    assert "spinodal decomposition" in out


def test_fh_single_phase_and_blend(capsys):
    _, out, _ = run(capsys, "fh", "-N", "100", "--chi", "0.5")
    assert "single phase" in out
    _, out, _ = run(capsys, "fh", "-N", "100", "--NB", "100", "--chi", "0.03", "--phi", "0.9999")
    assert "chi_c = 0.0200" in out
    assert "single phase" in out.splitlines()[-1]


def test_visc(capsys):
    code, out, _ = run(capsys, "visc", "-p", "PS", "-s", "THF", "-M", "1e5")
    assert code == 0
    assert "[eta] = 44.6 mL/g" in out
    _, out, _ = run(capsys, "visc", "--intrinsic-viscosity", "50")
    assert "M_v = 117,780 g/mol" in out


def test_visc_unknown_pair_returns_2(capsys):
    code, _, err = run(capsys, "visc", "-p", "PS", "-s", "water")
    assert code == 2
    assert "no Mark-Houwink data" in err


def test_rubber(capsys):
    code, out, _ = run(capsys, "rubber", "--Mx", "5000", "--stretch", "1", "2")
    assert code == 0
    assert "G = 0.4809 MPa, E = 3G = 1.4428 MPa" in out
    assert "phantom (f = 4)  G = 0.2405 MPa" in out
    assert "lambda = 2.00: sigma_eng = 0.8416 MPa, sigma_true = 1.6832 MPa" in out
    _, out, _ = run(capsys, "rubber", "--modulus", "1e6")
    assert "M_x = 2,405 g/mol" in out


def test_rubber_missing_input_returns_2(capsys):
    code, _, err = run(capsys, "rubber")
    assert code == 2
    assert "give --Mx or --modulus" in err


def test_melt(capsys):
    code, out, _ = run(capsys, "melt", "-p", "PS", "-M", "2e5")
    assert code == 0
    assert "Z = 15.0" in out
    assert "G_N = 0.210 MPa" in out  # (4/5) rho R T / M_e
    assert "tube diameter a = 7.74 nm" in out


def test_step(capsys):
    code, out, _ = run(capsys, "step", "-p", "0.99", "--monomer-mass", "113", "-f", "3")
    assert code == 0
    assert "X_n = 100.00" in out
    assert "dispersity = 1 + p = 1.990" in out
    assert "M_n = 11,300 g/mol" in out
    assert "p_c = 0.7071" in out
    _, out, _ = run(capsys, "step", "-p", "0.99", "-r", "0.98")
    assert "dispersity" not in out


def test_convert(capsys):
    code, out, _ = run(capsys, "convert", "1", "kDa", "g/mol")
    assert code == 0
    assert out.strip() == "1 kDa = 1000 g/mol"
    _, out, _ = run(capsys, "convert", "100", "degC", "K")
    assert "373.15 K" in out
    _, out, _ = run(capsys, "convert", "--list")
    assert "kDa" in out and "Pa s" in out


@pytest.mark.parametrize(
    "argv",
    [
        ["props", "unobtainium"],
        ["convert", "1", "nm", "kDa"],
        ["convert", "1", "furlong", "m"],
        ["convert", "1", "nm"],
        ["chain", "-p", "XYZ", "-M", "1e5"],
    ],
)
def test_bad_input_returns_2(capsys, argv):
    code, out, err = run(capsys, *argv)
    assert code == 2
    assert err.strip()


def test_argparse_errors_exit_2(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["chain"])  # --molar-mass is required
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        cli.main(["nonsense"])
    assert exc.value.code == 2
    with pytest.raises(SystemExit) as exc:
        cli.main([])
    assert exc.value.code == 2


def test_version_and_help(capsys):
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert __version__ in capsys.readouterr().out
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    for sub in ("props", "chain", "mmd", "fh", "visc", "rubber", "melt", "step", "convert"):
        assert sub in out


def test_python_dash_m_entry_point():
    result = subprocess.run(
        [sys.executable, "-m", "polyphys", "convert", "1", "kDa", "g/mol"], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0
    assert "1000 g/mol" in result.stdout
