"""Extract rendered chapter PNG figures directly from the executed book notebooks into docs/images/.

Usage:
    python scripts/make_gallery.py
"""

from __future__ import annotations

import base64
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "docs" / "images"
IMAGES.mkdir(parents=True, exist_ok=True)

TARGETS = [
    ("notebooks/part1_chains_elasticity/00_polymer_units_and_molar_mass.ipynb", 1, "ch00_molar_mass.png"),
    ("notebooks/part1_chains_elasticity/01_polymerization_kinetics_and_gelation.ipynb", 1, "ch01_polymerization.png"),
    ("notebooks/part1_chains_elasticity/02_ideal_chains_and_architectures.ipynb", 1, "ch02_ideal_chains.png"),
    ("notebooks/part1_chains_elasticity/03_real_chains_blobs_and_saw.ipynb", 1, "ch03_real_chains_saw.png"),
    ("notebooks/part1_chains_elasticity/04_single_chain_elasticity_and_wlc.ipynb", 1, "ch04_single_chain.png"),
    ("notebooks/part2_solutions_blends/05_flory_huggins_phase_equilibria.ipynb", 1, "ch05_flory_huggins.png"),
    ("notebooks/part2_solutions_blends/06_dilute_semidilute_characterization.ipynb", 1, "ch06_zimm_semidilute.png"),
    ("notebooks/part2_solutions_blends/07_blends_interfaces_and_spinodal.ipynb", 1, "ch07_cahn_hilliard.png"),
    ("notebooks/part2_solutions_blends/08_block_copolymers_and_leibler_rpa.ipynb", 1, "ch08_leibler_rpa.png"),
    ("notebooks/part3_networks_dynamics/09_rubber_networks_and_swelling.ipynb", 1, "ch09_rubber_swelling.png"),
    ("notebooks/part3_networks_dynamics/10_rouse_zimm_and_brownian_dynamics.ipynb", 1, "ch10_rouse_zimm.png"),
    ("notebooks/part3_networks_dynamics/11_entanglements_and_tube_reptation.ipynb", 1, "ch11_tube_reptation.png"),
    ("notebooks/part3_networks_dynamics/12_linear_viscoelasticity_prony_and_tts.ipynb", 1, "ch12_prony_tts.png"),
    ("notebooks/part4_transitions_design/13_glass_transition_free_volume_and_ageing.ipynb", 1, "ch13_glass_fragility.png"),
    ("notebooks/part4_transitions_design/14_semicrystalline_polymers_and_kinetics.ipynb", 1, "ch14_crystallization.png"),
    ("notebooks/part4_transitions_design/15_polyelectrolytes_and_design_capstone.ipynb", 1, "ch15_polyelectrolytes.png"),
]


def extract_png(nb_path: Path, index_1based: int) -> bytes:
    nb = nbformat.read(nb_path, as_version=4)
    found = []
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            if "image/png" in data:
                found.append(base64.b64decode(data["image/png"]))
    if len(found) < index_1based:
        raise RuntimeError(f"{nb_path}: requested figure {index_1based}, found only {len(found)}")
    return found[index_1based - 1]


def main() -> None:
    for rel_nb, fig_idx, out_name in TARGETS:
        nb_path = ROOT / rel_nb
        png_bytes = extract_png(nb_path, fig_idx)
        out_path = IMAGES / out_name
        out_path.write_bytes(png_bytes)
        print(f"wrote docs/images/{out_name} (figure {fig_idx} of {rel_nb})")


if __name__ == "__main__":
    main()
