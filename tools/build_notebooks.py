"""Build all 32 lesson and worked-solution notebooks deterministically from percent-format sources.

Usage:
    python tools/build_notebooks.py [--check]

Sources:
    lessons/00_*.py .. lessons/15_*.py                   -> notebooks/part*/00_*.ipynb .. 15_*.ipynb
    solution_lessons/00_*.py .. solution_lessons/15_*.py -> solutions/part*/00_*_solutions.ipynb ..
"""

from __future__ import annotations

import argparse
import ast
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]

PART_MAP = {
    0: "part1_chains_elasticity",
    1: "part1_chains_elasticity",
    2: "part1_chains_elasticity",
    3: "part1_chains_elasticity",
    4: "part1_chains_elasticity",
    5: "part2_solutions_blends",
    6: "part2_solutions_blends",
    7: "part2_solutions_blends",
    8: "part2_solutions_blends",
    9: "part3_networks_dynamics",
    10: "part3_networks_dynamics",
    11: "part3_networks_dynamics",
    12: "part3_networks_dynamics",
    13: "part4_transitions_design",
    14: "part4_transitions_design",
    15: "part4_transitions_design",
}


def part_for_stem(stem: str) -> str:
    return PART_MAP[int(stem[:2])]


def parse_source(path: Path) -> list:
    cells = []
    kind, lines = None, []

    def flush():
        if kind is None:
            return
        source = "\n".join(lines).strip()
        if not source:
            return
        if kind == "markdown":
            cells.append(nbformat.v4.new_markdown_cell(source))
        else:
            ast.parse(source, filename=str(path))
            cells.append(nbformat.v4.new_code_cell(source))

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            flush()
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        elif kind == "markdown":
            if line.startswith("# "):
                lines.append(line[2:])
            elif line == "#":
                lines.append("")
            elif not line.strip():
                lines.append("")
            else:
                raise ValueError(f"Uncommented Markdown in {path}: {line}")
        elif kind == "code":
            lines.append(line)
        elif line.strip():
            raise ValueError(f"Source must begin with a cell marker: {path}")
    flush()
    return cells


def expected_notebook(path: Path, rel_source: str):
    cells = parse_source(path)
    preamble = (ROOT / "lessons" / "_preamble.py").read_text(encoding="utf-8").strip()
    first_code = next((i for i, c in enumerate(cells) if c.cell_type == "code"), min(1, len(cells)))
    cells.insert(first_code, nbformat.v4.new_code_cell(preamble))
    for index, cell in enumerate(cells):
        cell.id = f"{path.stem[:40]}-{index:02d}"
    return nbformat.v4.new_notebook(
        cells=cells,
        metadata={
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
            "polyphys": {
                "source": rel_source,
                "version": "1.0.0",
                "data_status": "synthetic teaching examples, exact analytical benchmarks, and cited literature tables",
            },
        },
    )


def sync_pair(source: Path, target: Path, rel_source: str, check_only: bool) -> None:
    expected = expected_notebook(source, rel_source)
    if check_only:
        if not target.is_file():
            raise SystemExit(f"Missing target notebook: {target.relative_to(ROOT)}")
        actual = nbformat.read(target, as_version=4)
        for notebook in (expected, actual):
            nbformat.validate(notebook)
        sig = lambda n: [(c.cell_type, c.source) for c in n.cells]  # noqa: E731
        if sig(actual) != sig(expected):
            raise SystemExit(f"Notebook is out of sync: {target.relative_to(ROOT)}")
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            actual = nbformat.read(target, as_version=4)
            old_code = [c for c in actual.cells if c.cell_type == "code"]
            new_code = [c for c in expected.cells if c.cell_type == "code"]
            if [c.source for c in old_code] == [c.source for c in new_code]:
                for old, new in zip(old_code, new_code, strict=True):
                    new.outputs = old.get("outputs", [])
                    new.execution_count = old.get("execution_count")
                if "execution_engine" in actual.metadata.get("polyphys", {}):
                    expected.metadata.polyphys.execution_engine = actual.metadata.polyphys.execution_engine
                if "language_info" in actual.metadata:
                    expected.metadata.language_info = actual.metadata.language_info
        nbformat.write(expected, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    lesson_sources = sorted((ROOT / "lessons").glob("[0-9][0-9]_*.py"))
    if len(lesson_sources) != 16:
        raise SystemExit(f"Expected 16 lesson sources, found {len(lesson_sources)}")

    solution_dir = ROOT / "solution_lessons"
    solution_sources = sorted(solution_dir.glob("[0-9][0-9]_*.py")) if solution_dir.is_dir() else []
    if len(solution_sources) != 16:
        raise SystemExit(f"Expected 16 solution sources in solution_lessons/, found {len(solution_sources)}")

    for source in lesson_sources:
        part = part_for_stem(source.stem)
        target = ROOT / "notebooks" / part / f"{source.stem}.ipynb"
        sync_pair(source, target, f"lessons/{source.name}", args.check)

    for source in solution_sources:
        part = part_for_stem(source.stem)
        stem_out = source.stem if source.stem.endswith("_solutions") else f"{source.stem}_solutions"
        target = ROOT / "solutions" / part / f"{stem_out}.ipynb"
        sync_pair(source, target, f"solution_lessons/{source.name}", args.check)

    total = len(lesson_sources) + len(solution_sources)
    print(f"{'Checked' if args.check else 'Built'} {total} synchronized notebooks.")


if __name__ == "__main__":
    main()
