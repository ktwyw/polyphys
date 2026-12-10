"""Repository hygiene tests: MathJax safety, 32 executed book notebooks, README gallery links, and version parity."""

from __future__ import annotations

import json
import re
from pathlib import Path

import polyphys

ROOT = Path(__file__).resolve().parent.parent

FENCED_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
MATH_HAZARDS = (
    (re.compile(r"\^\*"), "unescaped ^* inside Markdown/MathJax (use ^{\\ast})"),
    (re.compile(r"\(\$"), "($ inline-math delimiter adjacency"),
    (re.compile(r"\$\)"), "$) inline-math delimiter adjacency"),
    (re.compile(r"[–—]\$|\$[–—]"), "en/em-dash adjacent to $ delimiter"),
    (re.compile(r"\\[,;!]"), r"backslash before ASCII punctuation (\, \; \!) stripped by CommonMark"),
)


def _strip_code(md_text: str) -> str:
    return INLINE_CODE_RE.sub("", FENCED_BLOCK_RE.sub("", md_text))


def test_markdown_files_have_no_commonmark_mathjax_collisions_or_table_pipes():
    md_files = sorted(p for p in ROOT.rglob("*.md") if ".venv" not in p.parts and "_build" not in p.parts)
    assert md_files
    for path in md_files:
        cleaned = _strip_code(path.read_text(encoding="utf-8"))
        for idx, line in enumerate(cleaned.splitlines(), 1):
            for pattern, message in MATH_HAZARDS:
                assert not pattern.search(line), f"{path.relative_to(ROOT)}:{idx}: {message}: {line}"
            if line.lstrip().startswith("|"):
                for match in re.finditer(r"\$[^$]+\$", line):
                    assert "|" not in match.group(0), (
                        f"{path.relative_to(ROOT)}:{idx}: unescaped pipe inside GFM table math: {match.group(0)}"
                    )


def test_all_32_book_notebooks_are_cleanly_executed_and_mathjax_safe():
    chapters = sorted((ROOT / "notebooks").rglob("[0-9][0-9]_*.ipynb"))
    solutions = sorted((ROOT / "solutions").rglob("[0-9][0-9]_*.ipynb"))
    assert len(chapters) == 16, f"Expected 16 chapter notebooks, found {len(chapters)}"
    assert len(solutions) == 16, f"Expected 16 worked-solution notebooks, found {len(solutions)}"

    for nb_path in chapters + solutions:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        exec_counts = []
        png_count = 0
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                cleaned = _strip_code(src)
                for pattern, message in MATH_HAZARDS:
                    assert not pattern.search(cleaned), f"{nb_path.name} cell {idx}: {message}"
                for line in cleaned.splitlines():
                    if line.lstrip().startswith("|"):
                        for match in re.finditer(r"\$[^$]+\$", line):
                            assert "|" not in match.group(0), (
                                f"{nb_path.name} cell {idx}: unescaped pipe in GFM table math: {match.group(0)}"
                            )
                prose = re.sub(r"\$\$.*?\$\$", "", cleaned, flags=re.DOTALL)
                prose = re.sub(r"\$[^$]*\$", "", prose)
                prose = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", prose)
                assert "!" not in prose, f"Exclamation mark in prose of {nb_path.name} cell {idx}"
            elif cell["cell_type"] == "code":
                assert cell.get("execution_count") is not None, f"{nb_path.name} cell {idx} is unexecuted"
                exec_counts.append(cell["execution_count"])
                for out in cell.get("outputs", []):
                    assert out.get("output_type") != "error", f"{nb_path.name} cell {idx} has error output"
                    if "image/png" in out.get("data", {}):
                        png_count += 1
        assert png_count >= 1, f"{nb_path.name} has no rendered PNG figure"
        assert exec_counts == list(range(1, len(exec_counts) + 1)), f"{nb_path.name} has non-sequential execution"
        first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
        first_text = "".join("".join(o.get("text", [])) for o in first_code.get("outputs", []))
        assert f"polyphys {polyphys.__version__}" in first_text, f"{nb_path.name} version output mismatch: {first_text}"
        if "solutions" not in nb_path.parts:
            full_md = "\n".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "markdown").lower()
            for req in ("learning objectives", "physical principles", "inside the algorithm", "exercises"):
                assert req in full_md, f"Missing section {req!r} in {nb_path.name}"


def test_version_parity_author_affiliation_and_readme_gallery_links():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    m_cit = re.search(r"^version:\s*(\S+)", citation, re.MULTILINE)
    assert m_py and m_cit
    assert polyphys.__version__ == m_py.group(1) == m_cit.group(1)

    for rel in ("README.md", "myst.yml", "CITATION.cff", "docs/intro.md"):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "School of Engineering, Nazarbayev University" in text
        assert "Digital Sciences" not in text
        assert "0000-0002-8488-9833" in text
        assert "wangyanwei@gmail.com" in text

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    img_srcs = re.findall(r'src="(docs/images/[^"]+)"', readme)
    assert len(img_srcs) >= 20
    for img_rel in img_srcs:
        assert (ROOT / img_rel).is_file(), f"Missing README image: {img_rel}"
        linked_md = f"]({img_rel})" in readme
        linked_html = f'href="{img_rel}"' in readme
        assert linked_md or linked_html, f"Unlinked README image thumbnail: {img_rel}"
