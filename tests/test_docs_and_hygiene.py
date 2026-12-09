"""Repository hygiene tests: CommonMark/MathJax safety, executed tutorial notebooks, and version parity."""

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


def test_markdown_files_have_no_commonmark_mathjax_collisions():
    md_files = sorted(p for p in ROOT.rglob("*.md") if ".venv" not in p.parts)
    assert md_files
    for path in md_files:
        cleaned = _strip_code(path.read_text(encoding="utf-8"))
        for idx, line in enumerate(cleaned.splitlines(), 1):
            for pattern, message in MATH_HAZARDS:
                assert not pattern.search(line), f"{path.relative_to(ROOT)}:{idx}: {message}: {line}"


def test_notebooks_are_cleanly_executed_and_mathjax_safe():
    notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert len(notebooks) == 4
    for nb_path in notebooks:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        exec_counts = []
        for idx, cell in enumerate(nb["cells"]):
            src = "".join(cell["source"])
            if cell["cell_type"] == "markdown":
                cleaned = _strip_code(src)
                for pattern, message in MATH_HAZARDS:
                    assert not pattern.search(cleaned), f"{nb_path.name} cell {idx}: {message}: {src}"
            elif cell["cell_type"] == "code":
                assert cell.get("execution_count") is not None, f"{nb_path.name} cell {idx} is unexecuted"
                exec_counts.append(cell["execution_count"])
                for out in cell.get("outputs", []):
                    assert out.get("output_type") != "error", f"{nb_path.name} cell {idx} has error output"
        assert exec_counts == list(range(1, len(exec_counts) + 1)), f"{nb_path.name} has non-sequential execution"
        first_code = next(c for c in nb["cells"] if c["cell_type"] == "code")
        first_text = "".join("".join(o.get("text", [])) for o in first_code.get("outputs", []))
        assert f"polyphys {polyphys.__version__}" in first_text, f"{nb_path.name} version output mismatch: {first_text}"


def test_version_parity_across_metadata():
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    m_py = re.search(r'^version\s*=\s*"([^"]+)"', pyproject, re.MULTILINE)
    m_cit = re.search(r"^version:\s*(\S+)", citation, re.MULTILINE)
    assert m_py and m_cit
    assert polyphys.__version__ == m_py.group(1) == m_cit.group(1)
    assert "School of Engineering, Nazarbayev University" in citation
    assert "Digital Sciences" not in citation
