# Contributing

Contributions are welcome — bug reports, new models, worked examples, or better explanations.

## Development setup

```bash
git clone https://github.com/ktwyw/polyphys.git
cd polyphys
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,examples,course,showcase,apps]"
pre-commit install               # optional: lint automatically on every commit
```

## Before opening a pull request

```bash
ruff check . && ruff format .    # lint and format
pytest                           # unit tests, doctests and all example/course/showcase scripts
python docs/validate.py          # validation against reference data and exact results
```

## Guidelines

- **Units:** the conventions in `polyphys/__init__.py` (nm, g/mol, K, J, Pa, kg/m³; lab units in
  `characterization`); state the units of every argument and return value in the docstring.
- **Sources:** cite the origin of every equation or parameter (textbook, paper or handbook) in the
  module docstring and add it to `docs/THEORY.md`. Database values in `polymers.py` must carry a source.
- **Tests:** add a test for every new function, ideally checked against a textbook value or an exact
  limit. If a published reference value exists, add it to `docs/validate.py`.
- **No dependencies:** keep the core package pure Python; examples, course and showcase scripts may
  use numpy/matplotlib (declare them with a `# requires:` line in the docstring).
- **Examples:** new example scripts are numbered `NN_short_name.py`, print their results, and are
  listed in `examples/README.md`. They run automatically in CI.
- **Course scripts:** follow the weekly numbering `wNN_MM_short_name.py`, start with the week, learning
  goal and reading, and are listed in the week's `README.md`.

## Showcase scripts

Advanced, animation and figure scripts must honour `POLYPHYS_QUICK=1` (a fast, coarse run)
so that the test suite can run them on every push; long simulations belong behind that switch.

## Regenerating documentation assets

```bash
python docs/make_figures.py      # README gallery images (writes into docs/images/)
python docs/validate.py          # docs/VALIDATION.md
```
