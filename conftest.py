"""Root pytest configuration: skip optional-dependency doctests in a pure-stdlib install."""

from __future__ import annotations

import importlib.util

import pytest

OPTIONAL_DOCTEST_MODULES = {
    "polyphys.simulation": "numpy",
    "polyphys.viz": "matplotlib",
}


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        for mod_name, pkg_name in OPTIONAL_DOCTEST_MODULES.items():
            if item.name == mod_name and importlib.util.find_spec(pkg_name) is None:
                item.add_marker(pytest.mark.skip(reason=f"doctest needs optional dependency {pkg_name}"))
