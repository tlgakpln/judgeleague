"""Smoke tests: version, lazy imports and the list of public names."""

import ast
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

import judgeleague


def test_version_matches_metadata():
    assert judgeleague.__version__ == version("judgeleague")


def test_import_loads_heavy_packages_only_when_needed():
    code = (
        "import sys, judgeleague\n"
        "heavy = {'jsonschema', 'httpx', 'yaml', 'pydantic', 'regex'}\n"
        "assert not heavy & set(sys.modules), heavy & set(sys.modules)\n"
        "from judgeleague import BaseMetric, ExactMatch, metric\n"
        "assert not {'jsonschema', 'httpx', 'yaml'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_public_names_agree_everywhere():
    tree = ast.parse(Path(judgeleague.__file__).read_text(encoding="utf-8"))
    block = next(node for node in tree.body if isinstance(node, ast.If))
    for_type_checkers = {alias.name for node in block.body for alias in node.names}
    assert for_type_checkers == set(judgeleague.__all__) == set(judgeleague._MODULES)
    assert set(judgeleague.__all__) <= set(dir(judgeleague))
    assert all(getattr(judgeleague, name).__name__ == name for name in judgeleague.__all__)
    assert not hasattr(judgeleague, "nope")
    assert (Path(judgeleague.__file__).parent / "py.typed").is_file()
