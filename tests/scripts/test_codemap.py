"""Tests for scripts/codemap.py, run against a throwaway tree."""

import importlib.util
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "codemap.py"
_spec = importlib.util.spec_from_file_location("codemap", _SCRIPT)
codemap = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(codemap)

_SAMPLE = '''"""Sample module.

More detail.
"""


def public(a, /, b: int = 1, *, c="x", **kw) -> str:
    return c


def _private():
    pass


class Thing(Base, metaclass=Meta):
    @property
    def name(self) -> str:
        return ""

    async def run(
        self,
        *items: tuple[int, str],
    ) -> None:
        pass

    def _hidden(self):
        pass


class _Secret:
    def visible(self):
        pass
'''


def _write(root: Path, name: str, source: str) -> None:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(source, encoding="utf-8")


@pytest.fixture
def root(tmp_path):
    _write(tmp_path, "src/judgeleague/sample.py", _SAMPLE)
    _write(tmp_path, "scripts/tool.py", '"""A tool."""\n')
    return tmp_path


def test_public_symbols_and_line_ranges(root):
    body = codemap.build(root).removeprefix(codemap.HEADER)
    assert body.splitlines() == [
        "scripts/tool.py — A tool.",
        "src/judgeleague/sample.py — Sample module.",
        '  L7-8 def public(a, /, b: int = 1, *, c="x", **kw) -> str',
        "  L15-27 class Thing(Base, metaclass=Meta)",
        "    L16-18 def name(self) -> str",
        "    L20-24 async def run(self, *items: tuple[int, str]) -> None",
    ]


def test_output_is_deterministic_lf(root):
    assert codemap.main([], root=root) == 0
    first = (root / codemap.OUTPUT).read_bytes()
    assert codemap.main([], root=root) == 0
    assert (root / codemap.OUTPUT).read_bytes() == first
    assert b"\r" not in first


def test_check_fresh_and_stale(root, capsys):
    target = root / codemap.OUTPUT
    assert codemap.main(["--check"], root=root) == 1
    assert not target.exists()

    codemap.main([], root=root)
    assert codemap.main(["--check"], root=root) == 0

    target.write_bytes(target.read_bytes().replace(b"\n", b"\r\n"))
    assert codemap.main(["--check"], root=root) == 0

    _write(root, "scripts/tool.py", '"""A changed tool."""\n')
    before = target.read_bytes()
    assert codemap.main(["--check"], root=root) == 1
    assert target.read_bytes() == before
    assert "stale" in capsys.readouterr().err


@pytest.mark.parametrize("args", [[], ["--check"]])
def test_missing_docstring_fails_with_file_name(root, capsys, args):
    _write(root, "src/judgeleague/bare.py", "x = 1\n")
    assert codemap.main(args, root=root) == 1
    assert "src/judgeleague/bare.py" in capsys.readouterr().err
