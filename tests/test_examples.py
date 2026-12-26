"""The quickstart example runs as documented, and the README shows its real output."""

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
QUICKSTART = ROOT / "examples" / "quickstart"
BASELINE = "judgeleague.baseline.json"
CLI = ("-c", "from judgeleague.cli import app; app()")


def _run(folder: Path, *args: str, change: str = "") -> subprocess.CompletedProcess:
    env = os.environ | {"BOT_CHANGE": change, "PYTHONIOENCODING": "utf-8"}
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, *args], cwd=folder, env=env, capture_output=True, encoding="utf-8"
    )


def _readme_block(first_line: str) -> str:
    """The text of the README's console block that starts with `first_line`."""
    text = (ROOT / "README.md").read_text("utf-8")
    start = text.index(f"```console\n{first_line}") + len("```console\n")
    return text[start : text.index("\n```", start)]


@pytest.fixture(scope="module")
def quickstart(tmp_path_factory):
    """A copy of the example with a baseline of today's app."""
    folder = tmp_path_factory.mktemp("example") / "quickstart"
    skip = shutil.ignore_patterns(".judgeleague", "__pycache__", "eval.lock", BASELINE)
    shutil.copytree(QUICKSTART, folder, ignore=skip)
    saved = _run(folder, *CLI, "run", "--save-baseline")
    assert saved.returncode == 0, saved.stderr
    return folder


def test_friendly_change_is_inconclusive(quickstart):
    result = _run(quickstart, *CLI, "run", "--compare-to", BASELINE, change="friendly")

    assert result.returncode == 0, result.stderr
    assert _readme_block("NOT PROVEN") in result.stdout
    table = "\n".join(_readme_block("metric   ").splitlines())
    assert table in result.stdout


def test_concise_change_is_a_proven_regression(quickstart):
    result = _run(quickstart, *CLI, "run", "--compare-to", BASELINE, change="concise")
    assert result.returncode == 1, result.stderr

    compared = _run(quickstart, *CLI, "compare", BASELINE, "last")

    assert compared.returncode == 1, compared.stderr
    command = f"$ judgeleague compare {BASELINE} last"
    assert compared.stdout.rstrip() == _readme_block(command).removeprefix(f"{command}\n")


def test_the_quickstart_page_shows_real_output(quickstart):
    outputs = [_run(quickstart, *CLI, "run").stdout]
    for change in ("concise", "friendly"):
        outputs.append(
            _run(quickstart, *CLI, "run", "--compare-to", BASELINE, change=change).stdout
        )
    page = (ROOT / "docs" / "quickstart.md").read_text("utf-8")

    for block in re.findall(r"^```text\n(.*?)^```$", page, re.MULTILINE | re.DOTALL):
        assert any(block.rstrip() in out for out in outputs), block


@pytest.mark.parametrize("change, code", [("", 0), ("friendly", 0), ("concise", 1)])
def test_quickstart_pytest_file(quickstart, change, code):
    result = _run(quickstart, "-m", "pytest", "-q", "-p", "no:cacheprovider", change=change)

    assert result.returncode == code, result.stdout + result.stderr
    assert ("WORSE THAN BASELINE" in result.stdout) == bool(code)
