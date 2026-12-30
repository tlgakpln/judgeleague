"""Tests of judgeleague audit."""

import json
import runpy
import shutil
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judgeleague.cli import app
from judgeleague.store import Store

ROOT = Path(__file__).resolve().parent.parent
EXAMPLE = ROOT / "examples" / "audit"


def _cli(*args, code=0):
    result = CliRunner().invoke(app, ["audit", *args])
    assert result.exit_code == code, (result.output, result.exception)
    return result


@pytest.fixture
def folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    shutil.copy(EXAMPLE / "results.csv", tmp_path)
    return tmp_path


def _file(path, scores, metric="s"):
    rows = [
        {"id": f"c{i}", "input": f"q{i}", "output": "a", metric: v} for i, v in enumerate(scores)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def test_the_example_is_what_its_script_writes_and_its_readme_shows(folder):
    rows = runpy.run_path(str(EXAMPLE / "make_data.py"))["rows"]()
    lines = (EXAMPLE / "results.csv").read_text("utf-8").splitlines()
    assert lines[1:] == [",".join(str(v) for v in row.values()) for row in rows]

    out = _cli("results.csv", "--label", "correctness=human").output

    assert "human labels of correctness: column human" in out
    readme = (EXAMPLE / "README.md").read_text("utf-8")
    block = readme.split("$ judgeleague audit results.csv --label correctness=human\n...\n")[1]
    assert block.split("\n```")[0] in out


def test_json_save_and_critical(folder):
    result = _cli("results.csv", "--critical", "correctness", "--save", "--json", code=1)
    payload = json.loads(result.stdout)

    assert payload["kind"] == "audit" and payload["exit_code"] == 1
    assert payload["source"]["scores"] == ["correctness"]
    assert "read results.csv" in result.stderr
    stored = Store(folder / ".judgeleague" / "runs.db").get_run(payload["run_id"])
    assert len(stored.samples) == 100


def test_compare_to(folder):
    old = _file(folder / "old.jsonl", [1] * 20)
    new = _file(folder / "new.jsonl", [0] * 20)

    assert "BROKE: s got worse" in _cli(new, "--compare-to", old, code=1).output
    assert "BROKE" not in _cli(old, "--compare-to", old).output


def test_too_many_invalid_scores_exit_3(folder):
    path = _file(folder / "r.jsonl", [1, 1, "x"])

    assert "could not measure s" in _cli(path, "--score", "s", code=3).output


def test_rejudge(folder):
    path = folder / "r.jsonl"
    rows = [{"id": str(i), "input": "q", "output": "a", "expected": "a"} for i in range(20)]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (folder / "judgeleague.yaml").write_text(
        "dataset: unused.jsonl\napp: not_a_module:never\nmetrics: [exact]\n"
    )

    out = _cli(str(path), "--rejudge").output

    assert "exact" in out and "1.00" in out


def test_usage_errors_are_one_safe_line(folder):
    path = folder / "r.jsonl"
    path.write_text(json.dumps({"input": "q", "a\x1b[31m": "text"}) + "\n", encoding="utf-8")

    out = _cli(str(path), code=2).output
    assert "\x1b" not in out and out.startswith("error:") and out.count("\n") == 1
    for args in (["--label", "x"], ["--scale", "5"], ["--judge", "j", "--no-judge"]):
        _cli("results.csv", *args, code=2)
    _cli("results.csv", "--rejudge", "--score", "correctness", code=2)
    _cli("missing.csv", code=2)
    _cli("results.csv", "--rejudge", code=2)  # no configuration


def _two(path, s, t):
    rows = [
        {"id": f"c{i}", "input": f"q{i}", "output": "a", "s": s[i], "t": t[i]} for i in range(20)
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


@pytest.mark.parametrize("t, code", [(1, 3), (0, 1)])
def test_audit_refuses_an_unmeasured_older_file(folder, t, code):
    old = _two(folder / "old.jsonl", [None] * 18 + [1] * 2, [1] * 20)
    new = _two(folder / "new.jsonl", [1] * 20, [t] * 20)

    result = _cli(new, "--compare-to", old, "--json", code=code)

    assert json.loads(result.stdout)["exit_code"] == code
    assert "could not measure s in " in result.stderr
    assert "old.jsonl: 18 invalid scores" in result.stderr and "new baseline" not in result.stderr
