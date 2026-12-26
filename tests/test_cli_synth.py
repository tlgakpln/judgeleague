"""judgeleague synth: planned calls first, never overwrites, provider names from the config."""

import pytest
from typer.testing import CliRunner

from judgeleague import load_dataset
from judgeleague.cli import app
from judgeleague.providers import factory

from .synth.test_testset import TEXTS, Writer

runner = CliRunner()


@pytest.fixture
def documents(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    for number, text in enumerate(TEXTS[:2]):
        (tmp_path / f"d{number}.md").write_text(text, "utf-8")
    monkeypatch.setattr(factory, "create_provider", lambda spec, **options: Writer())
    return ["synth", "d0.md", "d1.md", "--provider", "ollama:x"]


def test_writes_a_new_file_and_refuses_to_overwrite(documents, tmp_path):
    done = runner.invoke(app, [*documents, "--n", "2"])

    assert done.exit_code == 0, done.output
    assert done.output.index("2 call(s) to write") < done.output.index("wrote 2 test case(s)")
    assert "read them before use" in done.output
    assert len(load_dataset(tmp_path / "testset.jsonl")) == 2
    again = runner.invoke(app, documents)
    assert again.exit_code == 2 and "exists already" in again.output
    assert "call(s)" not in again.output


def test_says_what_is_missing(documents):
    done = runner.invoke(app, [*documents, "--out", "a.csv", "--no-verify"])

    assert done.exit_code == 0 and "made 2 of 20" in done.output
    assert "verify them" not in done.output


@pytest.mark.parametrize(
    "extra, problem",
    [
        (["--out", "set.txt"], "set.txt"),
        (["--out", "no/set.jsonl"], "no such folder"),
        (["--lang", "de"], "unknown prompt language"),
    ],
)
def test_usage_errors_come_before_any_call(documents, extra, problem):
    done = runner.invoke(app, [*documents, *extra])

    assert done.exit_code == 2 and problem in done.output and "call(s)" not in done.output
