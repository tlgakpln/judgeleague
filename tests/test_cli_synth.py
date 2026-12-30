"""judgeleague synth and questions: planned calls first, never overwrite, names from the config."""

import json

import pytest
from typer.testing import CliRunner

from judgeleague import load_dataset
from judgeleague.cli import app
from judgeleague.providers import factory
from judgeleague.providers.base import ProviderError

from .synth.test_questions import Drafter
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


@pytest.fixture
def prompts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.png").write_bytes(b"png")
    rows = 'prompt,level,attachments\na ball,easy,"[{""kind"": ""image"", ""uri"": ""a.png"", '
    rows += '""mime"": ""image/png""}]"\na cat,hard,\n'
    (tmp_path / "in" / "prompts.csv").write_text(rows, "utf-8")
    drafter = Drafter(cost=0.01)
    monkeypatch.setattr(factory, "create_provider", lambda spec, **options: drafter)
    return ["questions", "in/prompts.csv", "--provider", "ollama:x", "--out", "dataset.jsonl"]


def test_questions_writes_a_new_dataset_to_review(prompts, tmp_path):
    done = runner.invoke(app, prompts)

    assert done.exit_code == 0, done.output
    assert done.output.index("2 call(s) to draft") < done.output.index("wrote 2 test case(s)")
    assert "questions for 2 of 2" in done.output and "cost: $0.0200" in done.output
    assert "read and correct them in dataset.jsonl" in done.output
    with pytest.warns(UserWarning, match="moved to metadata"):
        source = load_dataset(tmp_path / "in" / "prompts.csv")
    made = load_dataset(tmp_path / "dataset.jsonl")
    assert [c.id for c in made] == [c.id for c in source]
    assert made[0].attachments == source[0].attachments
    assert made[0].metadata == {"level": "easy", "questions": [{"q": "Is there a ball?"}]}
    rows = (tmp_path / "dataset.jsonl").read_text("utf-8").splitlines()
    assert all(json.loads(row)["id"] for row in rows) and '"in/a.png"' in rows[0]
    again = runner.invoke(app, prompts)
    assert again.exit_code == 2 and "exists already" in again.output
    assert "call(s)" not in again.output


def test_questions_stops_at_the_cost_limit(prompts, tmp_path):
    done = runner.invoke(app, [*prompts, "--max-cost", "0.005"])

    assert done.exit_code == 3, done.output
    assert "stopped at the cost limit" in done.output and "1 not asked" in done.output
    assert len(load_dataset(tmp_path / "dataset.jsonl")) == 2


@pytest.mark.parametrize(
    "extra, problem",
    [
        (["--out", "set.csv"], "must be a .jsonl file"),
        (["--out", "no/set.jsonl"], "no such folder"),
        (["--lang", "de"], "unknown prompt language"),
    ],
)
def test_questions_usage_errors_come_before_any_call(prompts, extra, problem):
    done = runner.invoke(app, [*prompts, *extra])

    assert done.exit_code == 2 and problem in done.output and "call(s)" not in done.output


def _rows(tmp_path, *cells):
    rows = [{"id": f"c{n}", "input": "a ball"} for n in range(1, len(cells) + 1)]
    for row, cell in zip(rows, cells, strict=True):
        if cell is not None:
            row["metadata"] = {"questions": cell}
    (tmp_path / "rows.jsonl").write_text("\n".join(map(json.dumps, rows)), "utf-8")
    return ["questions", "rows.jsonl", "--provider", "ollama:x", "--out", "new.jsonl"]


def _drafter(monkeypatch, *replies):
    drafter = Drafter(*replies)
    monkeypatch.setattr(factory, "create_provider", lambda spec, **options: drafter)
    return drafter


def test_questions_writes_what_it_has_at_a_provider_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    down = ProviderError("fake:drafter", "rate limited", 429)
    good = [{"q": "Is there a ball?"}]
    _drafter(monkeypatch, good, good, down)

    done = runner.invoke(app, _rows(tmp_path, None, None, None, None, None))

    assert done.exit_code == 3, done.output
    assert "warning: drafted questions for 2 of 5" in done.output
    assert "3 not asked: fake:drafter: rate limited (status 429)" in done.output
    made = load_dataset(tmp_path / "new.jsonl")
    assert [c.metadata.get("questions") for c in made] == [good, good, None, None, None]
    _drafter(monkeypatch)
    again = ["questions", "new.jsonl", "--provider", "ollama:x", "--out", "full.jsonl"]
    second = runner.invoke(app, again)
    assert second.exit_code == 0, second.output
    assert "3 call(s) to draft" in second.output and "2 had questions already" in second.output


def test_questions_writes_nothing_when_the_first_call_fails(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _drafter(monkeypatch, ProviderError("fake:drafter", "wrong key", 401))

    done = runner.invoke(app, _rows(tmp_path, None, None))

    assert done.exit_code == 2 and "error: fake:drafter: wrong key" in done.output
    assert not (tmp_path / "new.jsonl").exists()


def test_questions_drafts_empty_cells_and_stops_at_unreadable_ones(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drafter = _drafter(monkeypatch)

    done = runner.invoke(app, _rows(tmp_path, "[]", "  ", [], ""))

    assert done.exit_code == 0 and "4 call(s) to draft" in done.output, done.output
    (tmp_path / "new.jsonl").unlink()
    broken = runner.invoke(app, _rows(tmp_path, None, "oops"))
    assert broken.exit_code == 2 and "test case 'c2'" in broken.output, broken.output
    assert "call(s)" not in broken.output and len(drafter.calls) == 4
    assert not (tmp_path / "new.jsonl").exists()


def test_questions_names_attachments_before_the_calls(prompts):
    done = runner.invoke(app, prompts)

    note = done.output.index("attachments are not sent, so check these drafts closely:")
    assert note < done.output.index("wrote 2 test case(s)")
