"""Tests of judgeleague label, report and calibrate."""

import csv
import json

import pytest
from typer.testing import CliRunner

from judgeleague.cli import app
from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.store import Store

CONFIG = """\
dataset: data.jsonl
app: none:none
metrics:
  - kind: rubric
    name: loose
    criteria: It is right.
    provider: judge-a
  - kind: rubric
    name: strict
    criteria: It is right.
    provider: judge-b
"""


def _cli(*args, code=0):
    result = CliRunner().invoke(app, list(args))
    assert result.exit_code == code, (result.output, result.exception)
    return result


@pytest.fixture
def folder(tmp_path, monkeypatch, fake_judge):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "judgeleague.yaml").write_text(CONFIG, encoding="utf-8")
    judges = {
        "judge-a": fake_judge("a", fails=("BAD",)),
        "judge-b": fake_judge("b", fails=("WRONG",)),
    }
    monkeypatch.setattr(
        "judgeleague.config.Config._provider", lambda self, name, where, cached: judges[name]
    )
    cases = [TestCase(id=f"q{i}", input=f"question {i}") for i in range(60)]
    samples = [
        Sample(test_case_id=c.id, output="WRONG" if i % 3 == 0 else "fine")
        for i, c in enumerate(cases)
    ]
    scores = [Score(sample_id=s.id, metric="loose", judge_id="fake:a", value=1) for s in samples]
    run = Run(id="run-1", config_hash="c", cases=cases, samples=samples, scores=scores)
    Store(tmp_path / ".judgeleague" / "runs.db").save_run(run)
    return tmp_path


def test_label_then_report_then_calibrate(folder):
    out = _cli("label", "last", "--n", "50").output
    assert "wrote 50 outputs of run run-1" in out
    path = folder / "labels.csv"
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for row in rows:
        row["label"] = "fail" if row["output"] == "WRONG" else "pass"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0], delimiter=";")  # as some spreadsheets save
        writer.writeheader()
        writer.writerows(rows)

    text = " ".join(_cli("report", "last", "--labels", "labels.csv").output.split())
    assert "corrected with 50 human-labelled cases" in text and "(raw mean 1.00)" in text
    payload = json.loads(_cli("report", "run-1", "--labels", "labels.csv", "--json").stdout)
    assert payload["reports"][0]["corrected_mean"] == pytest.approx(2 / 3, abs=0.1)

    result = _cli("calibrate", "last", "--labels", "labels.csv", "--json")
    payload = json.loads(result.stdout)
    assert payload["winner"] == "strict" and payload["clear"] is True
    assert "2 judge(s) x 50 labelled item(s)" in result.stderr


def test_usage_errors(folder):
    assert "no human labels" in _cli("report", "last").output
    assert "give both" in _cli("report", "last", "--metric", "loose", code=2).output
    (folder / "labels.csv").write_text("id,label\nq1,1\n", encoding="utf-8")
    result = _cli("calibrate", "last", "--labels", "labels.csv", "--metric", "nope", code=2)
    assert "no judge metric" in result.output
    _cli("label", "last", code=2)  # would replace labels.csv
