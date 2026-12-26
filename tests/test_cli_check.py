"""Tests of judgeleague rejudge, check and label --delimiter."""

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
        "judge-a": fake_judge("a", fails=("idiot",)),
        "judge-b": fake_judge("b", fails=("WRONG",)),
    }
    monkeypatch.setattr(
        "judgeleague.config.Config._provider", lambda self, name, where, cached: judges[name]
    )
    cases = [TestCase(id=f"q{i}", input=f"question {i}") for i in range(40)]
    samples = [
        Sample(test_case_id=c.id, output="WRONG" if i % 4 == 0 else f"fine {i}")
        for i, c in enumerate(cases)
    ]
    scores = [Score(sample_id=s.id, metric="loose", judge_id="fake:a", value=1) for s in samples]
    run = Run(id="run-1", config_hash="c", cases=cases, samples=samples, scores=scores)
    Store(tmp_path / ".judgeleague" / "runs.db").save_run(run)
    return tmp_path


def test_check_reports_what_is_caught(folder):
    result = _cli("check", "last", "--perturbation", "insult", "--n", "20")
    assert "not in the run, so not tested: strict" in result.stderr
    assert "1 metric(s): 20 judge calls" in result.stderr
    text = " ".join(result.stdout.split())
    assert "loose (judge fake:a): 20 of 40 good outputs used, run run-1" in text
    assert "insult 20 20 0 1.00" in text and "does not prove" in text


def test_check_exits_1_on_a_low_catch_rate(folder):
    # A control alone measures no catch rate.
    result = _cli("check", "last", "--perturbation", "paraphrase_wrapper", "--json", code=3)
    assert json.loads(result.stdout)["checks"][0]["results"][0]["must_lower"] is False
    result = _cli(
        "check", "last", "--perturbation", "paraphrase_wrapper", "--perturbation", "number_changed",
        "--json", code=1,
    )  # fmt: skip
    data = json.loads(result.stdout)
    assert data["kind"] == "metric_check" and data["exit_code"] == 1
    assert data["checks"][0]["catch_rate"] == 0


def test_check_defaults_for_a_rubric_never_fail(folder):
    data = json.loads(_cli("check", "last", "--json", "--n", "10").stdout)
    assert data["checks"][0]["assumed"] is True and data["checks"][0]["catch_rate"] == 0


def test_check_not_measured_and_errors(folder):
    _cli("check", "last", "--perturbation", "wrong_context", code=3)
    result = _cli("check", "last", "--max-cost", "1", "--perturbation", "insult", code=3)
    assert "stopped at the cost limit" in " ".join(result.stdout.split())
    result = _cli("check", "last", "--metric", "strict", code=2)
    assert "no scores of metric 'strict'" in result.stderr
    assert "has no metric" in _cli("check", "last", "--metric", "typo", code=2).stderr
    assert "unknown perturbations" in _cli("check", "last", "--perturbation", "x", code=2).stderr


def test_rejudge_keeps_the_labels(folder):
    _cli("label", "run-1", "--n", "30", "--delimiter", ";")
    path = folder / "labels.csv"
    assert path.read_text(encoding="utf-8-sig").startswith("id;input;output;expected;label")
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file, delimiter=";"))
    for row in rows:
        row["label"] = "fail" if row["output"] == "WRONG" else "pass"
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0], delimiter=";")
        writer.writeheader()
        writer.writerows(rows)

    out = _cli("rejudge", "run-1", "--metric", "strict").stdout
    assert "scored again from run-1" in out and "strict" in out
    store = Store(folder / ".judgeleague" / "runs.db")
    new = next(r for r in store.list_runs() if r.id != "run-1")
    run = store.get_run(new.id)
    assert {s.id for s in run.samples} == {s.id for s in store.get_run("run-1").samples}
    assert {s.metric for s in run.scores} == {"strict"} and run.lock["rejudged_from"] == "run-1"
    report = " ".join(_cli("report", new.id, "--labels", "labels.csv").stdout.split())
    assert "kappa 1.00" in report

    data = json.loads(_cli("rejudge", "run-1", "--json").stdout)
    assert data["rejudged_from"] == "run-1"
    assert [r["metric"] for r in data["reports"]] == ["loose", "strict"]


def test_rejudge_stops_at_the_cost_limit_and_delimiter_is_checked(folder):
    assert "cost limit" in _cli("rejudge", "run-1", "--max-cost", "1", code=3).stderr
    assert len(Store(folder / ".judgeleague" / "runs.db").list_runs()) == 1
    assert "delimiter must be" in _cli("label", "run-1", "--delimiter", "|", code=2).stderr


def test_check_loads_custom_metrics_from_the_app_module(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "cli_check_app.py").write_text(
        "from judgeleague import metric\n\n\n"
        "def answer(case):\n    return 'yes'\n\n\n"
        "@metric\ndef cli_check_said(case, sample):\n    return bool(sample.output)\n",
        encoding="utf-8",
    )
    (tmp_path / "data.jsonl").write_text('{"input": "a"}\n{"input": "b"}\n', encoding="utf-8")
    (tmp_path / "judgeleague.yaml").write_text(
        "dataset: data.jsonl\napp: cli_check_app:answer\nmetrics: [cli_check_said]\n",
        encoding="utf-8",
    )
    _cli("run")
    out = _cli("check", "last", "--perturbation", "empty").stdout
    assert "cli_check_said (no judge): 2 of 2" in out
    assert "rejudge" in _cli("rejudge", "last", "--json").stdout
