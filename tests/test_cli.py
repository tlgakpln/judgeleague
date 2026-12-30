"""Tests of the judgeleague command."""

import json
import subprocess
import sys

import pytest
from typer.testing import CliRunner

from judgeleague.baseline import save_baseline
from judgeleague.cli import app
from judgeleague.store import Store

APP = """
import os

from judgeleague import metric

@metric
def dead(case, sample):
    raise RuntimeError("judge down")

@metric
def flaky(case, sample):
    if int(case.id[1:]) < int(os.environ.get("JUDGE_DOWN", 0)):
        raise RuntimeError("judge down")
    return True

def answer(case):
    print("noise from the app")
    if int(case.id[1:]) < int(os.environ.get("APP_CRASHES", 0)):
        raise RuntimeError("boom")
    wrong = os.environ.get("APP_BROKEN") and case.id != "c0"
    return "no" if wrong else case.id
"""
YAML = """
dataset: q.jsonl
app: cli_app:answer
metrics: [exact]
"""


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("APP_BROKEN", raising=False)
    monkeypatch.delenv("APP_CRASHES", raising=False)
    monkeypatch.delenv("JUDGE_DOWN", raising=False)
    monkeypatch.delitem(sys.modules, "cli_app", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    (tmp_path / "cli_app.py").write_text(APP)
    (tmp_path / "judgeleague.yaml").write_text(YAML)
    rows = [
        {"id": f"c{i}", "input": f"q {i}", "expected": f"c{i}", "metadata": {"odd": i % 2}}
        for i in range(10)
    ]
    (tmp_path / "q.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    return tmp_path


def _cli(*args, code=0, **kwargs):
    result = CliRunner().invoke(app, list(args), **kwargs)
    assert result.exit_code == code, (result.output, result.exception)
    return result


def test_run_save_compare(project, monkeypatch):
    out = _cli("run", "--name", "good", "--save-baseline").output
    assert "10 cases x 1 repeat(s): 10 app calls" in out and "exact" in out
    assert (project / "judgeleague.baseline.json").exists() and (project / "eval.lock").exists()

    monkeypatch.setenv("APP_BROKEN", "1")
    result = _cli("run", "--compare-to", "judgeleague.baseline.json", "--save-baseline", code=1)
    assert "BROKE: exact got worse" in result.output and "baseline not saved" in result.output
    assert "BROKE" in _cli("compare", "good", "last", code=1).output
    assert "BROKE" not in _cli("compare", "good", "good").output
    payload = json.loads(_cli("compare", "last~1", "last", "--json", code=1).stdout)
    assert payload["kind"] == "run_comparison"
    _cli("run", "--compare-to", "good", "--html", "run.html", code=1)
    assert "BROKE: exact got worse" in (project / "run.html").read_text("utf-8")


REFUSED = "baseline not saved: could not measure {}; see the first error above. Fix the cause"


def test_an_unmeasured_run_writes_no_baseline(project, monkeypatch):
    baseline = project / "judgeleague.baseline.json"
    monkeypatch.setenv("APP_CRASHES", "10")

    result = _cli("run", "--save-baseline", code=3)

    assert REFUSED.format("exact") in result.stderr and not baseline.exists()
    monkeypatch.delenv("APP_CRASHES")
    _cli("run", "--save-baseline")
    good = baseline.read_bytes()
    monkeypatch.setenv("APP_CRASHES", "10")
    assert REFUSED.format("exact") in _cli("run", "--save-baseline", code=3).stderr
    assert baseline.read_bytes() == good


@pytest.mark.parametrize("crashes, code", [(2, 0), (3, 3)])
def test_a_baseline_allows_up_to_a_tenth_invalid(project, monkeypatch, crashes, code):
    rows = [{"id": f"c{i}", "input": f"q {i}", "expected": f"c{i}"} for i in range(20)]
    (project / "q.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    monkeypatch.setenv("APP_CRASHES", str(crashes))

    _cli("run", "--save-baseline", code=code)

    assert (project / "judgeleague.baseline.json").exists() == (code == 0)


def test_one_unmeasured_metric_refuses_the_whole_baseline(project):
    (project / "judgeleague.yaml").write_text(YAML.replace("[exact]", "[exact, dead]"))

    result = _cli("run", "--save-baseline", code=3)

    assert REFUSED.format("dead") in result.stderr
    assert not (project / "judgeleague.baseline.json").exists()


def test_an_unmeasured_run_that_is_also_worse_gives_one_reason(project, monkeypatch):
    _cli("run", "--save-baseline")
    (project / "judgeleague.yaml").write_text(YAML.replace("[exact]", "[exact, dead]"))
    monkeypatch.setenv("APP_BROKEN", "1")

    result = _cli("run", "--compare-to", "judgeleague.baseline.json", "--save-baseline", code=1)

    assert "BROKE: exact got worse" in result.output
    assert REFUSED.format("dead") in result.stderr
    assert result.stderr.count("baseline not saved") == 1


NOTHING = "could not compare with judgeleague.baseline.json: no case was scored in both runs"
AGAINST = ("run", "--compare-to", "judgeleague.baseline.json")


def _baseline_then_cases(project, ids):
    """Save a baseline of c0..c9, then give the dataset these ids."""
    _cli("run", "--save-baseline")
    rows = [{"id": name, "input": f"q {i}", "expected": f"c{i}"} for i, name in enumerate(ids)]
    (project / "q.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


OTHER = [f"d{i}" for i in range(10)]


def test_nothing_to_compare_exits_3(project):
    _baseline_then_cases(project, OTHER)
    baseline = project / "judgeleague.baseline.json"
    good = baseline.read_bytes()

    assert NOTHING in _cli(*AGAINST, code=3).stderr
    result = _cli(*AGAINST, "--json", code=3)
    assert json.loads(result.stdout)["exit_code"] == 3 and NOTHING in result.stderr
    result = _cli(*AGAINST, "--save-baseline", code=3)

    refused = "baseline not saved: nothing could be compared with judgeleague.baseline.json; "
    assert refused + "to replace it on purpose, leave out --compare-to" in result.stderr
    assert result.stderr.count("baseline not saved") == 1
    assert baseline.read_bytes() == good


def test_no_shared_metric_exits_3(project):
    _cli("run", "--save-baseline")
    (project / "judgeleague.yaml").write_text(YAML.replace("[exact]", "[contains]"))

    assert NOTHING in _cli(*AGAINST, code=3).stderr


def test_one_shared_case_is_a_comparison(project):
    _baseline_then_cases(project, ["c0", *OTHER[1:]])

    assert NOTHING not in _cli(*AGAINST, code=0).stderr


def test_a_proven_failure_stays_exit_1_when_nothing_compared(project):
    _baseline_then_cases(project, OTHER)
    (project / "judgeleague.yaml").write_text(
        YAML.replace("[exact]", "[{kind: exact, min_pass_rate: 1}]")
    )

    assert NOTHING in _cli(*AGAINST, code=1).stderr


def _cases(project, n):
    rows = [{"id": f"c{i}", "input": f"q {i}", "expected": f"c{i}"} for i in range(n)]
    (project / "q.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


INVALID = "could not measure exact: {} invalid scores"


@pytest.mark.parametrize("crashes, n, code", [(27, 30, 3), (4, 30, 3), (3, 30, 0), (2, 20, 0)])
def test_report_and_compare_refuse_over_a_tenth_invalid(project, monkeypatch, crashes, n, code):
    _cases(project, n)
    _cli("run", "--name", "good")
    monkeypatch.setenv("APP_CRASHES", str(crashes))
    _cli("run", "--name", "new", code=code)

    for args in (["report", "new"], ["compare", "good", "new"]):
        result = _cli(*args, code=code)
        assert (INVALID.format(crashes) in result.stderr) == (code == 3)
        assert "exact" in result.stdout and "could not measure" not in result.stdout
        payload = json.loads(_cli(*args, "--json", code=code).stdout)
        assert "exit_code" not in payload


def test_a_proven_failure_beats_invalid_scores(project, monkeypatch):
    _cli("run", "--name", "good")
    (project / "judgeleague.yaml").write_text(
        YAML.replace("[exact]", "[{kind: exact, critical: true}]")
    )
    monkeypatch.setenv("APP_BROKEN", "1")
    monkeypatch.setenv("APP_CRASHES", "5")
    _cli("run", "--name", "new", code=1)

    for args in (["report", "new"], ["compare", "good", "new"]):
        assert INVALID.format(5) in _cli(*args, code=1).stderr


def _baseline_with_a_dead_judge(project, monkeypatch, name="judgeleague.baseline.json"):
    """18 of 20 flaky scores of the baseline are invalid, exact is fine."""
    _cases(project, 20)
    (project / "judgeleague.yaml").write_text(YAML.replace("[exact]", "[exact, flaky]"))
    monkeypatch.setenv("JUDGE_DOWN", "18")
    _cli("run", "--name", "old", code=3)
    monkeypatch.delenv("JUDGE_DOWN")
    store = Store(project / ".judgeleague" / "runs.db")
    save_baseline(store.get_run(store.list_runs()[0].id), project / name)


IN_FILE = "could not measure flaky in the baseline: 18 invalid scores; write a new baseline"


def test_compare_refuses_an_unmeasured_baseline(project, monkeypatch):
    _baseline_with_a_dead_judge(project, monkeypatch)
    _cli("run", "--name", "new")

    assert IN_FILE in _cli("compare", "judgeleague.baseline.json", "new", code=3).stderr
    stored = _cli("compare", "old", "new", code=3).stderr
    assert "could not measure flaky in old: 18 invalid scores" in stored
    assert "new baseline" not in stored
    monkeypatch.setenv("APP_BROKEN", "1")
    _cli("run", "--name", "bad")
    assert IN_FILE in _cli("compare", "judgeleague.baseline.json", "bad", code=1).stderr


def test_compare_names_both_unmeasured_sides(project, monkeypatch):
    _baseline_with_a_dead_judge(project, monkeypatch)
    monkeypatch.setenv("JUDGE_DOWN", "5")
    _cli("run", "--name", "new", code=3)

    said = _cli("compare", "judgeleague.baseline.json", "new", code=3).stderr

    assert IN_FILE in said and "could not measure flaky: 5 invalid scores" in said


def test_run_compare_to_an_unmeasured_baseline_exits_3(project, monkeypatch):
    _baseline_with_a_dead_judge(project, monkeypatch)
    baseline = project / "judgeleague.baseline.json"
    good = baseline.read_bytes()

    assert IN_FILE in _cli(*AGAINST, code=3).stderr
    result = _cli(*AGAINST, "--json", code=3)
    assert json.loads(result.stdout)["exit_code"] == 3 and IN_FILE in result.stderr
    result = _cli(*AGAINST, "--save-baseline", code=3)
    refused = (
        "baseline not saved: judgeleague.baseline.json could not be measured for flaky; "
        "to replace it on purpose, leave out --compare-to"
    )
    assert refused in result.stderr and result.stderr.count("baseline not saved") == 1
    assert baseline.read_bytes() == good
    stored = _cli("run", "--compare-to", "old", code=3).stderr
    assert "could not measure flaky in old: 18 invalid scores" in stored

    monkeypatch.setenv("APP_BROKEN", "1")
    assert IN_FILE in _cli(*AGAINST, "--save-baseline", code=1).stderr
    assert baseline.read_bytes() == good


@pytest.mark.parametrize(
    "variable, refusal",
    [("JUDGE_DOWN", "could not measure flaky; see the first"), ("", "nothing could be compared")],
)
def test_an_unmeasured_baseline_is_not_the_first_refusal(project, monkeypatch, variable, refusal):
    _baseline_with_a_dead_judge(project, monkeypatch)
    if variable:
        monkeypatch.setenv(variable, "18")
    else:
        rows = [{"id": f"d{i}", "input": f"q {i}", "expected": f"d{i}"} for i in range(20)]
        (project / "q.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    result = _cli(*AGAINST, "--save-baseline", code=3)

    assert f"baseline not saved: {refusal}" in result.stderr
    assert result.stderr.count("baseline not saved") == 1


def test_compare_ignores_a_metric_that_only_the_candidate_has(project):
    _cli("run", "--name", "good")
    (project / "judgeleague.yaml").write_text(YAML.replace("[exact]", "[exact, dead]"))
    _cli("run", "--name", "new", code=3)

    assert "could not measure" not in _cli("compare", "good", "new").stderr


def test_json_has_only_json_on_stdout(project):
    result = _cli("run", "--json")
    payload = json.loads(result.stdout)
    assert payload["exit_code"] == 0 and payload["reports"][0]["mean"] == 1
    assert "noise from the app" in result.stderr


def test_min_pass_rate_and_critical_fail(project, monkeypatch):
    monkeypatch.setenv("APP_BROKEN", "1")
    (project / "judgeleague.yaml").write_text(
        YAML.replace("[exact]", "[{kind: exact, min_pass_rate: 1}]")
    )
    assert "BELOW MINIMUM PASS RATE: exact" in _cli("run", code=1).output
    (project / "judgeleague.yaml").write_text(
        YAML.replace("[exact]", "[{kind: exact, critical: true}]")
    )
    assert "CRITICAL FAILURE" in _cli("run", code=1).output


def test_tag_leaves_the_lock_alone(project):
    out = _cli("run", "--tag", "odd=1").output
    assert "5 cases" in out and not (project / "eval.lock").exists()
    assert "no case matches" in _cli("run", "--tag", "odd=7", code=2).stderr
    _cli("run", "--tag", "odd=1", "--save-baseline", code=2)


def test_errors_are_one_line(project):
    (project / "judgeleague.yaml").write_text(YAML + "oops: 1\n")
    error = _cli("run", code=2).stderr
    assert error.startswith("error: judgeleague.yaml: oops: unknown key") and error.count("\n") == 1
    (project / "judgeleague.yaml").write_text(YAML.replace("cli_app", "missing_app"))
    assert "cannot load missing_app:answer" in _cli("run", code=2).stderr
    assert "no such configuration file" in _cli("run", "nope.yaml", code=2).stderr
    assert "there is no run" in _cli("compare", "a", "b", code=2).stderr


def test_cost_limit_exits_3(project):
    (project / "cli_app.py").write_text(
        "def answer(case):\n    return {'output': 'x', 'cost_usd': 1.0}\nanswer.priced = True\n"
    )
    (project / "judgeleague.yaml").write_text(YAML + "concurrency: 1\n")
    error = _cli("run", "--max-cost", "2", code=3).stderr
    assert "stopped: cost limit" in error and "--resume " in error
    run_id = Store(".judgeleague/runs.db").list_runs()[0].id
    _cli("run", "--resume", run_id, "--max-cost", "100", code=0)


def test_plan(project):
    assert "To detect a difference of 0.1" in _cli("plan").output
    assert "within 0.05" in _cli("plan", "--margin", "0.05").output
    _cli("run")
    assert "exact: To know" in _cli("plan", "--run", "last", "--margin", "0.1").output
    _cli("plan", "--run", "last", "--sd", "0.2", code=2)


def test_ordinary_mistakes_say_what_to_do(project):
    assert "run `judgeleague run` first" in _cli("report", "last", code=2).output
    assert "--detect must be above 0" in _cli("plan", "--detect", "2", code=2).output
    (project / "judgeleague.yaml").write_text(YAML.replace("[exact]", "[correctness]"))
    assert "missing a required argument: 'provider'" in _cli("run", code=2).output


def test_clean(project):
    for _ in range(3):
        _cli("run")
    folder = project / ".judgeleague"
    (folder / "cache").mkdir()
    (folder / "cache" / "a.json").write_text("{}")
    assert "3 run(s), 1 cached" in _cli("clean", input="n\n").output
    _cli("clean", "--cache-only", "--yes")
    assert not (folder / "cache").exists()
    _cli("clean", "--keep", "1", "--yes")
    assert len(Store(folder / "runs.db").list_runs()) == 1
    _cli("clean", "--yes")
    assert not folder.exists() and (project / "q.jsonl").exists()


def test_clean_does_not_follow_links(project):
    outside = project / "outside"
    outside.mkdir()
    (outside / "precious.txt").write_text("keep")
    _cli("run")
    link = project / ".judgeleague" / "link"
    if sys.platform == "win32":  # a junction needs no special rights
        subprocess.run(
            ["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=True, capture_output=True
        )
    else:
        link.symlink_to(outside, target_is_directory=True)
    assert "1 link(s) are left alone" in _cli("clean", "--yes").output
    assert (outside / "precious.txt").read_text() == "keep"


def test_version_and_light_import():
    assert _cli("--version").output.startswith("judgeleague ")
    code = "import sys, judgeleague.cli, judgeleague.integrations.pytest_plugin as p; "
    code += "print([m for m in ('numpy', 'httpx', 'pydantic', 'yaml') if m in sys.modules])"
    found = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert found.stdout.strip() == "[]", found.stdout + found.stderr
