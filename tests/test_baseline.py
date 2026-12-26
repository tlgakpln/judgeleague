"""Tests of baseline files and run references."""

import json

import pytest

from judgeleague.baseline import comparable, load_baseline, resolve_run, save_baseline
from judgeleague.comparison import compare
from judgeleague.core.types import TestCase
from judgeleague.metrics.reference import ExactMatch
from judgeleague.pipeline import evaluate
from judgeleague.store import Store


def _run(cases, name=None, wrong=()):
    def app(case):
        return "no" if case.id in wrong else f"SECRET-ANSWER {case.id}"

    return evaluate(
        cases, app, [ExactMatch()], repeats=2, name=name, store="runs/r.db", lock="eval.lock"
    )


@pytest.fixture
def cases():
    return [
        TestCase(id=f"c{i}", input=f"SECRET-INPUT {i}", expected=f"SECRET-ANSWER c{i}")
        for i in range(8)
    ]


def test_round_trip_keeps_no_raw_data(in_tmp, cases):
    run = _run(cases)
    path = save_baseline(run)
    assert "SECRET" not in path.read_text(encoding="utf-8")
    loaded = load_baseline(path)
    assert loaded.id == run.id and len(loaded.scores) == len(run.scores)
    before, after = comparable(loaded, run)
    result = compare(before, after)
    assert result.warnings == [] and result.metrics[0].difference == 0


def test_changed_input_and_regression_are_seen(in_tmp, cases):
    path = save_baseline(_run(cases))
    cases[0] = cases[0].model_copy(update={"input": "another question"})
    with pytest.warns(UserWarning):
        worse = _run(cases, wrong={c.id for c in cases})
    result = compare(load_baseline(path), worse)
    assert result.metrics[0].verdict == "worse"
    assert any("different input or expected: c0" in w for w in result.warnings)


def test_bad_files(in_tmp, cases):
    other = in_tmp / "other.json"
    other.write_text("{}")
    with pytest.raises(ValueError, match="not a judgeleague baseline"):
        save_baseline(_run(cases), other)
    assert other.read_text() == "{}"
    path = save_baseline(_run(cases))
    data = json.loads(path.read_text()) | {"version": 99}
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="unknown baseline version 99"):
        load_baseline(path)


def test_references(in_tmp, cases):
    first, second = _run(cases, name="main"), _run(cases, name="main")
    third = _run(cases)

    def found(ref):
        return resolve_run(ref, "runs/r.db").id

    assert found("last") == third.id and found("last~1") == second.id
    assert found("main") == second.id and found(first.id) == first.id
    assert found(first.id[:-1]) == first.id
    save_baseline(first, "base.json")
    assert found("base.json") == first.id
    with pytest.raises(ValueError, match="matches several"):
        found(first.id[:4])
    with pytest.raises(ValueError, match="there is no run"):
        found("nothing")


def test_store_hides_its_own_folder_only(tmp_path):
    Store(tmp_path / ".judgeleague" / "runs.db")
    Store(tmp_path / "mine" / "runs.db")
    assert (tmp_path / ".judgeleague" / ".gitignore").read_text() == "*\n"
    assert not (tmp_path / "mine" / ".gitignore").exists()
