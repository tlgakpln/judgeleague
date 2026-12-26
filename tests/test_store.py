"""Tests for the SQLite store."""

import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest

from judgeleague.core.types import Run, Sample, Score, Step, TestCase, ToolCall
from judgeleague.store import Store


def _run(run_id="r1", day=1) -> Run:
    samples = [
        Sample(test_case_id="b", output="çıktı", steps=[Step.from_tool_call(ToolCall(name="t"))]),
        Sample(test_case_id="a", error="timeout"),
    ]
    scores = [
        Score(sample_id="b:0", metric="m", value=0.5),
        Score(sample_id="a:0", metric="m", status="invalid", reason="no output"),
    ]
    cases = [TestCase(id="b", input="soru", expected=["x"]), TestCase(id="a", input="y")]
    created = datetime(2026, 1, day, tzinfo=UTC)
    return Run(
        id=run_id, created_at=created, config_hash="c", lock={"model": "x"},
        cases=cases, samples=samples, scores=scores,
    )  # fmt: skip


def _sql(path, statement):
    with closing(sqlite3.connect(path)) as db, db:
        return db.execute(statement).fetchall()


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "nested" / "runs.db")


def test_round_trip_keeps_order_then_file_can_be_deleted(store):
    run = _run()
    store.save_run(run)
    assert store.get_run("r1") == run
    assert Store(store.path).get_run("r1") == run
    store.path.unlink()  # fails on Windows if a handle is still open


def test_list_newest_first_and_delete_cascades(store):
    store.save_run(_run("new", day=2))
    store.save_run(_run("old", day=1))
    summaries = store.list_runs()
    assert [s.id for s in summaries] == ["new", "old"]
    assert (summaries[0].n_samples, summaries[0].n_scores) == (2, 2)
    store.delete_run("new")
    store.delete_run("old")
    assert _sql(store.path, "SELECT * FROM cases") == []
    assert _sql(store.path, "SELECT * FROM samples") == []
    assert _sql(store.path, "SELECT * FROM scores") == []
    for call in (store.get_run, store.delete_run):
        with pytest.raises(KeyError):
            call("new")


def test_overwrite_must_be_explicit(store):
    store.save_run(_run())
    with pytest.raises(ValueError, match="already exists"):
        store.save_run(_run())
    changed = _run()
    changed.scores.pop()
    store.save_run(changed, overwrite=True)
    assert store.get_run("r1") == changed


@pytest.mark.parametrize("overwrite", [False, True])
def test_failed_save_changes_nothing(store, overwrite):
    if overwrite:
        store.save_run(_run())
    _sql(
        store.path,
        "CREATE TRIGGER boom BEFORE INSERT ON scores BEGIN SELECT RAISE(ABORT, 'boom'); END",
    )
    changed = _run()
    changed.name = "changed"
    with pytest.raises(sqlite3.IntegrityError, match="boom"):
        store.save_run(changed, overwrite=overwrite)
    assert [s.name for s in store.list_runs()] == ([None] if overwrite else [])
    assert len(_sql(store.path, "SELECT * FROM samples")) == (2 if overwrite else 0)


def test_mutated_run_is_revalidated(store):
    run = _run()
    run.samples.pop()
    with pytest.raises(ValueError, match="unknown sample"):
        store.save_run(run)


def test_newer_schema_is_refused(store):
    _sql(store.path, "PRAGMA user_version = 99")
    with pytest.raises(RuntimeError, match="newer"):
        Store(store.path)
    with pytest.raises(RuntimeError, match="newer"):
        store.list_runs()
    store.path.unlink()


def test_surrogates_added_after_creation_are_cleaned_on_save(store):
    run = _run()
    run.samples[0].output = "a\udcff"
    store.save_run(run)
    assert store.get_run("r1").samples[0].output == "a\ufffd"


def test_old_layout_is_reported(tmp_path):
    path = tmp_path / "old.db"
    _sql(path, "CREATE TABLE runs (id TEXT PRIMARY KEY)")
    _sql(path, "PRAGMA user_version = 1")
    with pytest.raises(RuntimeError, match="old or foreign database layout"):
        Store(path)
    path.unlink()


def test_results_are_added_one_by_one_and_an_unfinished_run_shows(store):
    run = _run()
    empty = run.model_copy(update={"samples": [], "scores": [], "complete": False})
    store.save_run(empty)
    empty.judge_calls, empty.drift_warnings = 2, ["x"]
    store.add_result(empty, 1, run.samples[1], run.scores[1:])
    store.add_result(empty, 0, run.samples[0], run.scores[:1])
    stored = store.get_run("r1")
    assert not stored.complete and not store.list_runs()[0].complete
    assert (stored.judge_calls, stored.drift_warnings) == (2, ["x"])
    assert stored.samples == run.samples and stored.scores == run.scores
    stored.complete = True
    store.update_run(stored)
    assert store.get_run("r1") == stored and store.list_runs()[0].complete
    with pytest.raises(KeyError):
        store.update_run(stored.model_copy(update={"id": "nope"}))


def test_a_layout_without_completeness_is_refused(tmp_path):
    path = tmp_path / "old.db"
    _sql(path, "CREATE TABLE runs (id TEXT PRIMARY KEY)")
    _sql(path, "PRAGMA user_version = 1")
    with pytest.raises(RuntimeError, match="old or foreign"):
        Store(path)
