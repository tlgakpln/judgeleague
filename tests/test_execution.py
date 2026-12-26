"""Tests for interruption, resume, the cost limit and eval.lock."""

import json
import warnings
from pathlib import Path

import pytest

from judgeleague import (
    BudgetExceededError,
    ExactMatch,
    Rubric,
    Store,
    TestCase,
    evaluate,
    trust_report,
)

pytestmark = pytest.mark.usefixtures("in_tmp")


class App:
    """Echoes the case id, optionally with a cost; can be interrupted at one case."""

    def __init__(self, stop_at=None, cost=None):
        self.stop_at, self.cost, self.asked = stop_at, cost, []
        self.priced = cost is not None

    async def __call__(self, case):
        if case.id == self.stop_at:
            raise KeyboardInterrupt
        self.asked.append(case.id)
        return {"output": case.id, "cost_usd": self.cost}


def test_an_interrupted_run_is_resumed_with_only_the_missing_calls(cases, fake_judge):
    metrics = [ExactMatch(), Rubric("good", fake_judge())]
    with pytest.raises(KeyboardInterrupt), pytest.warns(UserWarning, match="resume="):
        evaluate(cases, App(stop_at="c2"), metrics, concurrency=1)
    store = Store()
    (summary,) = store.list_runs()
    assert (summary.complete, summary.n_samples, summary.n_scores) == (False, 2, 4)
    partial = store.get_run(summary.id)
    assert not partial.complete and partial.judge_calls == 2
    assert not Path("eval.lock").exists()

    app = App()
    run = evaluate(cases, app, metrics, resume=summary.id)
    assert app.asked == ["c2", "c3"]
    assert run.id == summary.id and run.complete and run.judge_calls == 4
    assert [s.id for s in run.samples] == ["c0:0", "c1:0", "c2:0", "c3:0"]
    assert store.get_run(run.id) == run
    assert run.lock["judges"]["rubric"]["models"] == ["judge-1"]

    again = App()
    assert evaluate(cases, again, metrics, resume=run.id) == run and again.asked == []


def test_resume_refuses_another_configuration(cases, fake_judge):
    run = evaluate(cases, App(), [ExactMatch()])
    with pytest.raises(ValueError, match="number of cases changed from 4 to 3"):
        evaluate(cases[:3], App(), [ExactMatch()], resume=run.id)
    with pytest.raises(ValueError, match="repeats changed.*'rubric' is new"):
        evaluate(cases, App(), [ExactMatch(), Rubric("x", fake_judge())], resume=run.id, repeats=2)
    with pytest.raises(ValueError, match="no run 'nope'"):
        evaluate(cases, App(), [ExactMatch()], resume="nope")
    with pytest.raises(ValueError, match="needs a store"):
        evaluate(cases, App(), [ExactMatch()], resume=run.id, store=None)


def test_cost_limit_stops_new_work_and_resume_finishes(cases, fake_judge):
    metrics = [Rubric("good", fake_judge(cost=0.5))]
    app = App(cost=0.25)
    with pytest.raises(BudgetExceededError, match="resume=") as caught:
        evaluate(cases, app, metrics, max_cost_usd=1.0, concurrency=1)
    error = caught.value
    assert app.asked == ["c0", "c1"] and error.spent == 1.5
    assert not error.run.complete and len(error.run.samples) == 2
    assert not Store().get_run(error.run_id).complete

    app = App(cost=0.25)
    with pytest.raises(BudgetExceededError):
        evaluate(cases, app, metrics, max_cost_usd=1.0, resume=error.run_id)
    assert app.asked == []

    run = evaluate(cases, app, metrics, max_cost_usd=10, resume=error.run_id)
    assert app.asked == ["c2", "c3"] and run.complete


def test_reaching_the_limit_with_the_last_call_is_not_an_error(cases):
    assert evaluate(cases, App(cost=0.25), [ExactMatch()], max_cost_usd=1, concurrency=1).complete


def test_a_cost_limit_without_prices_fails_before_anything_runs(cases, fake_judge):
    app, judge = App(), fake_judge()
    judge._price = None  # as on a provider created without price=
    with pytest.raises(ValueError, match="price for judge fake:judge-1"):
        evaluate(cases, app, [Rubric("good", judge)], max_cost_usd=1)
    with pytest.raises(ValueError, match="no price is known"):
        evaluate(cases, app, [ExactMatch()], max_cost_usd=1)
    assert app.asked == [] and judge.calls == []


def _lock():
    with open("eval.lock", encoding="utf-8") as file:
        return json.load(file)


def test_lock_is_written_once_then_warns_and_updates_only_on_request(cases, fake_judge):
    judge = fake_judge()
    judge.base_url = "https://user:pass@host.test/v1?key=abc"
    evaluate(cases, App(), [ExactMatch(), Rubric("good", judge)])
    first = open("eval.lock", "rb").read()
    assert _lock()["judges"]["rubric"] == {
        "base_url": "https://host.test/v1",
        "fingerprints": [],
        "models": ["judge-1"],
        "provider": "fake:judge-1",
    }
    assert b"pass@" not in first and b"abc" not in first and b"question" not in first

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = evaluate(cases, App(), [ExactMatch(), Rubric("good", judge)])
    assert same.drift_warnings == [] and open("eval.lock", "rb").read() == first
    assert trust_report(same)[0].drift_warnings == []

    judge.returned = "judge-2"
    with pytest.warns(UserWarning) as caught:
        changed = evaluate(cases, App(), [ExactMatch(), Rubric("better", judge)])
    assert len(caught) == 1 and open("eval.lock", "rb").read() == first
    assert changed.drift_warnings == [
        "metric 'rubric': option 'criteria' changed",
        "metric 'rubric': the judge API now returns model 'judge-2', not 'judge-1'",
    ]
    assert trust_report(changed)[0].drift_warnings == changed.drift_warnings
    assert changed.lock["judges"]["rubric"]["models"] == ["judge-2"]

    with pytest.warns(UserWarning, match="was updated"):
        evaluate(cases, App(), [ExactMatch(), Rubric("better", judge)], update_lock=True)
    assert _lock()["judges"]["rubric"]["models"] == ["judge-2"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        evaluate(cases, App(), [ExactMatch(), Rubric("better", judge)])


def test_another_dataset_is_reported_but_is_not_drift(cases):
    evaluate(cases, App(), [ExactMatch()])
    with pytest.warns(UserWarning, match="number of cases changed"):
        run = evaluate([*cases, TestCase(id="more", input="more")], App(), [ExactMatch()])
    assert run.drift_warnings == [] and run.complete


def test_without_a_lock_drift_is_not_checked(cases):
    run = evaluate(cases, App(), [ExactMatch()], lock=None)
    assert run.drift_warnings is None and run.lock["dataset"]["cases"] == 4
    assert trust_report(run)[0].drift_warnings is None


@pytest.mark.parametrize(
    "text, message",
    [("not json", "cannot read"), ('{"lock_version": 99}', "newer judgeleague"), ("[]", "cannot")],
)
def test_an_unusable_lock_is_an_error(cases, text, message):
    with open("eval.lock", "w", encoding="utf-8") as file:
        file.write(text)
    app = App()
    with pytest.raises(ValueError, match=message):
        evaluate(cases, app, [ExactMatch()])
    assert app.asked == []
    evaluate(cases, app, [ExactMatch()], update_lock=True)
    assert _lock()["lock_version"] == 1
