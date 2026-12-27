"""Tests for the canary: fixed items that show a silently changed judge."""

import json
import warnings

import pytest

from judgeleague import Rubric, evaluate

pytestmark = pytest.mark.usefixtures("in_tmp")
# The wrong answers among the canary items, so that the fake judge gets them right.
WRONG = ("Kyoto", "helium", "9 days", "in the west")


def _run(cases, judge, **options):
    return evaluate(cases, lambda case: case.id, [Rubric("good", judge)], **options)


def _verdicts():
    with open("eval.lock", encoding="utf-8") as file:
        return json.load(file)["canary"]["fake:judge-1"]["verdicts"]


def test_verdicts_are_locked_counted_and_compared(cases, fake_judge):
    judge = fake_judge(fails=WRONG)
    run = _run(cases, judge, canary=True)
    assert _verdicts() == ["pass", "fail"] * 4
    assert (run.judge_calls, run.judge_cost_usd) == (12, 6.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _run(cases, judge, canary=True).drift_warnings == []
    # A repeat number never seen before is what keeps a cache from answering.
    repeats = [repeat for _, repeat, _ in judge.calls if repeat > 0]
    assert len(set(repeats)) == 16

    judge.fails = (*WRONG, "Paris")  # one verdict differs: chance
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(cases, judge, canary=True)

    judge.fails = ()
    with pytest.warns(UserWarning, match=r"verdict on 4 of 8 fixed items \(items 2, 4, 6, 8\)"):
        run = _run(cases, judge, canary=True)
    assert len(run.drift_warnings) == 1 and _verdicts() == ["pass", "fail"] * 4


def test_off_by_default_and_a_lock_without_verdicts_says_so(cases, fake_judge):
    judge = fake_judge()
    assert _run(cases, judge).judge_calls == 4
    with pytest.warns(UserWarning, match="no verdicts for judge fake:judge-1"):
        run = _run(cases, judge, canary=True)
    assert run.drift_warnings == []
