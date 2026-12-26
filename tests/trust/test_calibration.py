"""calibrate(): choosing a judge on one half of the labels, measuring it on the other."""

import json

import pytest

from judgeleague.core.types import Run, Sample, TestCase
from judgeleague.execution import BudgetExceededError
from judgeleague.metrics.rubric import Rubric
from judgeleague.render import to_json, to_text
from judgeleague.trust.calibration import calibrate, split_cases


def _run(n=80):
    cases = [TestCase(id=f"q{i}", input=f"question {i}") for i in range(n)]
    outputs = ["BAD WRONG" if i % 4 == 0 else "WRONG" if i % 4 == 1 else "fine" for i in range(n)]
    samples = [Sample(test_case_id=c.id, output=o) for c, o in zip(cases, outputs, strict=True)]
    return Run(id="r", config_hash="c", cases=cases, samples=samples)


def _labels(run):
    return {s.test_case_id: int("WRONG" not in s.output) for s in run.samples}


def _judge(fake_judge, name, *fails):
    return Rubric("It is right.", provider=fake_judge(name, fails=fails))


def test_the_halves_are_stratified_and_seeded():
    strata = {f"c{i}": int(i < 30) for i in range(100)}
    first, second = split_cases(strata, 3)

    assert (len(first), len(second), first & second) == (50, 50, set())
    assert sum(strata[c] for c in first) == 15
    assert split_cases(strata, 3) == (first, second) != split_cases(strata, 4)


def test_the_better_judge_is_chosen_and_measured_apart(fake_judge):
    run = _run()
    judges = {"loose": _judge(fake_judge, "loose", "BAD"),
              "strict": _judge(fake_judge, "strict", "WRONG")}  # fmt: skip

    result = calibrate(run, _labels(run), judges)

    assert (result.winner, result.runner_up, result.clear) == ("strict", "loose", True)
    assert (result.n_selection, result.n_measurement) == (40, 40)
    strict, loose = result.judges[1], result.judges[0]
    assert (strict.kappa, strict.tpr, strict.tnr, strict.n_measured) == (1, 1, 1, 40)
    assert loose.kappa is None and loose.selection_kappa < strict.selection_kappa
    assert 0.1 < result.difference < 0.4 and result.difference_low > 0
    assert (result.judge_calls, result.cost_usd) == (160, 80.0)
    text = " ".join(to_text(result).split())
    assert "Chosen judge: strict" in text and "did not pick it" in text
    assert json.loads(to_json(result))["kind"] == "calibration"


def test_equal_judges_give_no_clear_winner(fake_judge):
    run = _run()
    judges = {name: _judge(fake_judge, name, "WRONG") for name in ("a", "b")}

    result = calibrate(run, _labels(run), judges)

    assert result.winner == "a" and result.clear is False
    assert "No clear winner" in to_text(result)


def test_too_few_labels_choose_nothing(fake_judge):
    run = _run(30)
    judges = {"loose": _judge(fake_judge, "loose", "BAD"),
              "strict": _judge(fake_judge, "strict", "WRONG")}  # fmt: skip

    result = calibrate(run, _labels(run), judges)

    assert result.winner is None and result.n_selection is None
    assert [t.n_measured for t in result.judges] == [30, 30]
    assert "needs 40" in result.warnings[0] and "NO JUDGE CHOSEN" in to_text(result)


def test_only_labelled_outputs_are_scored_and_the_cost_limit_holds(fake_judge):
    run = _run()
    provider = fake_judge("one", fails=("WRONG",))
    labels = dict(list(_labels(run).items())[:25])

    result = calibrate(run, labels, {"one": Rubric("It is right.", provider=provider)})

    assert len(provider.calls) == 25 and result.winner == "one"
    assert "nothing to choose" in to_text(result)
    judges = {"a": _judge(fake_judge, "a", "BAD"), "b": _judge(fake_judge, "b", "WRONG")}
    with pytest.raises(BudgetExceededError):
        calibrate(run, _labels(run), judges, max_cost_usd=50, concurrency=1)


def test_unknown_labels_cost_nothing(fake_judge):
    provider = fake_judge("one")
    with pytest.raises(ValueError, match="unknown case or sample ids"):
        calibrate(_run(), {"nope": 1}, {"one": Rubric("c", provider=provider)})
    assert not provider.calls
