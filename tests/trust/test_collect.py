"""Tests for arranging scores by case and for per-case pass rates."""

from judgeleague.core.types import Run, Sample, Score
from judgeleague.trust.collect import collect_scores, pass_rates


def _run(values):
    """values: {case_id: [[metric repeat values] per sample]}; None is an invalid score."""
    samples, scores = [], []
    for case_id, runs in values.items():
        for index, repeats in enumerate(runs):
            sample = Sample(test_case_id=case_id, run_idx=index)
            samples.append(sample)
            for repeat, value in enumerate(repeats):
                status = "invalid" if value is None else "ok"
                scores.append(
                    Score(
                        value=value,
                        status=status,
                        sample_id=sample.id,
                        metric="m",
                        repeat=repeat,
                    )
                )
    return Run(id="r", config_hash="c", samples=samples, scores=scores)


def test_repeats_are_averaged_inside_a_sample_and_gaps_stay_visible():
    case = collect_scores(_run({"a": [[1, 0], [1], [None, None]]}))["m"]["a"]
    assert case.values == [0.5, 1.0]
    assert case.slots == [1, 0, 1, None, None, None]
    assert case.filled(0.0) == [0.5, 0.5, 0.0]


def test_eight_of_ten_runs():
    run = _run({"a": [[1]] * 8 + [[0], [None]]})
    (default,) = pass_rates(run)
    assert (default.passed, default.runs, default.invalid, default.rate) == (8, 10, 1, 0.8)
    assert not default.ok
    assert pass_rates(run, min_pass_rate=0.8)[0].ok
    assert not pass_rates(run, min_pass_rate={"m": 0.9})[0].ok


def test_pass_threshold_per_metric():
    run = _run({"a": [[0.6]]})
    assert pass_rates(run)[0].passed == 1
    assert pass_rates(run, pass_threshold={"m": 0.7})[0].passed == 0
