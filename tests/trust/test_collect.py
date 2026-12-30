"""Tests for arranging scores by case and for per-case pass rates."""

import numpy as np
import pytest

from judgeleague.comparison import compare
from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.html_report import case_data
from judgeleague.render import to_text
from judgeleague.trust.collect import collect_scores, pass_rates, unmeasured
from judgeleague.trust.report import trust_report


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


def _of_kind(kind, values, **fields):
    lock = {"metrics": {"m": {"kind": kind}}} if kind else {}
    return _run(values).model_copy(update={"lock": lock, **fields})


@pytest.mark.parametrize(
    ("kind", "passes_at"),
    [
        ("faithfulness", 1.0),
        ("image_faithfulness", 1.0),
        ("audio_faithfulness", 1.0),
        ("context_recall", 0.5),
        (None, 0.5),  # imported scores
    ],
)
def test_the_default_threshold_follows_the_kind_not_the_name(kind, passes_at):
    run = _of_kind(kind, {"a": [[0.9]], "b": [[1.0]]})
    rates = {r.case_id: r for r in pass_rates(run)}
    assert rates["a"].ok == (passes_at < 0.9)
    assert rates["b"].ok
    assert rates["a"].threshold == passes_at


def test_an_imported_metric_named_faithfulness_keeps_the_general_default():
    run = _of_kind(None, {"a": [[0.9]]})
    scores = [s.model_copy(update={"metric": "faithfulness"}) for s in run.scores]
    assert pass_rates(run.model_copy(update={"scores": scores}))[0].ok


def test_a_given_threshold_beats_the_default_of_the_kind():
    run = _of_kind("faithfulness", {"a": [[0.9]]})
    assert not pass_rates(run)[0].ok
    assert not pass_rates(run, pass_threshold={})[0].ok
    assert pass_rates(run, pass_threshold=0.5)[0].ok
    assert pass_rates(run, pass_threshold={"m": 0.5})[0].ok


@pytest.mark.parametrize("bad", [1.5, -0.1, {"m": 2}, {"m": None}])
def test_a_threshold_outside_the_scale_is_refused(bad):
    run = _of_kind("faithfulness", {"a": [[0.9]]})
    for use in (pass_rates, trust_report):
        with pytest.raises(ValueError, match="from 0 to 1"):
            use(run, pass_threshold=bad)


def test_numpy_numbers_are_numbers():
    run = _of_kind("faithfulness", {"a": [[0.1]]})
    assert pass_rates(run, pass_threshold=np.float32(0))[0].ok


def test_all_repeats_must_agree_at_a_threshold_of_one():
    assert not pass_rates(_of_kind("faithfulness", {"a": [[1, 1, 0.9]]}))[0].ok


def test_reports_name_the_threshold_they_used():
    run = _of_kind("faithfulness", {"a": [[0.9]], "b": [[1.0]]})
    (report,) = trust_report(run, critical=["m"])
    assert (report.threshold, report.violating_cases) == (1.0, ["a"])
    assert "a score passes at 1" in to_text([report])
    (usual,) = trust_report(run, pass_threshold=0.5)
    assert "a score passes at" not in to_text([usual])


@pytest.mark.parametrize("kinds", [("faithfulness", None), (None, "faithfulness")])
def test_a_comparison_and_its_case_list_use_one_threshold(kinds):
    old = _of_kind(kinds[0], {"a": [[1.0]]}, id="old")
    new = _of_kind(kinds[1], {"a": [[0.9]]}, id="new")
    result = compare(old, new)
    assert result.metrics[0].threshold == 1.0
    assert result.metrics[0].regressed[0].passed_after == 0
    (case,) = case_data(new, old, result, None, False)
    assert "failed" in case["f"]


def _run_of(n, values, **fields):
    """n cases; values gives the score of the first samples, the rest were never run."""
    return Run(
        id="r",
        config_hash="c",
        cases=[TestCase(id=f"c{i}", input="q") for i in range(n)],
        samples=[Sample(test_case_id=f"c{i}") for i in range(len(values))],
        scores=[
            Score(
                sample_id=f"c{i}:0",
                metric="m",
                value=value,
                status="invalid" if value is None else "ok",
            )
            for i, value in enumerate(values)
        ],
        **fields,
    )


def test_unmeasured_is_over_a_tenth_of_the_score_slots():
    assert unmeasured(_run_of(20, [None] * 2 + [1] * 18)) == {}
    assert unmeasured(_run_of(20, [None] * 3 + [1] * 17)) == {"m": 3}


def test_an_unfinished_run_counts_what_it_never_ran():
    assert unmeasured(_run_of(20, [1] * 18, complete=False)) == {}
    assert unmeasured(_run_of(20, [1] * 17, complete=False)) == {"m": 3}


def test_a_trace_metric_owes_no_score_to_traces_it_never_scored():
    run = _run_of(20, [1] * 20, lock={"import": {"sparse": True}})
    run.scores = run.scores[:5]
    assert unmeasured(run) == {}
    assert unmeasured(_run_of(1, [], lock={"import": {"sparse": True}})) == {}
