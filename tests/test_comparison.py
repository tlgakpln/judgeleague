"""Tests for the paired comparison of two runs."""

import json

from judgeleague import ExactMatch, evaluate, load_results
from judgeleague.baseline import load_baseline, save_baseline
from judgeleague.comparison import compare
from judgeleague.core.dataset import load_dataset
from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.render import to_json, to_text


def _run(values, run_id="a", metric="m", judge=None, latency=None, cost=None, inputs=None):
    """One sample per case; None is an invalid score."""
    cases = [TestCase(id=f"c{i:02}", input=(inputs or {}).get(i, "q")) for i in range(len(values))]
    samples = [
        Sample(
            test_case_id=c.id,
            latency_ms=latency[i] if latency else None,
            cost_usd=cost[i] if cost else None,
        )
        for i, c in enumerate(cases)
    ]
    scores = [
        Score(
            value=v,
            status="invalid" if v is None else "ok",
            sample_id=s.id,
            metric=metric,
            judge_id=judge,
        )
        for s, v in zip(samples, values, strict=True)
    ]
    return Run(id=run_id, config_hash="c", cases=cases, samples=samples, scores=scores)


BASE = [1] * 36 + [0] * 4


def test_a_real_regression():
    (item,) = compare(_run(BASE), _run([1] * 24 + [0] * 16, "b")).metrics
    assert (item.verdict, item.n, item.required_n) == ("worse", 40, None)
    assert [c.case_id for c in item.regressed] == [f"c{i}" for i in range(24, 36)]
    assert (item.regressed[0].passed_before, item.regressed[0].passed_after) == (1, 0)
    assert len(item.unchanged) == 28 and not item.improved


def test_noise_is_inconclusive_with_a_sample_size():
    (item,) = compare(_run(BASE), _run([1] * 34 + [0] * 3 + [1] * 3, "b")).metrics
    assert (item.verdict, len(item.regressed), len(item.improved)) == ("inconclusive", 2, 3)
    assert item.low < 0 < item.high
    assert item.required_n > item.n


def test_holm_is_applied_across_metrics():
    def both(values, run_id):
        first, second = _run(values, run_id), _run(values, run_id, metric="other")
        return first.model_copy(update={"scores": first.scores + second.scores})

    result = compare(both(BASE, "a"), both([1] * 24 + [0] * 16, "b"))
    assert sorted(item.confidence for item in result.metrics) == [0.95, 0.975]
    assert all(item.p_adjusted == 2 * item.p_value for item in result.metrics)


def test_failures_dropped_from_the_candidate_are_not_an_improvement():
    before = _run([0] * 8 + [1] * 32)
    after = _run([1] * 20 + [None] * 20, "b")
    (item,) = compare(before, after).metrics
    assert item.verdict != "better"
    assert item.worse_if_invalid_failed
    assert (item.invalid_candidate, len(item.unscored_candidate), item.n) == (20, 20, 20)
    assert len(item.regressed) == 20 and item.regressed[0].invalid_after == 1


def test_mismatches_are_reported():
    before = _run([1, 1, 1], judge="x:y")
    after = _run([1, 1], "b", judge="x:z", inputs={1: "changed"})
    result = compare(before, after)
    assert result.only_baseline == ["c02"] and result.only_candidate == []
    assert any("different input" in w and "c01" in w for w in result.warnings)
    assert any("judge differs" in w for w in result.warnings)


def test_different_metric_sets():
    result = compare(_run([1, 1]), _run([1, 1], "b", metric="other"), critical=["m"])
    assert result.metrics == []
    assert (result.metrics_only_baseline, result.metrics_only_candidate) == (["m"], ["other"])
    assert any("critical metric m" in w for w in result.warnings)


def test_new_critical_violations():
    result = compare(_run([0, 1, 1]), _run([0, 0, 1], "b"), critical="m")
    (item,) = result.metrics
    assert (item.critical_violations, item.new_violations) == (["c00", "c01"], ["c01"])
    assert item.critical_checked == 3 and item.violation_rate_upper > 2 / 3
    assert to_text(result).startswith("BROKE: new violation")
    same = compare(_run([0, 1, 1]), _run([0, 1, 1], "b"), critical="m")
    assert to_text(same).startswith("CRITICAL: m is still violated in: c00")


def test_latency_and_cost():
    before = _run([1] * 10, latency=[100 + i for i in range(10)], cost=[0.001] * 10)
    after = _run([1] * 10, "b", latency=[200 + 2 * i for i in range(10)], cost=[0.001] * 10)
    result = compare(before, after, max_latency_ms=210, max_cost_usd=0.01)
    latency, cost = result.latency, result.cost
    assert latency.difference == 104.5  # mean of 100 + i for i in 0..9
    assert latency.low < 104.5 < latency.high and latency.verdict == "higher"
    assert (latency.over_limit, latency.exceeded, latency.max_observed) == (4, True, 218)
    assert (cost.difference, cost.low, cost.verdict, cost.exceeded) == (
        0.0,
        None,
        "inconclusive",
        False,
    )


def test_cases_paired_by_row_position_are_reported(tmp_path):
    def imported(name, scores):
        path = tmp_path / name
        path.write_text("episode,s\n" + "".join(f"e{i},{v}\n" for i, v in scores), "utf-8")
        return load_results(path, scores=["s"])[0]

    old = imported("old.csv", [(0, 1), (1, 0)])
    new = imported("new.csv", [(1, 0), (0, 1)])
    saved = load_baseline(save_baseline(old, tmp_path / "baseline.json"))

    for before in (old, saved):
        assert any("row position" in w for w in compare(before, new).warnings)
    assert not any("row position" in w for w in compare(_run([1]), _run([0], "b")).warnings)


def test_unmeasured_latency_and_no_common_cases():
    before, after = _run([1, 1]), _run([1, 1], "b")
    result = compare(before, after, max_latency_ms=1)
    assert (result.latency.n, result.latency.difference, result.latency.exceeded) == (0, None, None)
    other = Run(
        id="z",
        config_hash="c",
        samples=[Sample(test_case_id="zz")],
        scores=[Score(value=1, sample_id="zz:0", metric="m")],
    )
    (item,) = compare(before, other).metrics
    assert (item.verdict, item.n, item.difference, item.low) == ("inconclusive", 0, None, None)


def test_the_worst_regression_is_listed_first():
    result = compare(_run([1.0, 1.0, 1.0]), _run([0.8, 0.2, 0.95]))
    assert [c.case_id for c in result.metrics[0].regressed] == ["c01", "c00"]
    assert "c01 (1/1 -> 0/1), c00 (1.00 -> 0.80)" in to_text(result)


def test_an_id_made_from_the_content_is_shown_with_the_input(tmp_path):
    path = tmp_path / "cases.jsonl"
    long = "How long do I\nhave to \x1b[31m return an item that I bought last week?"
    rows = [{"input": long, "expected": "a"}, {"id": "mine", "input": "q", "expected": "a"}]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), "utf-8")
    cases = load_dataset(path)

    def run(answer):
        return evaluate(cases, lambda case: answer, [ExactMatch()], store=None, lock=None)

    old, new = run("a"), run("b")
    saved = load_baseline(save_baseline(old, tmp_path / "baseline.json"))

    for before in (old, saved):
        result = compare(before, new)
        text = to_text(result)
        assert f'{cases[0].id} "How long do I have to' in text and "\x1b" not in text
        assert "\u2026" in text and "bought last week" not in text  # cut after 40 characters
        assert 'mine "' not in text
        assert "input_start" not in to_json(result)
