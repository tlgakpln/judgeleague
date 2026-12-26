"""Tests of rejudge(): stored outputs are scored again and the app is never called."""

import pytest

from judgeleague import (
    BaseMetric,
    ExactMatch,
    MetricResult,
    Store,
    TestCase,
    ToolCall,
    ToolCorrectness,
    evaluate,
    load_baseline,
    load_results,
    rejudge,
    save_baseline,
)


class Seen(BaseMetric):
    """Scores 1 and remembers the samples it was given."""

    kind = "seen"

    def __init__(self):
        super().__init__("seen")
        self.samples = []

    async def _evaluate(self, case, sample, repeat):
        self.samples.append(sample)
        return MetricResult(value=1)


def imported(tmp_path):
    path = tmp_path / "r.csv"
    path.write_text(
        "id,input,output,expected,contexts,latency_ms,error,s\n"
        "a,q,x,x,c,7,,0\n"
        "a,q,y,x,c,8,,0\n"
        "b,q2,z,z,,9,boom,0\n",
        encoding="utf-8",
    )
    return load_results(path, scores=["s"])[0]


def test_samples_stay_as_they_were(tmp_path):
    run = imported(tmp_path)
    metric = Seen()

    result = rejudge(run, [metric, ExactMatch()], store=tmp_path / "runs.db")

    assert result.samples == run.samples
    assert result.id != run.id and result.lock["rejudged_from"] == run.id
    assert [s.output for s in metric.samples] == ["x", "y"]  # not the failed one
    assert metric.samples[0].retrieved_contexts == ["c"]
    values = {(s.sample_id, s.metric): s.value for s in result.scores}
    assert values == {
        ("a:0", "seen"): 1,
        ("a:0", "exact"): 1,
        ("a:1", "seen"): 1,
        ("a:1", "exact"): 0,
        ("b:0", "seen"): None,
        ("b:0", "exact"): None,
    }
    assert Store(tmp_path / "runs.db").get_run(result.id).scores == result.scores


def test_missing_steps_are_invalid_and_own_runs_work(tmp_path):
    run = evaluate([_case()], lambda c: "x", [ExactMatch()], store=None, lock=None)

    result = rejudge(run, [ToolCorrectness()])

    assert result.scores[0].status == "invalid" and "step" in result.scores[0].reason.lower()
    assert result.samples == run.samples


def _case():
    return TestCase(id="a", input="q", expected="x", expected_tools=[ToolCall(name="f")])


def test_nothing_to_score(tmp_path):
    run = evaluate([_case()], lambda c: "x", [ExactMatch()], store=None, lock=None)
    baseline = save_baseline(run, tmp_path / "b.json")
    with pytest.raises(ValueError, match="baseline"):
        rejudge(load_baseline(baseline), [ExactMatch()])
    with pytest.raises(ValueError, match="no stored"):
        rejudge(run.model_copy(update={"samples": [], "scores": []}), [ExactMatch()])
    path = tmp_path / "r.csv"
    path.write_text("input,s\nq,1\n")
    with pytest.raises(ValueError, match="no output"):
        rejudge(load_results(path)[0], [ExactMatch()])
