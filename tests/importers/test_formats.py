"""The importers on files that Ragas and DeepEval themselves wrote (see the file names)."""

from pathlib import Path

import pytest

from judgeleague import ToolCorrectness, compare, load_results, rejudge

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "importers"


@pytest.mark.parametrize("suffix", ["csv", "jsonl"])
def test_ragas_evaluate(suffix):
    run, _ = load_results(FIXTURES / f"ragas-0.4.4-evaluate.{suffix}")

    assert run.lock["import"]["format"] == "ragas"
    assert run.lock["import"]["scores"] == ["exact_match", "string_present", "brevity"]
    assert run.samples[0].retrieved_contexts == ["2 + 2 = 4", "Arithmetic."]
    assert run.cases[0].contexts == ["ground truth"] and run.cases[0].expected == "4"
    assert run.samples[2].output == "Evet.\nİkinci satır."
    values = [s.value for s in run.scores if s.metric == "brevity"]
    assert values == [0.97, 0.3, None]


def test_ragas_experiment_pairs_with_evaluate_although_rows_are_shuffled():
    first, _ = load_results(FIXTURES / "ragas-0.4.4-evaluate.csv", scores=["exact_match"])
    second, _ = load_results(FIXTURES / "ragas-0.4.4-experiment.csv")

    result = compare(first, second)

    assert result.metrics[0].n == 3 and result.metrics[0].difference == 0


def test_deepeval():
    run, _ = load_results(FIXTURES / "deepeval-4.3.7-test_run.json")

    assert run.lock["import"]["format"] == "deepeval"
    assert run.lock["import"]["scores"] == ["Exact Match", "Pattern Match", "Length", "Judged"]
    judges = {s.metric: s.judge_id for s in run.scores}
    assert judges["Judged"] == "fake-local-judge" and judges["Length"] == "unknown"
    assert [s.value for s in run.scores if s.metric == "Length"] == [0.97, 0.3, None]
    first, case = run.samples[0], run.cases[0]
    assert first.retrieved_contexts == ["2 + 2 = 4", "Arithmetic."]
    assert first.tool_calls[0].arguments == {"a": 2, "b": 2} and first.tool_calls[0].result == 4
    assert case.expected_tools[0].name == "calculator" and case.contexts == ["ground truth"]
    assert first.latency_ms == 1500 and first.cost_usd == 0.001
    assert case.metadata == {"topic": "math", "tags": ["smoke"]}
    assert rejudge(run, [ToolCorrectness()]).scores[0].value == 1


def test_deepeval_has_fixed_names():
    path = FIXTURES / "deepeval-4.3.7-test_run.json"

    with pytest.raises(ValueError, match="no column mapping"):
        load_results(path, columns={"input": "input"})
    with pytest.raises(ValueError, match="no column 'nope'"):
        load_results(path, scores=["nope"])
