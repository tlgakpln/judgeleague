"""Langfuse and Phoenix importers on records their own packages made (see the file names)."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from judgeleague import ExactMatch, ToolCorrectness, compare, load_results, rejudge, trust_report
from judgeleague.baseline import load_baseline, save_baseline
from judgeleague.cli import app
from judgeleague.trust.collect import pass_rates

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures" / "importers"
PHOENIX = FIXTURES / "phoenix-23.3.0-dataframes.jsonl"
LANGFUSE = FIXTURES / "langfuse-5.3.0-pages.jsonl"
runner = CliRunner()


def mapped(run):
    """What the mapping promises, the same for both tools."""
    first, second, third = run.samples
    assert first.output == "4" and first.retrieved_contexts == ["2 + 2 = 4", "Arithmetic."]
    (call,) = first.tool_calls
    assert (call.name, call.arguments) == ("calculator", {"a": 2, "b": 2})
    assert second.output == "Ankara,\nsanırım." and second.steps is None
    assert second.retrieved_contexts is None
    assert third.output == "" and "model timed out" in third.error
    assert run.cases[0].input == "What is 2 + 2?"
    assert first.metadata["topic"] == "math" and first.metadata["trace_id"]


def values(run, metric):
    return [s.value for s in run.scores if s.metric == metric]


@pytest.mark.parametrize("path", [PHOENIX, LANGFUSE, FIXTURES / "langfuse-5.3.0-records.json"])
def test_recognised_and_mapped(path):
    run, _ = load_results(path)

    assert run.lock["import"]["format"] == path.name.split("-")[0]
    mapped(run)


def test_phoenix_annotations():
    run, labels = load_results(PHOENIX)

    assert run.lock["import"]["judges"] == {"exact_match": None, "helpfulness": "phoenix-llm"}
    assert values(run, "helpfulness") == [0.8, 0.2] and values(run, "exact_match") == [1, 0]
    assert labels == {"helpfulness": dict(zip([s.id for s in run.samples], [1, 0], strict=False))}
    assert any("without an automated score" in n for n in run.lock["import"]["notes"])
    assert run.samples[0].cost_usd == 0.002 and run.samples[0].latency_ms > 0
    reports = {r.metric: r for r in trust_report(run, labels)}
    assert reports["helpfulness"].n_labels == 2


@pytest.mark.parametrize("name", ["phoenix-23.3.0-spans.csv", "phoenix-23.3.0-get_spans.json"])
def test_phoenix_spans_alone(name):
    run, labels = load_results(FIXTURES / name)

    mapped(run)
    assert run.scores == [] and labels == {}
    assert any("--rejudge" in n for n in run.lock["import"]["notes"])


def test_langfuse_scores():
    run, labels = load_results(LANGFUSE)

    assert run.lock["import"]["judges"] == {"correctness": "langfuse-eval", "tone": "unknown"}
    assert values(run, "correctness") == [0.9, 0.7] and values(run, "tone") == [1]
    assert list(labels["correctness"].values()) == [1, 0]
    assert run.samples[0].cost_usd == 0.001 and run.samples[0].latency_ms == 1500
    notes = " ".join(run.lock["import"]["notes"])
    assert "text or correction" in notes and "fields=subject" in notes and "API" in notes


@pytest.mark.parametrize("path", [PHOENIX, LANGFUSE])
def test_traces_can_be_scored_again_and_compared(path):
    run, _ = load_results(path, scores=[])

    again = rejudge(run, [ToolCorrectness(), ExactMatch(name="correctness")])

    assert again.samples == run.samples
    other, _ = load_results(path)
    assert compare(other, other).metrics[0].difference == 0


@pytest.mark.parametrize("path", [PHOENIX, LANGFUSE])
def test_audit(path):
    done = runner.invoke(app, ["audit", str(path)])

    assert done.exit_code in (0, 3), done.output
    assert f"(format {path.name.split('-')[0]})" in done.output
    assert "human labels of" in done.output and "95% interval" in done.output


def test_audit_rejudge_keeps_only_labels_of_the_new_metrics(tmp_path):
    config = tmp_path / "judgeleague.yaml"
    config.write_text(
        "dataset: unused.jsonl\napp: a:b\nmetrics: [{kind: exact, name: correctness}]\n", "utf-8"
    )

    done = runner.invoke(app, ["audit", str(PHOENIX), "--rejudge", "--config", str(config)])

    assert done.exit_code in (0, 3), done.output
    assert "correctness" in done.output and "unknown metrics" not in done.output


def span(number, trace, parent=None, **attributes):
    return {
        "name": f"s{number}",
        "span_kind": attributes.pop("kind", "CHAIN"),
        "context": {"trace_id": trace, "span_id": f"{trace}-{number}"},
        "parent_id": parent,
        "start_time": f"2026-12-26T12:00:0{number}+00:00",
        "attributes": attributes,
    }


def test_missing_parts_are_said(tmp_path):
    path = tmp_path / "spans.json"
    spans = [
        span(1, "a", parent="gone", **{"input.value": "q"}),
        span(2, "b"),
        {"something": "else"},
        {"span_id": "nowhere", "annotator_kind": "LLM", "name": "x", "result": {"score": 1}},
        {"span_id": "a-1", "annotator_kind": "LLM", "name": "y", "result": {"label": "great"}},
    ]
    path.write_text(json.dumps({"data": spans}), "utf-8")

    run, _ = load_results(path)

    notes = " ".join(run.lock["import"]["notes"])
    for part in ("no root span", "no input", "neither spans", "no trace in the file", "'y' has no"):
        assert part in notes
    assert len(run.samples) == 1 and run.samples[0].output == "" and run.scores == []


def test_root_annotation_wins_over_a_child(tmp_path):
    path = tmp_path / "spans.json"
    note = {"annotator_kind": "CODE", "name": "ok"}
    records = [
        span(1, "a", **{"input.value": "q"}),
        span(2, "a", parent="a-1"),
        note | {"span_id": "a-1", "result": {"score": 1}},
        note | {"span_id": "a-2", "result": {"score": 0}},
    ]
    path.write_text(json.dumps(records), "utf-8")

    run, _ = load_results(path)

    assert values(run, "ok") == [1]


@pytest.mark.parametrize(
    "name, text, options, problem",
    [
        ("a.json", "[]", {"format": "phoenix"}, "no Phoenix spans"),
        ("a.json", "[]", {"format": "langfuse"}, "no Langfuse observations"),
        ("a.json", '{"name": {"0": "x"}}', {"format": "phoenix"}, "a table by columns"),
        ("a.json", "[]", {"format": "phoenix", "columns": {"a": "input"}}, "no column mapping"),
        (
            "a.json",
            '[{"type": "SPAN", "traceId": "t", "id": "o", "startTime": null, "projectId": "p"}]',
            {},
            "fields=core,basic,io",
        ),
    ],
)
def test_refused(tmp_path, name, text, options, problem):
    path = tmp_path / name
    path.write_text(text, "utf-8")

    with pytest.raises(ValueError, match=problem):
        load_results(path, **options)


def test_a_plain_results_file_with_trace_columns_is_not_taken_for_traces(tmp_path):
    path = tmp_path / "a.jsonl"
    row = {"id": "1", "type": "qa", "trace_id": "t", "start_time": "x", "acc": 1}
    path.write_text(json.dumps(row), "utf-8")

    run, _ = load_results(path, scores=["acc"])

    assert run.lock["import"]["format"] == "files"


def mark(trace, name, **result):
    return {"span_id": f"{trace}-1", "annotator_kind": "LLM", "name": name, "result": result}


def traces_file(tmp_path, marks, name="spans.json"):
    path = tmp_path / name
    spans = [span(1, t, **{"input.value": f"question {t}", "output.value": "a"}) for t in "abc"]
    path.write_text(json.dumps({"data": spans + marks}), "utf-8")
    return path


def test_a_trace_never_scored_is_coverage_not_failure(tmp_path):
    path = traces_file(tmp_path, [mark("a", "x", score=1), mark("b", "x", score=0)])
    run, _ = load_results(path)

    (report,) = trust_report(run, critical=["x"])

    assert (report.n, report.n_samples, report.n_unscored, report.n_invalid) == (2, 2, 1, 0)
    text = " ".join(report.reasons)
    assert "scored on 2 of 3 traces; the interval speaks only for the scored ones" in text
    assert "could hide violations" in text and "never run" not in text
    assert [r.case_id for r in pass_rates(run)] == [s.test_case_id for s in run.samples[:2]]
    done = runner.invoke(app, ["audit", str(path)])
    assert done.exit_code == 0, done.output
    assert "scored on 2 of 3 traces" in " ".join(done.output.split())
    labels = {"x": {sample.id: 1 for sample in run.samples}}  # one of them on an unscored trace
    (labelled,) = trust_report(run, labels, critical=["x"])
    assert "the 1 unscored traces could hide violations too" in labelled.reasons
    assert "1 labelled item(s) have no valid score; left out of agreement" in labelled.reasons
    baseline = load_baseline(save_baseline(run, tmp_path / "baseline.json"))
    assert trust_report(baseline)[0].n_unscored == 1
    assert trust_report(baseline)[0].n_invalid == 0


def test_a_score_that_cannot_be_read_stays_invalid(tmp_path):
    path = traces_file(tmp_path, [mark("a", "y", score=1), mark("b", "y", label="great")])

    (report,) = trust_report(load_results(path)[0])

    assert (report.n_samples, report.n_unscored, report.n_invalid) == (2, 1, 1)
    done = runner.invoke(app, ["audit", str(path)])
    assert done.exit_code == 3, done.output


def test_compare_leaves_out_what_one_side_never_scored(tmp_path):
    old = load_results(traces_file(tmp_path, [mark(t, "x", score=1) for t in "abc"]))[0]
    marks = [mark("a", "x", score=1), mark("b", "x", score=1)]
    new = load_results(traces_file(tmp_path, marks, "new.json"))[0]

    result = compare(old, new)

    (item,) = result.metrics
    assert (item.n, item.invalid_candidate, item.unscored_candidate) == (2, 0, [])
    assert item.regressed == item.improved == [] and len(item.unchanged) == 2
    assert any("scored on 2 of 3 traces in the candidate" in w for w in result.warnings)


def test_scored_again_every_missing_score_counts(tmp_path):
    run, _ = load_results(traces_file(tmp_path, [mark("a", "x", score=1)]))

    again = rejudge(run, [ExactMatch(name="x")])

    (report,) = trust_report(again)
    assert (report.n_unscored, report.n_invalid) == (0, 3)  # no expected answer to match
