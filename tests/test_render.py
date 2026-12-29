"""Tests for the text and JSON output."""

import json

from judgeleague.comparison import compare
from judgeleague.core.types import Run, Sample, Score
from judgeleague.render import WIDTH, to_json, to_text
from judgeleague.trust.report import trust_report

HOSTILE = "\x1b[31mred\x1b[0m\r\n\u202e\U0001f600" + "x" * 200


def _run(values, run_id="a"):
    ids = [HOSTILE, *(f"c{i}" for i in range(len(values) - 1))]
    samples = [Sample(test_case_id=i) for i in ids]
    scores = [
        Score(value=v, sample_id=s.id, metric="m\x07" + "n" * 60)
        for s, v in zip(samples, values, strict=True)
    ]
    return Run(id=run_id, config_hash="c", samples=samples, scores=scores)


def _check(text):
    text.encode("cp1254")
    assert all(len(line) <= WIDTH for line in text.split("\n"))
    assert all(ch == "\n" or ch.isprintable() for ch in text)


def test_text_is_safe_and_narrow():
    before, after = _run([1] * 40), _run([0] * 20 + [1] * 20, "b")
    text = to_text(compare(before, after))
    _check(text)
    assert text.startswith("BROKE:") and "\\x1b[31m" in text
    report = to_text(trust_report(before, critical=[before.scores[0].metric]))
    _check(report)
    assert "0 violations in 40 cases" in report and "no judge" in report


def test_critical_failure_comes_first():
    run = _run([0, 1, 1])
    assert to_text(trust_report(run, critical=[run.scores[0].metric])).startswith(
        "CRITICAL FAILURE:"
    )


def test_chance_is_said_in_the_first_line():
    text = to_text(compare(_run([1] * 9 + [0]), _run([1] * 8 + [0, 1], "b")))
    assert text.startswith("NOT PROVEN: 1 case(s) got worse, but this could be chance.")
    assert "does not mean the runs are the same" in text


def test_a_clear_improvement_is_not_called_unproven():
    text = to_text(compare(_run([0] * 20 + [1] * 2), _run([1] * 20 + [0, 1], "b")))
    assert text.startswith("IMPROVED: better than chance explains, but 1 case(s) got worse.")


def test_json_is_stable_and_has_no_nan():
    result = compare(_run([1] * 3), _run([1] * 3, "b"))
    assert to_json(result) == to_json(result)
    data = json.loads(to_json(result), parse_constant=lambda name: 1 / 0)
    assert (data["kind"], data["version"]) == ("run_comparison", 1)
    reports = json.loads(to_json(trust_report(_run([1] * 3))))
    assert reports["kind"] == "trust_reports" and reports["reports"][0]["judge_agreement"] is None
    assert to_text([]) == "Nothing to report.\n"


def test_drift_and_unfinished_runs_are_shown():
    run = _run([1] * 3)
    assert "Judge drift: not measured" in to_text(trust_report(run))
    run.drift_warnings = []
    assert "Judge drift: none found" in to_text(trust_report(run))
    run.drift_warnings, run.complete = ["m: the judge model changed"], False
    text = to_text(trust_report(run))
    assert "JUDGE DRIFT: m: the judge model changed" in text and "unfinished" in text
    assert "is unfinished" in to_text(compare(_run([1] * 3), run))
