"""Drawing cases to label, the labels file and the corrected score in the report."""

import csv
import json

import pytest

from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.render import to_json, to_text
from judgeleague.trust.labels import read_labels, sample_for_labeling, write_labels_file
from judgeleague.trust.report import trust_report


def _run(n=100, repeats=1, judge="openai:gpt-j"):
    cases = [TestCase(id=f"q{i}", input=f"=question {i}", expected="yes") for i in range(n)]
    samples = [
        Sample(test_case_id=c.id, run_idx=r, output="-" + "a" * (i % 7 + 1))
        for i, c in enumerate(cases)
        for r in range(repeats)
    ]
    scores = [
        Score(sample_id=s.id, metric="m", judge_id=judge, value=int(s.test_case_id[1:]) % 10 > 0)
        for s in samples
    ]
    return Run(id="r", config_hash="c", cases=cases, samples=samples, scores=scores)


def _fill(path, label):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    for i, row in enumerate(rows):
        row["label"] = label(i, row)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def test_the_draw_is_random_repeatable_and_hides_the_judge():
    run = _run()
    drawn = sample_for_labeling(run, 30)

    assert drawn == sample_for_labeling(run, 30)
    assert drawn == sample_for_labeling(run, 60)[:30]
    assert drawn != sample_for_labeling(run, 30, seed=1)
    assert set(drawn[0]) == {"id", "input", "output", "expected"}
    assert len(sample_for_labeling(run, 500)) == 100
    with pytest.raises(ValueError, match="no metric"):
        sample_for_labeling(run, 5, metric="x")


def test_one_output_per_case_is_drawn_from_its_repeats():
    drawn = sample_for_labeling(_run(10, repeats=3), 10)

    assert len({row["id"].split(":")[0] for row in drawn}) == 10
    assert all(":" in row["id"] for row in drawn)


def test_the_file_is_safe_for_a_spreadsheet_and_reads_back(tmp_path):
    run, path = _run(40), tmp_path / "labels.csv"
    write_labels_file(sample_for_labeling(run, 25), path)
    assert path.read_bytes().startswith(b"\xef\xbb\xbfid,input,output,expected,label")
    rows = _fill(path, lambda i, row: ["pass", "fail", "evet", "0"][i % 4] if i < 24 else "")
    assert rows[0]["input"].startswith("'=") and rows[0]["output"].startswith("'-")

    labels = read_labels(path, run)

    assert len(labels) == 24 and set(labels.values()) == {0, 1}
    with pytest.raises(ValueError, match="already exists"):
        write_labels_file([], path)


def test_skipped_rows_and_other_outputs_are_warned_about(tmp_path):
    run, path = _run(40), tmp_path / "labels.csv"
    write_labels_file(sample_for_labeling(run, 10), path)
    _fill(path, lambda i, row: "" if i == 2 else "1")
    with pytest.warns(UserWarning, match="without skipping"):
        read_labels(path, run)
    _fill(path, lambda i, row: "1")
    other = _run(40)
    for sample in other.samples:
        sample.output = "new"
    with pytest.warns(UserWarning, match="another run"):
        read_labels(path, other)
    _fill(path, lambda i, row: "")
    with pytest.raises(ValueError, match="no row has a label"):
        read_labels(path)


def test_the_report_shows_the_corrected_score_next_to_the_raw_one():
    run = _run()
    labels = {f"q{i}": int(i % 5 > 0) for i in range(50)}  # humans fail more than the judge

    (report,) = trust_report(run, {"m": labels})

    assert report.mean == pytest.approx(0.9)
    assert report.corrected_mean == pytest.approx(0.8, abs=0.05)
    assert report.corrected_low < report.corrected_mean < report.corrected_high
    assert (report.corrected_n, report.corrected_method) == (50, "ppi++")
    text = " ".join(to_text([report]).split())
    assert "corrected with 50 human-labelled cases" in text and "random sample" in text
    assert "(raw mean 0.90)" in text
    saved = json.loads(to_json([report]))["reports"][0]
    assert saved["corrected_mean"] == report.corrected_mean


def test_no_corrected_score_from_few_labels():
    (report,) = trust_report(_run(), {"m": {f"q{i}": i % 2 for i in range(10)}})

    assert report.corrected_mean is None and "at least 20" in report.corrected_note
    assert "score corrected with human labels: not measured" in to_text([report])


def test_bias_is_filled_from_the_run():
    run = _run()
    for sample in run.samples:
        sample.metadata["model"] = "gpt-a"
    (report,) = trust_report(run)

    assert report.bias_checks == ["length", "same family"]
    assert len(report.bias_flags) == 1 and "same family" in report.bias_flags[0]
    (code,) = trust_report(_run(5, judge=None))
    assert code.bias_checks is None and code.bias_flags is None
