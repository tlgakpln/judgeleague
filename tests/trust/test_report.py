"""Tests for the verdict rules, label binning and critical metrics."""

import pytest

from judgeleague.core.types import Run, Sample, Score, TestCase
from judgeleague.trust.report import VERDICT_ORDER, trust_report


def _run(values, judge=None, cases=True, metadata=None, group=None):
    """One sample per case; None is an invalid score."""
    stored = [
        TestCase(id=f"c{i}", input="q", group=group, metadata=(metadata or {}).get(f"c{i}", {}))
        for i in range(len(values))
    ]
    samples = [Sample(test_case_id=c.id) for c in stored]
    scores = [
        Score(
            value=v,
            status="invalid" if v is None else "ok",
            sample_id=s.id,
            metric="m",
            judge_id=judge,
        )
        for s, v in zip(samples, values, strict=True)
    ]
    return Run(
        id="r", config_hash="c", cases=stored if cases else [], samples=samples, scores=scores
    )


def _labels(values):
    return {"m": {f"c{i}": v for i, v in enumerate(values)}}


def _only(run, **options):
    (report,) = trust_report(run, **options)
    return report


def _table(both, judge_only, human_only, neither):
    judge = [1] * (both + judge_only) + [0] * (human_only + neither)
    human = [1] * both + [0] * judge_only + [1] * human_only + [0] * neither
    return _run(judge, judge="x:y"), _labels(human)


def test_unverified_never_hides_a_measured_problem():
    assert VERDICT_ORDER == ("reliable", "unverified", "suspect", "unreliable")
    assert _only(_run([1] * 40, judge="x:y")).verdict == "unverified"
    small = _only(_run([1, 0] * 5, judge="x:y"))
    assert small.verdict == "suspect"
    assert any("human labels" in r for r in small.reasons)
    assert _only(_run([1], judge="x:y")).verdict == "unreliable"


def test_a_metric_without_a_judge_can_be_reliable():
    report = _only(_run([1] * 40))
    assert (report.verdict, report.has_judge, report.judge_agreement) == ("reliable", False, None)
    assert report.method == "wilson" and report.reasons


@pytest.mark.parametrize(
    ("table", "kappa", "verdict"),
    [
        ((100, 0, 0, 100), 1.0, "reliable"),
        ((80, 20, 20, 80), 0.6, "suspect"),  # po 0.8, pe 0.5; the lower bound is below 0.6
        ((50, 50, 50, 50), 0.0, "unreliable"),
    ],
)
def test_lower_bound_of_kappa_decides(table, kappa, verdict):
    run, labels = _table(*table)
    report = _only(run, labels=labels)
    assert report.judge_agreement == pytest.approx(kappa)
    assert report.verdict == verdict


def test_limits_can_be_overridden():
    run, labels = _table(80, 20, 20, 80)
    loose = _only(run, labels=labels, limits={"min_kappa_reliable": 0.4})
    assert loose.verdict == "reliable"
    with pytest.raises(ValueError, match="unknown limits"):
        trust_report(run, limits={"kappa": 0.4})


def test_one_kind_of_label_is_not_measurable():
    report = _only(_run([1] * 40, judge="x:y"), labels=_labels([1] * 40))
    assert (report.verdict, report.judge_agreement) == ("unverified", None)
    assert any("same" in r for r in report.reasons)


def test_binary_binning_is_at_one_half():
    run = _run([0.5, 0.49, 1.0, 0.0] * 10, judge="x:y")
    report = _only(run, labels=_labels([True, False, 1, 0] * 10))
    assert (report.label_scale, report.judge_agreement) == ("binary", pytest.approx(1.0))


def test_ordinal_binning_is_round_of_one_plus_four_values():
    run = _run([0, 0.25, 0.5, 0.75, 1, 0.6, 0.7] * 6, judge="x:y")
    report = _only(run, labels=_labels([1, 2, 3, 4, 5, 3, 4] * 6))
    assert (report.label_scale, report.judge_agreement) == ("ordinal", pytest.approx(1.0))


def test_label_errors_name_the_ids():
    run = _run([1, 0], judge="x:y")
    with pytest.raises(ValueError, match="'zz'"):
        trust_report(run, labels={"m": {"zz": 1}})
    with pytest.raises(ValueError, match="c0"):
        trust_report(run, labels={"m": {"c0": 7}})
    with pytest.raises(ValueError, match="both"):
        trust_report(run, labels={"m": {"c0": 1, "c0:0": 1}})
    with pytest.raises(ValueError, match="unknown metrics"):
        trust_report(run, critical=["typo"])


def test_sample_labels_are_clustered_by_case():
    samples = [Sample(test_case_id=f"c{i}", run_idx=k) for i in range(4) for k in range(3)]
    scores = [
        Score(value=int(s.test_case_id < "c2"), sample_id=s.id, metric="m", judge_id="x:y")
        for s in samples
    ]
    run = Run(id="r", config_hash="c", samples=samples, scores=scores)
    report = _only(run, labels={"m": {s.id: int(s.test_case_id < "c2") for s in samples}})
    assert (report.n, report.n_samples, report.n_labels) == (4, 12, 12)
    assert report.judge_agreement_low < 0.6  # 4 cases, not 12 independent rows


@pytest.mark.parametrize(("invalid", "verdict"), [(10, "reliable"), (11, "suspect")])
def test_invalid_share_above_ten_percent(invalid, verdict):
    report = _only(_run([1] * (100 - invalid) + [None] * invalid))
    assert (report.verdict, report.n_invalid, report.n) == (verdict, invalid, 100 - invalid)
    assert report.worst_mean_low == pytest.approx((100 - invalid) / 100)
    assert report.worst_mean_high == 1.0


def test_missing_scores_and_errors_are_counted():
    run = _run([1] * 30)
    extra = Sample(test_case_id="c0", run_idx=1, error="boom")
    run = run.model_copy(update={"samples": [*run.samples, extra]})
    report = _only(run)
    assert (report.n_invalid, report.n_errors, report.n_samples) == (1, 1, 31)
    with pytest.raises(ValueError, match="no scores"):
        trust_report(Run(id="r", config_hash="c", samples=[extra]))


def test_zero_violations_is_never_called_safe():
    report = _only(_run([1] * 40), critical=["m"])
    assert (report.violations, report.critical_failed) == (0, False)
    assert report.violation_rate_upper == pytest.approx(1 - 0.05 ** (1 / 40))
    text = "0 violations in 40 cases; the true rate may still be up to 7.2%"
    assert text in report.reasons
    assert not any("safe" in r for r in report.reasons)


def test_critical_violations_are_not_averaged_away():
    scores = [
        Score(value=v, sample_id="a:0", metric="m", repeat=r) for r, v in enumerate([1, 1, 0])
    ]
    run = Run(id="r", config_hash="c", samples=[Sample(test_case_id="a")], scores=scores)
    report = _only(run, critical="m")
    assert (report.violations, report.violating_cases, report.critical_failed) == (1, ["a"], True)


def test_invalid_critical_scores_are_not_passes():
    report = _only(_run([None, None]), critical=["m"])
    assert (report.violations, report.critical_failed, report.mean) == (None, None, None)
    assert report.verdict == "unreliable"
    assert any("not passes" in r for r in report.reasons)


def test_segments_by_metadata():
    run = _run([1, 1, 0], metadata={"c0": {"lang": "tr"}, "c1": {"lang": "tr"}})
    reports = trust_report(run, by="lang", labels=_labels([1, 1, 0]))
    assert [(r.segment, r.n) for r in reports] == [("lang=(none)", 1), ("lang=tr", 2)]
    assert all(any("small segments" in r for r in report.reasons) for report in reports)


def test_imported_run_without_cases():
    assert _only(_run([1, 0, 1], cases=False)).n == 3
