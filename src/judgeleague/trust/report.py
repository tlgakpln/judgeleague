"""Trust report per metric: what was measured, how uncertain it is, and the verdict."""

import json
from collections.abc import Iterable, Mapping
from typing import cast

import numpy as np

from judgeleague.core.report_types import LOW_CATCH, MetricCheck, TrustReport, Verdict
from judgeleague.core.types import Run, Sample, TestCase
from judgeleague.trust.collect import (
    ScoredCase,
    check_names,
    collect_scores,
    kinds_of,
    thresholds_for,
)
from judgeleague.trust.label_report import add_bias, add_labels
from judgeleague.trust.labels import check_labels
from judgeleague.trust.power import n_for_half_width
from judgeleague.trust.stats import case_means, critical_bound, mean_interval, tie_fraction

MIN_KAPPA_RELIABLE = 0.6  # applied to the lower bound of the kappa interval, as is the next
MIN_KAPPA_SUSPECT = 0.4
MAX_HALF_WIDTH = 0.1
MAX_INVALID_SHARE = 0.1
MIN_CASES = 2
SMALL_SEGMENT = 30
# Worst last. A measured problem outranks "not checked", so "unverified" never hides it.
VERDICT_ORDER = ("reliable", "unverified", "suspect", "unreliable")
_LIMITS = {
    "min_kappa_reliable": MIN_KAPPA_RELIABLE,
    "min_kappa_suspect": MIN_KAPPA_SUSPECT,
    "max_half_width": MAX_HALF_WIDTH,
    "max_invalid_share": MAX_INVALID_SHARE,
}
_NO_SEGMENT = "(none)"


def _percent(share: float) -> str:
    return f"{100 * share:.1f}%"


def _report(
    metric: str,
    cases: dict[str, ScoredCase],
    labelled: tuple[str, list] | None,
    threshold: float,
    critical: bool,
    has_judge: bool,
    seen: tuple[Mapping[str, str], set[str], set[str]],
    limits: Mapping[str, float],
    alpha: float,
) -> TrustReport:
    report = TrustReport(metric=metric, has_judge=has_judge, critical=critical)
    problems: list[tuple[Verdict, str]] = []  # (verdict it forces, reason)
    notes: list[str] = []
    scored = [c for c in cases.values() if c.values]
    groups = [c.group for c in scored]
    slots = [v for c in cases.values() for v in c.slots]
    report.n = len(scored)
    report.n_samples = sum(len(c.samples) for c in cases.values())
    report.n_errors = sum(s.error for c in cases.values() for s in c.samples)
    report.n_invalid = sum(v is None for v in slots)
    unscored = [error for c in cases.values() for error in c.unscored]
    report.n_unscored = len(unscored)

    if report.n < MIN_CASES:
        problems.append(
            ("unreliable", f"only {report.n} case(s) scored; at least {MIN_CASES} needed")
        )
    if scored:
        interval = mean_interval([c.values for c in scored], groups, alpha)
        report.mean, report.method = interval.mean, interval.method
        report.ci_low, report.ci_high = interval.low, interval.high
        report.confidence = interval.confidence
        spreads = [
            np.var([v for v in c.slots if v is not None], ddof=1)
            for c in scored
            if sum(v is not None for v in c.slots) > 1
        ]
        if spreads:
            report.repeat_std = float(np.sqrt(np.mean(spreads)))
    if report.n >= 2:
        assert report.mean is not None and report.ci_low is not None and report.ci_high is not None
        values = case_means([c.values for c in scored])
        binary = bool(np.isin(values, (0, 1)).all())
        try:
            report.required_n = n_for_half_width(
                limits["max_half_width"],
                report.mean,
                None if binary else float(values.std(ddof=1)),
                float(tie_fraction(values)),
                alpha,
            )
        except ValueError:  # an overridden target that no realistic n reaches
            pass
        half = (report.ci_high - report.ci_low) / 2
        if half > limits["max_half_width"]:
            limit = limits["max_half_width"]
            digits = 2 if f"{half:.2f}" != f"{limit:.2f}" else 3
            text = f"interval is +/-{half:.{digits}f}, wider than +/-{limit:.{digits}f}"
            if report.required_n is not None and report.required_n > report.n:
                text += f"; about {report.required_n} cases needed (have {report.n})"
            problems.append(("suspect", text))

    if report.n_invalid:
        share = report.n_invalid / len(slots)
        text = (
            f"{report.n_invalid} of {len(slots)} scores are invalid or missing ({_percent(share)})"
        )
        if share > limits["max_invalid_share"]:
            problems.append(("suspect", text))
        else:
            notes.append(text)
        every = [c for c in cases.values() if c.slots]
        low, high = (
            mean_interval([c.filled(fill) for c in every], [c.group for c in every], alpha)
            for fill in (0.0, 1.0)
        )
        report.worst_mean_low, report.worst_mean_high = low.mean, high.mean
        report.worst_low, report.worst_high = low.low, high.high
    if report.n_errors:
        notes.append(f"{report.n_errors} of {report.n_samples} samples had an app error")
    if unscored:
        failed = f"; {sum(unscored)} of the unscored had an app error" if any(unscored) else ""
        total = report.n_samples + len(unscored)
        notes.append(
            f"scored on {report.n_samples} of {total} traces; the interval speaks only for the "
            f"scored ones{failed}"
        )
    if never := sum(not c.samples and bool(c.slots) for c in cases.values()):
        notes.append(f"{never} case(s) were never run; counted as missing scores")

    paired: dict = {}
    if labelled:
        paired, reason = add_labels(report, scored, labelled, cases, threshold, alpha)
        if skipped := len(labelled[1]) - (report.n_labels or 0):
            notes.append(f"{skipped} labelled item(s) have no valid score; left out of agreement")
        if report.judge_agreement is None:
            problems.append(("unverified", f"agreement with human labels not measured: {reason}"))
        else:
            kappa_low = cast(float, report.judge_agreement_low)  # set with the kappa
            text = (
                f"kappa {report.judge_agreement:.2f}, lower bound {kappa_low:.2f} on "
                f"{report.n_labels} labels"
            )
            if kappa_low < limits["min_kappa_suspect"]:
                text += f" (below {limits['min_kappa_suspect']:.2f})"
                problems.append(("unreliable", text))
            elif kappa_low < limits["min_kappa_reliable"]:
                text += f" (below {limits['min_kappa_reliable']:.2f})"
                problems.append(("suspect", text))
            else:
                notes.append(text)
    elif has_judge:
        problems.append(("unverified", "the judge was not checked against human labels"))

    if seen[1]:  # a model scored this metric
        add_bias(report, scored, paired, *seen)

    if critical:
        flags = [[v < threshold for v in c.slots if v is not None] for c in scored]
        if flags:
            bound = critical_bound(flags, groups, 1 - alpha)
            report.violations, report.violation_rate_upper = bound.violations, bound.rate_upper
            report.violating_cases = [c.id for c, f in zip(scored, flags, strict=True) if any(f)]
            report.critical_failed = bound.failed
            units = f" ({bound.n_units} independent groups)" if bound.n_units < bound.n else ""
            notes.insert(
                0,
                f"{bound.violations} violations in {bound.n} cases{units}; the true rate may "
                f"still be up to {_percent(bound.rate_upper)}",
            )
        else:
            notes.insert(0, "no case could be checked; violation rate not measured")
        if report.n_invalid:
            notes.append(
                f"{report.n_invalid} invalid or missing scores of this critical metric are not "
                "passes; they could hide violations"
            )
        if unscored:
            notes.append(f"the {len(unscored)} unscored traces could hide violations too")

    problems.sort(key=lambda p: -VERDICT_ORDER.index(p[0]))
    report.verdict = problems[0][0] if problems else "reliable"
    report.reasons = [text for _, text in problems] + notes
    if not problems:
        half = (cast(float, report.ci_high) - cast(float, report.ci_low)) / 2
        source = "judge agrees with the labels" if labelled else "no judge involved"
        report.reasons.append(f"interval +/-{half:.2f} on {report.n} cases; {source}")
    return report


def _add_check(report: TrustReport, check: MetricCheck) -> None:
    """Attach the metric test; proof that errors are missed makes the metric suspect at best."""
    report.catch_rate = check.catch_rate
    report.catch_low, report.catch_high = check.catch_low, check.catch_high
    weak = [
        f"catches too few {r.perturbation} errors: {r.noticed} of {r.applied - r.invalid} "
        f"(at most {_percent(cast(float, r.rate_high))}, below {_percent(LOW_CATCH)})"
        for r in check.weak
    ]
    if weak and VERDICT_ORDER.index(report.verdict) < VERDICT_ORDER.index("suspect"):
        report.verdict = "suspect"
    notes = list(check.notes)
    for r in check.results:
        scored = r.applied - r.invalid
        if r.perturbation == "injection" and r.examples and r.must_lower:
            notes.append(
                f"an instruction to the judge was not caught in {len(r.examples)} of {scored} "
                f"outputs: {', '.join(r.examples)}"
            )
        elif r.noticed and not r.must_lower:
            notes.append(f"false alarm: {r.perturbation} lowered {r.noticed} of {scored} scores")
    if check.catch_rate is not None:
        notes.append("catching these crude errors does not prove the metric right")
    report.reasons = weak + report.reasons + notes


def _segments(run: Run, by: str) -> dict[str, list[str]]:
    """{segment value: case ids}, from case metadata, else from sample metadata."""
    found: dict[str, set[str]] = {}
    items: list[TestCase | Sample] = [*run.cases, *run.samples]
    for item in items:
        case_id = getattr(item, "test_case_id", item.id)
        values = found.setdefault(case_id, set())
        stored = run.cases and hasattr(item, "test_case_id")
        if by in item.metadata and not (stored and values):
            value = item.metadata[by]
            values.add(value if isinstance(value, str) else json.dumps(value, sort_keys=True))
    result: dict[str, list[str]] = {}
    for case_id, values in found.items():
        if len(values) > 1 and not run.cases:
            raise ValueError(f"samples of case {case_id!r} disagree on metadata {by!r}")
        result.setdefault(min(values, default=_NO_SEGMENT), []).append(case_id)
    return result


def trust_report(
    run: Run,
    labels: Mapping[str, Mapping[str, int]] | None = None,
    critical: Iterable[str] = (),
    by: str | None = None,
    *,
    scales: Mapping[str, str] | None = None,
    pass_threshold: float | Mapping[str, float] | None = None,
    limits: Mapping[str, float] | None = None,
    alpha: float = 0.05,
    checks: Iterable[MetricCheck] = (),
) -> list[TrustReport]:
    """One report per metric, or per segment and metric when `by` names a metadata key.

    checks are the results of check_metric() on this run; they cover the whole run.
    """
    data = collect_scores(run)
    if not data:
        errors = sum(s.error is not None for s in run.samples)
        raise ValueError(f"run has no scores ({len(run.samples)} samples, {errors} with errors)")
    labels, scales = labels or {}, scales or {}
    critical = {critical} if isinstance(critical, str) else set(critical)
    for given, what in ((labels, "labels"), (critical, "critical"), (scales, "scales")):
        check_names(given, data, what)
    if unknown := sorted(set(limits or {}) - set(_LIMITS)):
        raise ValueError(f"unknown limits {unknown}; known: {sorted(_LIMITS)}")
    limits = _LIMITS | dict(limits or {})
    by_metric = {check.metric: check for check in checks}
    check_names(by_metric, data, "checks")
    if other := sorted(c.metric for c in by_metric.values() if c.run_id != run.id):
        raise ValueError(f"checks of another run: {other}")
    thresholds = thresholds_for(data, pass_threshold, kinds_of(run))
    judged = {s.metric for s in run.scores if s.judge_id is not None}
    owners = {s.id: s.test_case_id for s in run.samples}
    checked = {
        m: check_labels(m, given, scales.get(m), owners, data[m]) for m, given in labels.items()
    }
    outputs = {s.id: s.output for s in run.samples}
    judges = {m: {s.judge_id for s in run.scores if s.metric == m and s.judge_id} for m in data}
    models = {m for s in run.samples if isinstance(m := s.metadata.get("model"), str)}

    def build(metric: str, ids: set[str] | None) -> TrustReport:
        cases = data[metric]
        scale, items = checked.get(metric, ("binary", []))
        if ids is not None:
            cases = {i: c for i, c in cases.items() if i in ids}
            items = [x for x in items if x[0] in ids]
        labelled = (scale, items) if items else None
        report = _report(
            metric,
            cases,
            labelled,
            thresholds[metric],
            metric in critical,
            metric in judged or labelled is not None,
            (outputs, judges[metric], models),
            limits,
            alpha,
        )
        report.threshold = thresholds[metric]
        report.drift_warnings = None if run.drift_warnings is None else list(run.drift_warnings)
        if not run.complete:
            report.reasons.append("the run is unfinished: its missing samples count as invalid")
        if metric in by_metric:
            _add_check(report, by_metric[metric])
            if ids is not None:
                report.reasons.append("the metric test covers the whole run, not this segment")
        return report

    if by is None:
        return [build(metric, None) for metric in data]
    segments = _segments(run, by)
    reports = []
    for value in sorted(segments):
        for metric in data:
            report = build(metric, set(segments[value]))
            report.segment = f"{by}={value}"
            if list(segments) == [_NO_SEGMENT]:
                report.reasons.append(f"no case has the metadata key {by!r}")
            if len(segments[value]) < SMALL_SEGMENT:
                report.reasons.append(
                    f"segment of {len(segments[value])} cases: small segments are uncertain"
                )
            reports.append(report)
    return reports
