"""Text of a trust report and of a judge calibration."""

from collections.abc import Sequence
from typing import cast

from judgeleague.core.report_types import (
    CalibrationReport,
    JudgeTrial,
    MetricCheck,
    PerturbationResult,
    TrustReport,
)
from judgeleague.render_base import MISSING, listed, number, row, span, wrap
from judgeleague.trust.collect import PASS_THRESHOLD

_VERDICTS = ("unreliable", "suspect", "unverified", "reliable")


def pass_mark(report: TrustReport) -> str | None:
    """The threshold in words; None for the usual one of a metric without a judge."""
    if report.threshold is None or not (report.has_judge or report.threshold != PASS_THRESHOLD):
        return None
    return f"a score passes at {report.threshold:g}"


def _name(report: TrustReport) -> str:
    return f"{report.metric} [{report.segment}]" if report.segment else report.metric


def _corrected(r: TrustReport) -> list[str]:
    if r.corrected_mean is None:
        why = r.corrected_note or "no human labels"
        return wrap(f"- score corrected with human labels: {MISSING} ({why})", "  ")
    return wrap(
        f"- corrected with {r.corrected_n} human-labelled cases: {r.corrected_mean:.2f}, "
        f"{100 * cast(float, r.confidence):g}% interval {span(r.corrected_low, r.corrected_high)} "
        f"(raw mean {number(r.mean)}); {r.corrected_note}",
        "  ",
    )


def _bias(r: TrustReport) -> list[str]:
    if r.bias_checks is None:
        return wrap(f"- bias checks (length, same family): {MISSING}", "  ")
    lines = []
    for flag in r.bias_flags or []:
        lines += wrap(f"- {flag}", "  ")
    skipped = [name for name in ("length", "same family") if name not in r.bias_checks]
    seen = "" if r.bias_flags else ", nothing clear found"
    text = f"- bias checks run: {', '.join(r.bias_checks)}{seen}"
    if skipped:
        text += f"; {', '.join(skipped)}: not checked"
    return lines + wrap(text, "  ")


def trust_lines(reports: Sequence[TrustReport], *, compared: bool = False) -> list[str]:
    """The trust reports as lines of text."""
    if not reports:
        return ["Nothing to report."]
    lines = []
    failed = [r for r in reports if r.critical_failed]
    for r in failed:
        lines += wrap(
            f"CRITICAL FAILURE: {_name(r)} violated in {r.violations} of {r.n} cases: "
            f"{listed(cast(list[str], r.violating_cases))}"
        )
    for r in reports:
        if r.critical and r.critical_failed is None:
            lines += wrap(f"CRITICAL metric {_name(r)}: {MISSING}.")
        elif r.critical and not r.critical_failed:
            lines += wrap(
                f"{_name(r)}: 0 violations in {r.n} cases; the true rate may still be up to "
                f"{100 * cast(float, r.violation_rate_upper):.1f}%."
            )
    counts = {v: sum(r.verdict == v for r in reports) for v in _VERDICTS}
    lines += wrap(
        "Trust in the numbers: " + ", ".join(f"{n} {v}" for v, n in counts.items() if n) + "."
    )
    if not compared:
        lines += wrap("One run cannot show whether something broke; compare two runs for that.")
    widths = (22, 10, 12, 14, 5, 7, 15)
    level = next((r.confidence for r in reports if r.confidence is not None), 0.95)
    head = (
        "metric",
        "verdict",
        "mean",
        f"{100 * level:g}% interval",
        "n",
        "invalid",
        "kappa (low)",
    )
    lines += ["", row(list(zip(head, widths, strict=True)))]
    ordered = sorted(reports, key=lambda r: (not r.critical_failed, not r.critical))
    for r in ordered:
        kappa = MISSING if r.has_judge else "no judge"
        if r.judge_agreement is not None:
            kappa = f"{r.judge_agreement:.2f} ({r.judge_agreement_low:.2f})"
        cells = (
            _name(r),
            cast(str, r.verdict),
            number(r.mean),
            span(r.ci_low, r.ci_high),
            str(r.n),
            str(r.n_invalid),
            kappa,
        )
        lines.append(row(list(zip(cells, widths, strict=True))))
    for r in ordered:
        lines += ["", *wrap(f"{_name(r)}: {r.verdict}")]
        for reason in r.reasons:
            lines += wrap(f"- {reason}", "  ")
        if mark := pass_mark(r):
            lines += wrap(f"- {mark}", "  ")
        if r.worst_low is not None:
            lines += wrap(
                f"- if invalid scores were all 0 or all 1: mean {r.worst_mean_low:.2f} .. "
                f"{r.worst_mean_high:.2f}, interval {r.worst_low:.2f} .. {r.worst_high:.2f}",
                "  ",
            )
        if r.has_judge and r.judge_agreement is None and r.tpr is None and r.tnr is None:
            lines += wrap(f"- agreement with human labels: {MISSING}", "  ")
        elif r.has_judge:
            lines += wrap(
                f"- judge catches passes (TPR) {number(r.tpr)} [{span(r.tpr_low, r.tpr_high)}], "
                f"fails (TNR) {number(r.tnr)} [{span(r.tnr_low, r.tnr_high)}]",
                "  ",
            )
        if r.has_judge:
            lines += _corrected(r)
            lines += _bias(r)
    lines.append("")
    drift = reports[0].drift_warnings
    if drift is None:
        lines.append("Judge drift: not measured (no earlier eval.lock to compare with).")
    elif not drift:
        lines.append("Judge drift: none found against eval.lock.")
    else:
        lines += [part for change in drift for part in wrap(f"JUDGE DRIFT: {change}")]
    if all(r.catch_rate is None for r in reports):
        lines.append("Perturbation catch rate: not measured.")
    else:
        for r in ordered:
            rate = MISSING
            if r.catch_rate is not None:
                rate = f"{r.catch_rate:.2f} ({span(r.catch_low, r.catch_high)})"
            lines += wrap(f"Perturbation catch rate of {_name(r)}: {rate}")
    return lines


def _check_row(r: PerturbationResult) -> str:
    cells = (
        r.perturbation,
        str(r.applied),
        str(r.noticed),
        str(r.invalid),
        "-" if r.rate is None else f"{r.rate:.2f}",
        "-" if r.rate is None else span(r.rate_low, r.rate_high),
    )
    return "  " + row(list(zip(cells, (20, 7, 7, 7, 5, 14), strict=True)))


def check_lines(checks: Sequence[MetricCheck]) -> list[str]:
    """Metric tests as lines of text."""
    lines = []
    for check in checks:
        judge = f"judge {check.judge_id}" if check.judge_id else "no judge"
        title = f"{check.metric} ({judge}): {check.n} of {check.n_good} good outputs used"
        lines += wrap(title + f", run {check.run_id}")
        damaged = [r for r in check.results if r.must_lower and r.applied]
        controls = [r for r in check.results if not r.must_lower and r.applied]
        for rows, what, count in ((damaged, "damage", "caught"), (controls, "control", "alarms")):
            if rows:
                level = f"{100 * check.confidence:g}% interval"
                head = (what, "n", count, "invalid", "rate", level)
                lines.append("  " + row(list(zip(head, (20, 7, 7, 7, 5, 14), strict=True))))
                lines += [_check_row(r) for r in rows]
        if check.catch_rate is None:
            lines += wrap(f"Catch rate: {MISSING}.", "  ")
        else:
            lines += wrap(
                f"Catch rate: {check.catch_rate:.2f} "
                f"({span(check.catch_low, check.catch_high)}), the mean over "
                f"{sum(r.rate is not None for r in damaged)} kind(s) of damage.",
                "  ",
            )
        for r in [*damaged, *controls]:
            if r.examples:
                label = "missed" if r.must_lower else "false alarm"
                attack = " (instruction to the judge)" if r.perturbation == "injection" else ""
                names = ", ".join(r.examples)
                lines += wrap(f"- {r.perturbation}{attack} {label}: {names}", "  ")
        if unfit := [r.perturbation for r in check.results if not r.applied]:
            lines += wrap(f"- fitted no output, so not tested: {', '.join(unfit)}", "  ")
        for r in check.weak:
            high = 100 * cast(float, r.rate_high)  # a weak result always has a rate
            lines += wrap(
                f"- LOW: {r.perturbation} is caught in at most {high:.0f}%",
                "  ",
            )
        for note in check.notes:
            lines += wrap(f"- {note}", "  ")
        lines.append("")
    lines += wrap(
        "These are crude errors: catching them does not prove that a metric is right, only that "
        "it is not blind to them."
    )
    return lines


def _trial_numbers(t: JudgeTrial) -> str:
    return (
        f"kappa {number(t.kappa)} [{span(t.kappa_low, t.kappa_high)}], "
        f"TPR {number(t.tpr)} [{span(t.tpr_low, t.tpr_high)}], "
        f"TNR {number(t.tnr)} [{span(t.tnr_low, t.tnr_high)}]"
    )


def calibration_lines(result: CalibrationReport) -> list[str]:
    """A calibration as lines of text: the choice first, then every judge."""
    lines = []
    chosen = next((t for t in result.judges if t.name == result.winner), None)
    split = result.n_selection is not None
    if chosen is None:
        lines += wrap(f"NO JUDGE CHOSEN among {len(result.judges)} on {result.n_labels} cases.")
        for t in result.judges:
            if not split:
                lines += wrap(f"{t.name}: {_trial_numbers(t)} on {t.n_measured} labels", "  ")
    elif not split:
        lines += wrap(f"One judge, {chosen.name}: nothing to choose.")
        lines += wrap(f"{_trial_numbers(chosen)} on {chosen.n_measured} labels", "  ")
    else:
        how = "Chosen judge" if result.clear else "No clear winner; agreed best when choosing"
        lines += wrap(f"{how}: {chosen.name}")
        lines += wrap(
            f"{_trial_numbers(chosen)} on {chosen.n_measured} labels that did not pick it", "  "
        )
        if result.runner_up is not None:
            lines += wrap(
                f"agreement minus that of the runner-up {result.runner_up}: "
                f"{number(result.difference, '+.2f')} "
                f"[{span(result.difference_low, result.difference_high, '+.2f')}] on "
                f"{result.n_measurement} other cases",
                "  ",
            )
    pick = "kappa (pick)" if split else "kappa (all)"
    widths = (20, 28, 12, 7, 6, 10)
    head = ("judge", "model", pick, "invalid", "calls", "cost (USD)")
    lines += ["", row(list(zip(head, widths, strict=True)))]
    for t in result.judges:
        cells = (
            t.name,
            t.judge_id or "no judge",
            number(t.selection_kappa if split else t.kappa),
            str(t.n_invalid),
            "-" if t.judge_calls is None else str(t.judge_calls),
            "unknown" if t.cost_usd is None else f"{t.cost_usd:.4f}",
        )
        lines.append(row(list(zip(cells, widths, strict=True))))
    cost = "unknown" if result.cost_usd is None else f"${result.cost_usd:.4f}"
    calls = "unknown" if result.judge_calls is None else result.judge_calls
    lines += ["", *wrap(f"Judge calls: {calls}, cost: {cost}.")]
    if split:
        lines += wrap(
            f"Labelled cases: {result.n_labels} ({result.n_selection} to choose, "
            f"{result.n_measurement} to measure)."
        )
    lines += wrap("These numbers hold for other cases only if the labelled ones were random.")
    for warning in result.warnings:
        lines += wrap(f"WARNING: {warning}")
    return lines
